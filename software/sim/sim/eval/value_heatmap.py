"""Spatial critic heatmap: V(s) over ball (x, y) with rods frozen."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from sim.envs.env import ALL_JOINTS, ROD_NAMES, FoosballEnv

FormationName = str  # zero | open_goal | defensive


def apply_formation(env: FoosballEnv, formation: FormationName = "defensive") -> None:
    """Freeze rods into a named pose (slides/spins); velocities cleared."""
    name = formation.strip().lower()
    if name not in ("zero", "open_goal", "defensive"):
        raise ValueError(f"Unknown formation {formation!r}; use zero|open_goal|defensive")

    for joint in ALL_JOINTS:
        env.data.qpos[env._qpos_adr(joint)] = 0.0
        env.data.qvel[env._qvel_adr(joint)] = 0.0

    if name == "zero":
        return

    if name == "open_goal":
        # Away rods parked to +y so the +x goal mouth is clear.
        for rod in ROD_NAMES:
            jid = env._joint_ids[f"away_{rod}_slide"]
            _lo, hi = env.model.jnt_range[jid]
            env.data.qpos[env._qpos_adr(f"away_{rod}_slide")] = float(hi)
        return

    # defensive: away centered (blocking); home centered / upright.
    # Spins already 0 (feet roughly down). Optional small home-def spread is not needed.
    return


def set_ball_state(
    env: FoosballEnv,
    *,
    x: float,
    y: float,
    vx: float = 0.0,
    vy: float = 0.0,
) -> None:
    """Place the ball on the table and zero angular velocity."""
    ball_r = float(env.model.geom_size[env._ball_geom_id][0])
    adr, dadr = env._ball_qadr, env._ball_vadr
    env.data.qpos[adr : adr + 3] = [float(x), float(y), ball_r]
    env.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
    env.data.qvel[dadr : dadr + 6] = 0.0
    env.data.qvel[dadr] = float(vx)
    env.data.qvel[dadr + 1] = float(vy)
    mujoco.mj_forward(env.model, env.data)


def critic_values(
    model: PPO,
    observations: np.ndarray,
    *,
    vec_normalize: VecNormalize | None = None,
    batch_size: int = 2048,
) -> np.ndarray:
    """Return V(s) for an (N, obs_dim) batch."""
    obs = np.asarray(observations, dtype=np.float32)
    if obs.ndim != 2:
        raise ValueError(f"Expected (N, obs_dim), got {obs.shape}")
    if vec_normalize is not None:
        obs = np.asarray(vec_normalize.normalize_obs(obs), dtype=np.float32)

    values = np.empty((obs.shape[0],), dtype=np.float64)
    device = model.device
    model.policy.set_training_mode(False)
    with torch.no_grad():
        for start in range(0, obs.shape[0], batch_size):
            chunk = obs[start : start + batch_size]
            tensor = torch.as_tensor(chunk, device=device)
            v = model.policy.predict_values(tensor)
            values[start : start + batch_size] = v.detach().cpu().numpy().reshape(-1)
    return values


def compute_value_grid(
    env: FoosballEnv,
    model: PPO,
    *,
    formation: FormationName = "defensive",
    nx: int = 61,
    ny: int = 41,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
    ball_vx: float = 0.0,
    ball_vy: float = 0.0,
    vec_normalize: VecNormalize | None = None,
) -> dict[str, Any]:
    """Sweep ball (x, y) with rods frozen; return grid + V(s)."""
    apply_formation(env, formation)
    xs_lim = x_range or (-env._play_x, env._play_x)
    ys_lim = y_range or (-env._play_y, env._play_y)
    xs = np.linspace(xs_lim[0], xs_lim[1], int(nx), dtype=np.float64)
    ys = np.linspace(ys_lim[0], ys_lim[1], int(ny), dtype=np.float64)

    obs_list: list[np.ndarray] = []
    for y in ys:
        for x in xs:
            set_ball_state(env, x=float(x), y=float(y), vx=ball_vx, vy=ball_vy)
            obs_list.append(env._get_obs())
    obs_batch = np.stack(obs_list, axis=0)
    values = critic_values(model, obs_batch, vec_normalize=vec_normalize)
    grid = values.reshape(len(ys), len(xs))

    rod_xs = {
        f"{team}_{rod}": float(env.model.body_pos[env._rod_body_ids[(team, rod)]][0])
        for team in ("home", "away")
        for rod in ROD_NAMES
    }
    return {
        "xs": xs,
        "ys": ys,
        "values": grid,
        "formation": formation,
        "ball_vx": float(ball_vx),
        "ball_vy": float(ball_vy),
        "rod_xs": rod_xs,
        "control_rod": env.control_rod,
        "obs_mode": env.obs_mode,
        "vmin": float(np.nanmin(grid)),
        "vmax": float(np.nanmax(grid)),
    }


def plot_value_heatmap(
    result: dict[str, Any],
    output: str | Path,
    *,
    title: str | None = None,
) -> Path:
    import matplotlib.pyplot as plt

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    xs = np.asarray(result["xs"])
    ys = np.asarray(result["ys"])
    grid = np.asarray(result["values"])

    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    extent = [float(xs[0]), float(xs[-1]), float(ys[0]), float(ys[-1])]
    im = ax.imshow(
        grid,
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap="viridis",
        interpolation="nearest",
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("V(s)")

    for name, rx in result.get("rod_xs", {}).items():
        color = "C0" if name.startswith("home_") else "C3"
        lw = 2.0 if result.get("control_rod") and name.endswith(f"_{result['control_rod']}") else 0.8
        ax.axvline(rx, color=color, lw=lw, alpha=0.7)

    ax.set_xlabel("ball x (m)")
    ax.set_ylabel("ball y (m)")
    vx, vy = result.get("ball_vx", 0.0), result.get("ball_vy", 0.0)
    form = result.get("formation", "?")
    default_title = f"Critic V(s) — formation={form}, ball_v=({vx:.2f},{vy:.2f})"
    ax.set_title(title or default_title)
    ax.grid(False)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def save_value_grid(result: dict[str, Any], output: str | Path) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        xs=result["xs"],
        ys=result["ys"],
        values=result["values"],
        formation=np.asarray(result["formation"]),
        ball_vx=np.asarray(result["ball_vx"]),
        ball_vy=np.asarray(result["ball_vy"]),
    )
    return output
