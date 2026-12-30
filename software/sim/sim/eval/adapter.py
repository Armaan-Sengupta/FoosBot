"""Unified policy evaluation adapters for SB3, classical, and scripted policies."""

from __future__ import annotations

import inspect
import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.save_util import load_from_zip_file

from sim.actions.wrappers import PAIR_MASKS_4, PAIR_MASKS_8


class PolicyAdapter(ABC):
    """Abstract interface for evaluating any foosball policy on raw or wrapped envs."""

    @abstractmethod
    def reset(self, seed: int | None = None) -> None:
        """Reset per-episode internal policy state."""

    @abstractmethod
    def act(self, obs: np.ndarray) -> np.ndarray:
        """Return an action for the given observation."""

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.act(obs)


def resolve_vecnormalize_path(
    model_path: str | Path,
    explicit: str | Path | None = None,
) -> Path | None:
    """Locate matching VecNormalize pickle beside a saved SB3 checkpoint."""
    if explicit is not None:
        return Path(explicit)
    model_file = Path(model_path)
    parent = model_file.parent
    stem_map = {
        "best_model": "best_vecnormalize.pkl",
        "latest_model": "latest_vecnormalize.pkl",
    }
    preferred = stem_map.get(model_file.stem)
    candidates = [preferred] if preferred else []
    for name in ("best_vecnormalize.pkl", "latest_vecnormalize.pkl", "vecnormalize.pkl"):
        if name not in candidates:
            candidates.append(name)
    for name in candidates:
        cand = parent / name
        if cand.exists():
            return cand
    return None


def _load_sb3_model(path: Path, *, algo: str | None, device: str) -> PPO | SAC:
    if algo is not None:
        key = algo.strip().lower()
        if key == "ppo":
            return PPO.load(str(path), env=None, device=device)
        if key == "sac":
            return SAC.load(str(path), env=None, device=device)
        raise ValueError(f"Unsupported SB3 algorithm {algo!r}; expected 'ppo' or 'sac'.")

    data, _, _ = load_from_zip_file(path, device=device)
    if data is not None:
        if "clip_range" in data or "gae_lambda" in data:
            return PPO.load(str(path), env=None, device=device)
        if "tau" in data or "buffer_size" in data:
            return SAC.load(str(path), env=None, device=device)
    try:
        return PPO.load(str(path), env=None, device=device)
    except Exception:
        return SAC.load(str(path), env=None, device=device)


class SB3PolicyAdapter(PolicyAdapter):
    """Loads an SB3 PPO/SAC model plus optional VecNormalize stats without DummyVecEnv."""

    def __init__(
        self,
        model_path: str | Path,
        vecnormalize_path: str | Path | None = None,
        deterministic: bool = True,
        *,
        algo: str | None = None,
        device: str = "cpu",
    ) -> None:
        self.model_path = Path(model_path)
        self.vecnormalize_path = Path(vecnormalize_path) if vecnormalize_path is not None else None
        self.deterministic = bool(deterministic)
        self.model = _load_sb3_model(self.model_path, algo=algo, device=device)

        self._vec_normalize: Any = None
        if self.vecnormalize_path is not None:
            with open(self.vecnormalize_path, "rb") as f:
                self._vec_normalize = pickle.load(f)
            self._vec_normalize.training = False

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.model.set_random_seed(int(seed))

    def normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        """Apply saved VecNormalize obs_rms scaling if loaded."""
        arr = np.asarray(obs, dtype=np.float32)
        if self._vec_normalize is None or not getattr(self._vec_normalize, "norm_obs", True):
            return arr
        return np.asarray(self._vec_normalize.normalize_obs(arr), dtype=np.float32)

    def act(self, obs: np.ndarray) -> np.ndarray:
        obs_in = self.normalize_obs(obs)
        action, _ = self.model.predict(obs_in, deterministic=self.deterministic)
        arr = np.asarray(action)
        if np.issubdtype(arr.dtype, np.floating):
            return arr.astype(np.float32)
        return arr


class NumpyMLPPolicyAdapter(PolicyAdapter):
    """Pure-NumPy inference adapter for JAX/MJX-exported .npz MLP checkpoints."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        clip_obs: float = 10.0,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        data = np.load(str(self.checkpoint_path), allow_pickle=False)
        n_layers = int(data["n_layers"]) if "n_layers" in data else self._infer_n_layers(data)
        self.weights: list[tuple[np.ndarray, np.ndarray]] = [
            (
                np.asarray(data[f"w_{i}"], dtype=np.float32),
                np.asarray(data[f"b_{i}"], dtype=np.float32),
            )
            for i in range(n_layers)
        ]
        self.obs_mean: np.ndarray | None = (
            np.asarray(data["obs_mean"], dtype=np.float32) if "obs_mean" in data else None
        )
        self.obs_var: np.ndarray | None = (
            np.asarray(data["obs_var"], dtype=np.float32) if "obs_var" in data else None
        )
        self.clip_obs = float(data["clip_obs"]) if "clip_obs" in data else float(clip_obs)
        if "activation" in data:
            raw_act = data["activation"]
            self.activation = str(raw_act.item() if hasattr(raw_act, "item") else raw_act).lower()
        else:
            self.activation = "tanh"
        self.action_mode = (
            str(data["action_mode"].item() if hasattr(data["action_mode"], "item") else data["action_mode"])
            if "action_mode" in data
            else "vel"
        )
        self.pair_switch_cooldown_steps = (
            int(data["pair_switch_cooldown_steps"]) if "pair_switch_cooldown_steps" in data else 10
        )
        self.pair_switch_penalty = (
            float(data["pair_switch_penalty"]) if "pair_switch_penalty" in data else 0.002
        )
        self.inactive_rod_settle_max_cmd = (
            float(data["inactive_rod_settle_max_cmd"]) if "inactive_rod_settle_max_cmd" in data else 0.0
        )

    @staticmethod
    def _infer_n_layers(data: Any) -> int:
        i = 0
        while f"w_{i}" in data and f"b_{i}" in data:
            i += 1
        if i == 0:
            raise ValueError("Checkpoint .npz does not contain w_0/b_0 layers.")
        return i

    def reset(self, seed: int | None = None) -> None:
        del seed

    def normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32).reshape(-1)
        if self.obs_mean is None or self.obs_var is None:
            return arr
        norm = (arr - self.obs_mean) / np.sqrt(self.obs_var + 1e-8)
        return np.clip(norm, -self.clip_obs, self.clip_obs).astype(np.float32)

    def _activate(self, x: np.ndarray) -> np.ndarray:
        if self.activation == "tanh":
            return np.tanh(x)
        if self.activation == "relu":
            return np.maximum(0.0, x)
        if self.activation == "silu":
            return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
        raise ValueError(f"Unsupported activation {self.activation!r}")

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = self.normalize_obs(obs)
        for w, b in self.weights[:-1]:
            x = self._activate(x @ w + b)
        w_last, b_last = self.weights[-1]
        out = x @ w_last + b_last
        if str(self.action_mode).strip().lower() == "vel_pair":
            vel_8 = np.clip(out[:8], -1.0, 1.0).astype(np.float32)
            pair_idx = int(np.argmax(out[8:14]))
            return np.concatenate([np.array([float(pair_idx)], dtype=np.float32), vel_8]).astype(np.float32)
        return np.clip(out, -1.0, 1.0).astype(np.float32)


def mirror_obs_50d(obs_50d: np.ndarray) -> np.ndarray:
    """Mirror a full 50-D Home observation into Away's Home-canonical frame."""
    ball = obs_50d[:6].copy()
    ball[0] = -ball[0]
    ball[3] = -ball[3]
    home_rods = obs_50d[6:26].reshape(4, 5)
    away_rods = obs_50d[26:46].reshape(4, 5)
    goals = obs_50d[46:50]
    flip = np.array([1.0, -1.0, 1.0, 1.0, -1.0], dtype=np.float32)
    new_home = (away_rods * flip).reshape(20)
    new_away = (home_rods * flip).reshape(20)
    new_goals = np.array([-goals[2], goals[3], -goals[0], goals[1]], dtype=np.float32)
    return np.concatenate([ball, new_home, new_away, new_goals]).astype(np.float32)


class AwayVelAdapter(PolicyAdapter):
    """Adapts a Home 50-D/8-D continuous velocity MLP checkpoint to play Away symmetrically."""

    _ACT_FLIP = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float32)

    def __init__(self, adapter: NumpyMLPPolicyAdapter, *, latency_steps: int = 0) -> None:
        self.ad = adapter
        self.latency_steps = max(0, min(3, int(latency_steps)))
        self._obs_delay = (self.latency_steps + 1) // 2
        self._act_delay = self.latency_steps // 2
        self._obs_buf: list[np.ndarray] = []
        self._act_buf: list[np.ndarray] = []

    def reset(self, seed: int | None = None) -> None:
        self.ad.reset(seed)
        self._obs_buf = []
        self._act_buf = [np.zeros(8, dtype=np.float32) for _ in range(4)]

    def act(self, obs_50d: np.ndarray) -> np.ndarray:
        m50 = mirror_obs_50d(obs_50d)
        if not self._obs_buf:
            self._obs_buf = [m50.copy() for _ in range(4)]
        else:
            self._obs_buf = [m50.copy(), *self._obs_buf[:3]]
        delayed_obs = self._obs_buf[self._obs_delay]
        vel_home = np.clip(self.ad.act(delayed_obs)[:8], -1.0, 1.0).astype(np.float32)
        world_away = np.clip(vel_home * self._ACT_FLIP, -1.0, 1.0).astype(np.float32)
        self._act_buf = [world_away, *self._act_buf[:3]]
        return self._act_buf[self._act_delay].copy()


class AwayVelPairAdapter(PolicyAdapter):
    """Adapts a Home vel_pair MLP checkpoint to play the Away side cleanly."""

    def __init__(
        self,
        adapter: NumpyMLPPolicyAdapter,
        cd_steps: int | None = None,
        settle_max: float | None = None,
        w_spin_max: float = 40.0,
    ) -> None:
        self.ad = adapter
        self.cd_steps = int(adapter.pair_switch_cooldown_steps if cd_steps is None else cd_steps)
        self.settle_max = float(adapter.inactive_rod_settle_max_cmd if settle_max is None else settle_max)
        self.w_spin_max = float(w_spin_max)
        self.ap = 0
        self.cd = 0

    def reset(self, seed: int | None = None) -> None:
        self.ad.reset(seed)
        self.ap = 0
        self.cd = 0

    def act(self, obs_50d: np.ndarray) -> np.ndarray:
        m50 = mirror_obs_50d(obs_50d)
        cd_norm = np.array([float(self.cd) / max(1, self.cd_steps)], dtype=np.float32)
        m55 = np.concatenate([m50, PAIR_MASKS_4[self.ap], cd_norm]).astype(np.float32)
        out = self.ad.act(m55)
        req_pair = int(round(float(out[0])))
        vel_home = np.clip(out[1:9], -1.0, 1.0)
        can_switch = self.cd == 0
        eff = req_pair if can_switch else self.ap
        switched = can_switch and (eff != self.ap)
        self.ap = eff
        self.cd = self.cd_steps if switched else max(self.cd - 1, 0)
        m_rods = m50[6:26].reshape(4, 5)
        m_spin = np.arctan2(m_rods[:, 1], m_rods[:, 2])
        m_wv = m_rods[:, 4]
        wrap_spin = ( -m_spin + np.pi) % (2.0 * np.pi) - np.pi
        settle_spin = np.clip(
            (8.0 * wrap_spin - 0.08 * m_wv) / max(self.w_spin_max, 1e-6),
            -self.settle_max,
            self.settle_max,
        )
        settle_8 = np.stack([np.zeros_like(settle_spin), settle_spin], axis=-1).reshape(8)
        masked = np.where(PAIR_MASKS_8[eff] > 0.5, vel_home, settle_8)
        flip = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float32)
        return np.clip(masked * flip, -1.0, 1.0).astype(np.float32)


class CallablePolicyAdapter(PolicyAdapter):
    """Wraps a callable classical/scripted policy into a PolicyAdapter."""

    def __init__(
        self,
        fn: Callable[[np.ndarray], np.ndarray],
        reset_fn: Callable[..., None] | None = None,
    ) -> None:
        self.fn = fn
        if reset_fn is not None:
            self._reset_fn = reset_fn
        elif callable(getattr(fn, "reset", None)):
            self._reset_fn = fn.reset
        else:
            self._reset_fn = None

    def reset(self, seed: int | None = None) -> None:
        if self._reset_fn is None:
            return
        try:
            sig = inspect.signature(self._reset_fn)
            if len(sig.parameters) == 0:
                self._reset_fn()
            else:
                self._reset_fn(seed)
        except (TypeError, ValueError):
            self._reset_fn(seed)

    def act(self, obs: np.ndarray) -> np.ndarray:
        action = self.fn(obs)
        arr = np.asarray(action)
        if np.issubdtype(arr.dtype, np.floating):
            return arr.astype(np.float32)
        return arr


def _attach_away_adapter(env: gym.Env, away_adapter: PolicyAdapter | None) -> None:
    if away_adapter is None:
        return
    unwrapped = env.unwrapped
    if callable(getattr(unwrapped, "set_away_policy", None)):
        unwrapped.set_away_policy(away_adapter)
        return
    if hasattr(unwrapped, "_away_policy") and hasattr(unwrapped, "away_policy_name"):
        unwrapped._away_policy = away_adapter
        unwrapped.away_policy_name = "scripted"
        return
    raise TypeError(
        f"Environment {type(unwrapped).__name__} does not accept an external away_adapter."
    )


def evaluate_matchup(
    home_adapter: PolicyAdapter,
    away_adapter: PolicyAdapter | None,
    env_factory: Callable[[], gym.Env],
    n_episodes: int = 10,
    base_seed: int = 100,
) -> dict[str, Any]:
    """Run seeded matchup episodes and aggregate goal, OOB, and step statistics."""
    n_eps = max(1, int(n_episodes))
    home_goals = 0
    away_goals = 0
    oob_count = 0
    oob_home_faults = 0
    oob_away_faults = 0
    dead_reserves = 0
    dead_reserves_gap = 0
    dead_reserves_home = 0
    dead_reserves_away = 0
    dribble_adj_eps = 0
    dribble_skip_eps = 0
    dribble_3bar_12_eps = 0
    dribble_3bar_23_eps = 0
    dribble_3bar_13_eps = 0
    dribble_5bar_eps = 0
    pass_53_eps = 0
    pass_53_catch_eps = 0
    bank_eps = 0
    skill_goals = 0
    adj_drib_goals = 0
    skip_drib_goals = 0
    pass_53_goals = 0
    bank_goals = 0
    multi_bank_goals = 0
    possession_s_list: list[float] = []
    step_counts: list[int] = []
    episode_rewards: list[float] = []

    env = env_factory()
    try:
        _attach_away_adapter(env, away_adapter)
        for i in range(n_eps):
            ep_seed = int(base_seed) + i
            home_adapter.reset(ep_seed)
            if away_adapter is not None:
                away_adapter.reset(ep_seed)
            obs, info = env.reset(seed=ep_seed)
            steps = 0
            ep_reward = 0.0
            last_info = info
            while True:
                action = home_adapter.act(obs)
                obs, reward, terminated, truncated, last_info = env.step(action)
                ep_reward += float(reward)
                steps += 1
                if terminated or truncated:
                    break
            h_goal = bool(last_info.get("home_goal", False))
            a_goal = bool(last_info.get("away_goal", False))
            ep_oob = bool(last_info.get("oob", False))
            ep_oob_h = bool(last_info.get("oob_home_fault", False))
            ep_oob_a = bool(last_info.get("oob_away_fault", False))
            home_goals += int(h_goal)
            away_goals += int(a_goal)
            oob_count += int(ep_oob)
            oob_home_faults += int(ep_oob_h)
            oob_away_faults += int(ep_oob_a)
            dead_reserves += int(round(float(last_info.get("dead_ball_reserves", 0.0))))
            dead_reserves_gap += int(round(float(last_info.get("dead_ball_reserves_gap", 0.0))))
            dead_reserves_home += int(round(float(last_info.get("dead_ball_reserves_home", 0.0))))
            dead_reserves_away += int(round(float(last_info.get("dead_ball_reserves_away", 0.0))))
            dribble_adj_eps += int(float(last_info.get("skill_dribble_adj", 0.0)) > 0)
            dribble_skip_eps += int(float(last_info.get("skill_dribble_skip", 0.0)) > 0)
            dribble_3bar_12_eps += int(float(last_info.get("skill_dribble_3bar_12", 0.0)) > 0)
            dribble_3bar_23_eps += int(float(last_info.get("skill_dribble_3bar_23", 0.0)) > 0)
            dribble_3bar_13_eps += int(float(last_info.get("skill_dribble_3bar_13", 0.0)) > 0)
            dribble_5bar_eps += int(float(last_info.get("skill_dribble_5bar", 0.0)) > 0)
            pass_53_eps += int(float(last_info.get("skill_pass_5_to_3", 0.0)) > 0)
            pass_53_catch_eps += int(float(last_info.get("skill_pass_5_to_3_catch", 0.0)) > 0)
            bank_eps += int(float(last_info.get("skill_sidewall_bounces", 0.0)) > 0)
            skill_goals += int(float(last_info.get("skill_assisted_goal", 0.0)) > 0)
            adj_drib_goals += int(float(last_info.get("skill_goal_adj_dribble", 0.0)) > 0)
            skip_drib_goals += int(float(last_info.get("skill_goal_skip_dribble", 0.0)) > 0)
            pass_53_goals += int(float(last_info.get("skill_goal_pass_53", 0.0)) > 0)
            bank_goals += int(float(last_info.get("skill_goal_bank", 0.0)) > 0)
            multi_bank_goals += int(float(last_info.get("skill_goal_multi_bank", 0.0)) > 0)
            possession_s_list.append(float(last_info.get("home_possession_s", 0.0)))
            step_counts.append(steps)
            episode_rewards.append(ep_reward)
    finally:
        env.close()

    home_wins = home_goals + oob_away_faults
    away_wins = away_goals + oob_home_faults
    draws = n_eps - home_wins - away_wins
    return {
        "n_episodes": n_eps,
        "home_goals": home_goals,
        "away_goals": away_goals,
        "home_wins": home_wins,
        "away_wins": away_wins,
        "draws": draws,
        "oob": oob_count,
        "oob_home_faults": oob_home_faults,
        "oob_away_faults": oob_away_faults,
        "dead_ball_reserves": dead_reserves,
        "dead_ball_reserves_gap": dead_reserves_gap,
        "dead_ball_reserves_home": dead_reserves_home,
        "dead_ball_reserves_away": dead_reserves_away,
        "mean_dead_ball_reserves": float(dead_reserves / n_eps),
        "mean_dead_ball_reserves_gap": float(dead_reserves_gap / n_eps),
        "mean_dead_ball_reserves_home": float(dead_reserves_home / n_eps),
        "mean_dead_ball_reserves_away": float(dead_reserves_away / n_eps),
        "dribble_adj_rate": float(dribble_adj_eps / n_eps),
        "dribble_skip_rate": float(dribble_skip_eps / n_eps),
        "dribble_3bar_12_rate": float(dribble_3bar_12_eps / n_eps),
        "dribble_3bar_23_rate": float(dribble_3bar_23_eps / n_eps),
        "dribble_3bar_13_rate": float(dribble_3bar_13_eps / n_eps),
        "dribble_5bar_rate": float(dribble_5bar_eps / n_eps),
        "pass_5_to_3_rate": float(pass_53_eps / n_eps),
        "pass_5_to_3_catch_rate": float(pass_53_catch_eps / n_eps),
        "sidewall_bounce_rate": float(bank_eps / n_eps),
        "skill_assisted_goals": skill_goals,
        "skill_assisted_goal_rate": float(skill_goals / n_eps),
        "skill_share_of_goals": float(skill_goals / max(1, home_goals)),
        "goal_adj_dribble": adj_drib_goals,
        "goal_skip_dribble": skip_drib_goals,
        "goal_pass_53": pass_53_goals,
        "goal_bank": bank_goals,
        "goal_multi_bank": multi_bank_goals,
        "mean_possession_s": float(np.mean(possession_s_list) if possession_s_list else 0.0),
        "mean_steps": float(np.mean(step_counts)),
        "mean_reward": float(np.mean(episode_rewards)),
        "home_win_rate": float(home_wins / n_eps),
    }
