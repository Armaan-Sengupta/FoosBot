#!/usr/bin/env python3
"""CPU-only hardware deployment & tactical skill forensics over 100+ rollouts.

Computes and plots without touching GPUs:
  1. Action-Space Spectral Analysis (FFT / Welch PSD over 0-50 Hz at 100 Hz control rate),
     measuring high-frequency chattering fraction above 15 Hz and 20 Hz actuator bandwidths.
  2. Control Effort & Duty-Cycle Distributions (histograms + p50/p95/p99 vs. hardware thermal
     and mechanical limits: RMS slide force/current on 42BLS80-24-01, RMS spin torque/current
     on M8325s + ODrive S1, peak angular/linear velocity, and step action delta ||a_t - a_{t-1}||_2).
  3. State-Visitation & Skill Decomposition: shot velocity distributions, inter-rod pass & catch
     completion rates, defensive save/block rates, self-goals, OOB breakdown by 5 physical exit
     zones, 2D pitch visitation heatmaps, and explicit pi_bank bank-shot conversion vs. accidental
     straight goals.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any

# Strictly CPU execution so diagnostics never contend with GPU training.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from sim.actions.wrappers import wrap_action_mode
from sim.classical.controller import ClassicalFoosballPolicy
from sim.envs.env import FoosballEnv, ROD_NAMES
from sim.eval.adapter import CallablePolicyAdapter, NumpyMLPPolicyAdapter, _attach_away_adapter

SIM_ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = SIM_ROOT / "runs" / "skills"

# Control loop & physical hardware constants (matching table_spec.py & Capstone BOM)
CTRL_HZ: float = 100.0
NYQUIST_HZ: float = 50.0
PSD_N_BINS: int = 129  # 0..50 Hz uniform grid
FREQ_GRID_HZ: np.ndarray = np.linspace(0.0, NYQUIST_HZ, PSD_N_BINS, dtype=np.float64)

# 42BLS80-24-01 + 20T GT2 pulley (r = 6.366 mm, eff = 0.95, Kt = 0.185 Nm / 4.8 A = 0.03854 Nm/A)
PULLEY_R_M: float = 0.006366
BELT_EFF: float = 0.95
SLIDE_KT_NM_PER_A: float = 0.185 / 4.8
SLIDE_FORCE_PER_AMP: float = (SLIDE_KT_NM_PER_A * BELT_EFF) / PULLEY_R_M  # ~5.752 N/A
SLIDE_THERMAL_CONT_N: float = 4.8 * SLIDE_FORCE_PER_AMP  # ~27.6 N (4.8 A rated continuous)
SLIDE_MECH_CAP_N: float = 81.0  # +/-81 N GT2 belt limit
SLIDE_V_MAX_MPS: float = 1.50

# M8325s ~120KV + ODrive S1 (Kt = 60 / (2*pi*120) = 0.07958 Nm/A)
SPIN_KT_NM_PER_A: float = 60.0 / (2.0 * math.pi * 120.0)
SPIN_ODRIVE_THERMAL_NM: float = 25.0 * SPIN_KT_NM_PER_A  # ~1.99 Nm (25 A free-air continuous)
SPIN_MECH_CAP_NM: float = 3.32  # +/-3.32 Nm M8325s continuous torque cap
SPIN_W_MAX_RADS: float = 40.0

OOB_ZONES: tuple[str, ...] = (
    "sidewall_pos_y",
    "sidewall_neg_y",
    "attacking_endwall_pos_x",
    "defending_endwall_neg_x",
    "midfield_vertical_pop",
)


def _classify_oob_zone(exit_pos: np.ndarray) -> str:
    """Classify ball OOB exit location into one of 5 physical cabinet boundary zones."""
    bx, by, _bz = float(exit_pos[0]), float(exit_pos[1]), float(exit_pos[2])
    if by > 0.30 and abs(bx) <= 0.56:
        return "sidewall_pos_y"
    if by < -0.30 and abs(bx) <= 0.56:
        return "sidewall_neg_y"
    if bx > 0.45:
        return "attacking_endwall_pos_x"
    if bx < -0.45:
        return "defending_endwall_neg_x"
    if abs(by) >= abs(bx) * (0.34 / 0.60):
        return "sidewall_pos_y" if by >= 0.0 else "sidewall_neg_y"
    return "midfield_vertical_pop"


def _channel_psd_on_grid(sig_2d: np.ndarray, fs: float = CTRL_HZ) -> np.ndarray:
    """Compute one-sided Hann-windowed PSD (units^2/Hz) for (T, C) interpolated onto FREQ_GRID_HZ."""
    t_len, n_ch = sig_2d.shape
    if t_len < 16:
        return np.zeros((n_ch, PSD_N_BINS), dtype=np.float64)

    # Use overlapping 64-step Welch segments when T >= 64, else full T-step Hann periodogram
    seg_len = min(64, t_len)
    step = max(16, seg_len // 2)
    starts = list(range(0, max(1, t_len - seg_len + 1), step))
    win = np.hanning(seg_len)[:, None]
    win_norm = float(fs * np.sum(win[:, 0] ** 2))
    n_fft = 256
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    psd_acc = np.zeros((len(freqs), n_ch), dtype=np.float64)
    for s in starts:
        chunk = sig_2d[s : s + seg_len]
        detrended = chunk - np.mean(chunk, axis=0, keepdims=True)
        w_chunk = detrended * win
        fft_vals = np.fft.rfft(w_chunk, n=n_fft, axis=0)
        p = (np.abs(fft_vals) ** 2) / max(win_norm, 1e-12)
        p[1:-1] *= 2.0
        psd_acc += p
    psd_mean = psd_acc / len(starts)

    out = np.zeros((n_ch, PSD_N_BINS), dtype=np.float64)
    for c in range(n_ch):
        out[c] = np.interp(FREQ_GRID_HZ, freqs, psd_mean[:, c])
    return out


def _rollout_worker(args: tuple[str, str, int, int, int]) -> dict[str, Any]:
    ckpt_str, task_mode, n_eps, base_seed, latency_steps = args
    adp = NumpyMLPPolicyAdapter(Path(ckpt_str), clip_obs=10.0)
    is_drill = task_mode in ("drill_dribble", "drill_bank", "drill_pass")
    reset_mode = task_mode if is_drill else "random"
    max_steps = 500 if task_mode == "drill_dribble" else (600 if is_drill else 3000)

    use_latency_obs = int(adp.obs_mean.shape[0]) == 96
    base_env = FoosballEnv(
        task="B",
        task_mode=task_mode,
        obs_mode="full",
        latency_obs=use_latency_obs,
        reset_mode=reset_mode,
        away_policy="zero",
        domain_rand=False,
        max_episode_steps=max_steps,
        dead_ball_reserve_steps=0 if is_drill else 150,
        dead_ball_unreachable_steps=50,
        dead_ball_reachable_steps=200,
        oob_fault_loss=True,
        max_active_rods=2,
        latency_steps=latency_steps,
        slide_cmd_ema_alpha=0.65 if use_latency_obs else 1.0,
    )
    env = wrap_action_mode(base_env, mode=adp.action_mode)
    c_hard = ClassicalFoosballPolicy(team="away", difficulty="hard", obs_spin_encoding="sincos")
    c_hard.configure_from_model(base_env.model)
    away_adp = CallablePolicyAdapter(c_hard)
    _attach_away_adapter(env, away_adp)

    m = base_env.model
    d = base_env.data
    home_slide_aids = [int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"home_{r}_slide_act")) for r in ROD_NAMES]
    home_spin_aids = [int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"home_{r}_spin_act")) for r in ROD_NAMES]
    home_slide_vadr = [int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"home_{r}_slide")]) for r in ROD_NAMES]
    home_spin_vadr = [int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"home_{r}_spin")]) for r in ROD_NAMES]

    psd_raw_slide_list: list[np.ndarray] = []
    psd_raw_spin_list: list[np.ndarray] = []
    psd_eff_slide_list: list[np.ndarray] = []
    psd_eff_spin_list: list[np.ndarray] = []

    ep_rms_slide_force_maxrod: list[float] = []
    ep_rms_spin_torque_maxrod: list[float] = []
    ep_peak_spin_w: list[float] = []
    ep_peak_slide_v: list[float] = []
    ep_duty_cycle: list[float] = []
    action_deltas: list[float] = []
    eff_cmd_deltas: list[float] = []

    shot_speeds_mps: list[float] = []
    goal_speeds_mps: list[float] = []
    pitch_hist = np.zeros((24, 14), dtype=np.int64)
    oob_home_zones = {z: 0 for z in OOB_ZONES}
    oob_away_zones = {z: 0 for z in OOB_ZONES}

    counts = {
        "n_episodes": 0,
        "total_steps": 0,
        "home_goals": 0,
        "away_goals": 0,
        "draws": 0,
        "own_goals": 0,
        "oob_total": 0,
        "oob_home_faults": 0,
        "oob_away_faults": 0,
        "shots_on_target": 0,
        "incoming_shots_faced": 0,
        "defensive_saves": 0,
        "pass_attempts_fwd": 0,
        "pass_any_completed": 0,
        "pass_5_to_3_completed": 0,
        "pass_5_to_3_caught": 0,
        "dribble_adj_eps": 0,
        "dribble_skip_eps": 0,
        "dribble_12_eps": 0,
        "dribble_23_eps": 0,
        "dribble_13_eps": 0,
        "bank_shot_attempts": 0,
        "goals_bank_1wall": 0,
        "goals_bank_multiwall": 0,
        "goals_straight": 0,
        "goals_adj_dribble": 0,
        "goals_skip_dribble": 0,
        "goals_pass_53": 0,
        "goals_skill_any": 0,
    }

    try:
        for i in range(n_eps):
            ep_seed = base_seed + i
            adp.reset(ep_seed)
            away_adp.reset(ep_seed)
            obs, info = env.reset(seed=ep_seed)

            raw_acts: list[np.ndarray] = []
            eff_cmds: list[np.ndarray] = []
            slide_forces: list[np.ndarray] = []
            spin_torques: list[np.ndarray] = []
            slide_vels: list[np.ndarray] = []
            spin_vels: list[np.ndarray] = []

            prev_act: np.ndarray | None = None
            prev_eff: np.ndarray | None = None
            last_inbounds_pos = base_env._ball_pos().copy()
            ep_had_bank_shot_attempt = False
            ep_had_pass_attempt = False

            while True:
                prev_ball_p = base_env._ball_pos().copy()
                prev_ball_v = base_env._ball_vel().copy()
                if abs(prev_ball_p[0]) <= 0.60 and abs(prev_ball_p[1]) <= 0.34 and prev_ball_p[2] <= 0.16:
                    last_inbounds_pos = prev_ball_p.copy()
                    ix = int(np.clip((prev_ball_p[0] + 0.60) / 1.20 * 24, 0, 23))
                    iy = int(np.clip((prev_ball_p[1] + 0.34) / 0.68 * 14, 0, 13))
                    pitch_hist[ix, iy] += 1

                # Detect incoming opponent shot toward Home goal mouth (|y_proj| <= 0.14, vx <= -0.4)
                incoming_on_goal = False
                if prev_ball_v[0] <= -0.4 and prev_ball_p[0] >= -0.60:
                    dt_g = (-0.60 - prev_ball_p[0]) / prev_ball_v[0]
                    if 0.0 <= dt_g <= 1.2 and abs(prev_ball_p[1] + prev_ball_v[1] * dt_g) <= 0.14:
                        incoming_on_goal = True

                act = np.asarray(adp.act(obs), dtype=np.float32)
                act_8 = act[1:9] if act.shape[0] == 9 else act[:8]
                obs, _rew, term, trunc, info = env.step(act)

                # Read actual applied normalized actuator commands & MuJoCo actuator forces
                eff_slide = np.array([d.ctrl[aid] / SLIDE_V_MAX_MPS for aid in home_slide_aids], dtype=np.float32)
                eff_spin = np.array([d.ctrl[aid] / SPIN_W_MAX_RADS for aid in home_spin_aids], dtype=np.float32)
                eff_8 = np.stack([eff_slide, eff_spin], axis=-1).reshape(8)

                f_slide = np.array([d.actuator_force[aid] for aid in home_slide_aids], dtype=np.float64)
                t_spin = np.array([d.actuator_force[aid] for aid in home_spin_aids], dtype=np.float64)
                v_slide = np.array([d.qvel[v] for v in home_slide_vadr], dtype=np.float64)
                w_spin = np.array([d.qvel[v] for v in home_spin_vadr], dtype=np.float64)

                raw_acts.append(act_8.astype(np.float64))
                eff_cmds.append(eff_8.astype(np.float64))
                slide_forces.append(f_slide)
                spin_torques.append(t_spin)
                slide_vels.append(v_slide)
                spin_vels.append(w_spin)

                if prev_act is not None:
                    action_deltas.append(float(np.linalg.norm(act_8 - prev_act)))
                if prev_eff is not None:
                    eff_cmd_deltas.append(float(np.linalg.norm(eff_8 - prev_eff)))
                prev_act = act_8.copy()
                prev_eff = eff_8.copy()

                cur_ball_p = base_env._ball_pos()
                cur_ball_v = base_env._ball_vel()
                cur_spd = float(np.linalg.norm(cur_ball_v))
                step_ev = info.get("step_events", {})

                if step_ev.get("shot_on_target", 0.0) > 0:
                    counts["shots_on_target"] += 1
                    shot_speeds_mps.append(cur_spd)
                if step_ev.get("save_block", 0.0) > 0:
                    counts["defensive_saves"] += 1
                    counts["incoming_shots_faced"] += 1
                elif term and info.get("away_goal", 0.0) > 0 and incoming_on_goal:
                    counts["incoming_shots_faced"] += 1

                # Track forward pass attempts from Home def/mid and sidewall bank shot attempts
                if info.get("step_touched", False) and cur_ball_p[0] < 0.05 and cur_ball_v[0] > 0.35:
                    ep_had_pass_attempt = True
                if int(info.get("skill_sidewall_bounces", 0)) > 0 and cur_ball_v[0] > 0.35:
                    ep_had_bank_shot_attempt = True

                if term or trunc:
                    if info.get("home_goal", 0.0) > 0:
                        goal_speeds_mps.append(max(cur_spd, float(np.linalg.norm(prev_ball_v))))
                    if info.get("oob", 0.0) > 0:
                        # Use boundary crossing proxy (blend of last_inbounds_pos and final pos)
                        zone = _classify_oob_zone(0.5 * (last_inbounds_pos + cur_ball_p))
                        counts["oob_total"] += 1
                        if info.get("oob_home_fault", 0.0) > 0:
                            counts["oob_home_faults"] += 1
                            oob_home_zones[zone] += 1
                        elif info.get("oob_away_fault", 0.0) > 0:
                            counts["oob_away_faults"] += 1
                            oob_away_zones[zone] += 1
                    break

            counts["n_episodes"] += 1
            t_ep = len(raw_acts)
            counts["total_steps"] += t_ep

            raw_arr = np.asarray(raw_acts, dtype=np.float64)
            eff_arr = np.asarray(eff_cmds, dtype=np.float64)
            f_arr = np.asarray(slide_forces, dtype=np.float64)
            tau_arr = np.asarray(spin_torques, dtype=np.float64)
            sv_arr = np.asarray(slide_vels, dtype=np.float64)
            sw_arr = np.asarray(spin_vels, dtype=np.float64)

            if t_ep >= 16:
                psd_raw_slide_list.append(np.mean(_channel_psd_on_grid(raw_arr[:, 0::2]), axis=0))
                psd_raw_spin_list.append(np.mean(_channel_psd_on_grid(raw_arr[:, 1::2]), axis=0))
                psd_eff_slide_list.append(np.mean(_channel_psd_on_grid(eff_arr[:, 0::2]), axis=0))
                psd_eff_spin_list.append(np.mean(_channel_psd_on_grid(eff_arr[:, 1::2]), axis=0))

            rms_f_per_rod = np.sqrt(np.mean(f_arr ** 2, axis=0))
            rms_tau_per_rod = np.sqrt(np.mean(tau_arr ** 2, axis=0))
            ep_rms_slide_force_maxrod.append(float(np.max(rms_f_per_rod)))
            ep_rms_spin_torque_maxrod.append(float(np.max(rms_tau_per_rod)))
            ep_peak_slide_v.append(float(np.max(np.abs(sv_arr))))
            ep_peak_spin_w.append(float(np.max(np.abs(sw_arr))))
            ep_duty_cycle.append(float(np.mean(np.abs(eff_arr) > 0.05)))

            h_goal = bool(info.get("home_goal", 0.0) > 0)
            a_goal = bool(info.get("away_goal", 0.0) > 0)
            if h_goal:
                counts["home_goals"] += 1
                wb = int(round(float(info.get("skill_max_shot_wall_bounces", 0.0))))
                if wb >= 2:
                    counts["goals_bank_multiwall"] += 1
                elif wb == 1 or float(info.get("skill_goal_bank", 0.0)) > 0:
                    counts["goals_bank_1wall"] += 1
                else:
                    counts["goals_straight"] += 1
                if float(info.get("skill_goal_adj_dribble", 0.0)) > 0:
                    counts["goals_adj_dribble"] += 1
                if float(info.get("skill_goal_skip_dribble", 0.0)) > 0:
                    counts["goals_skip_dribble"] += 1
                if float(info.get("skill_goal_pass_53", 0.0)) > 0:
                    counts["goals_pass_53"] += 1
                if float(info.get("skill_assisted_goal", 0.0)) > 0:
                    counts["goals_skill_any"] += 1
            elif a_goal:
                counts["away_goals"] += 1
                if float(info.get("own_goal", 0.0)) > 0:
                    counts["own_goals"] += 1
            elif info.get("oob", 0.0) == 0:
                counts["draws"] += 1

            if ep_had_bank_shot_attempt or float(info.get("skill_sidewall_bounces", 0.0)) > 0:
                counts["bank_shot_attempts"] += 1
            if ep_had_pass_attempt or float(info.get("skill_pass_5_to_3", 0.0)) > 0:
                counts["pass_attempts_fwd"] += 1
            if float(info.get("pass_completed", 0.0)) > 0:
                counts["pass_any_completed"] += 1
            if float(info.get("skill_pass_5_to_3", 0.0)) > 0:
                counts["pass_5_to_3_completed"] += 1
            if float(info.get("skill_pass_5_to_3_catch", 0.0)) > 0:
                counts["pass_5_to_3_caught"] += 1
            if float(info.get("skill_dribble_adj", 0.0)) > 0:
                counts["dribble_adj_eps"] += 1
            if float(info.get("skill_dribble_skip", 0.0)) > 0:
                counts["dribble_skip_eps"] += 1
            if float(info.get("skill_dribble_3bar_12", 0.0)) > 0:
                counts["dribble_12_eps"] += 1
            if float(info.get("skill_dribble_3bar_23", 0.0)) > 0:
                counts["dribble_23_eps"] += 1
            if float(info.get("skill_dribble_3bar_13", 0.0)) > 0:
                counts["dribble_13_eps"] += 1
    finally:
        env.close()

    # Thin step-level delta arrays to at most 8,000 samples per worker to keep IPC tiny
    if len(action_deltas) > 8000:
        idx = np.linspace(0, len(action_deltas) - 1, 8000, dtype=np.int64)
        action_deltas = [action_deltas[j] for j in idx]
        eff_cmd_deltas = [eff_cmd_deltas[j] for j in idx]

    return {
        "counts": counts,
        "oob_home_zones": oob_home_zones,
        "oob_away_zones": oob_away_zones,
        "pitch_hist": pitch_hist.tolist(),
        "psd_raw_slide": np.mean(psd_raw_slide_list, axis=0).tolist() if psd_raw_slide_list else [],
        "psd_raw_spin": np.mean(psd_raw_spin_list, axis=0).tolist() if psd_raw_spin_list else [],
        "psd_eff_slide": np.mean(psd_eff_slide_list, axis=0).tolist() if psd_eff_slide_list else [],
        "psd_eff_spin": np.mean(psd_eff_spin_list, axis=0).tolist() if psd_eff_spin_list else [],
        "n_psd_eps": len(psd_raw_slide_list),
        "ep_rms_slide_force_maxrod": ep_rms_slide_force_maxrod,
        "ep_rms_spin_torque_maxrod": ep_rms_spin_torque_maxrod,
        "ep_peak_slide_v": ep_peak_slide_v,
        "ep_peak_spin_w": ep_peak_spin_w,
        "ep_duty_cycle": ep_duty_cycle,
        "action_deltas": action_deltas,
        "eff_cmd_deltas": eff_cmd_deltas,
        "shot_speeds_mps": shot_speeds_mps,
        "goal_speeds_mps": goal_speeds_mps,
    }


def _hf_power_fraction(psd: np.ndarray, cutoff_hz: float) -> float:
    ac_mask = FREQ_GRID_HZ >= 0.5
    hf_mask = FREQ_GRID_HZ >= cutoff_hz
    tot = float(np.trapezoid(psd[ac_mask], FREQ_GRID_HZ[ac_mask]))
    if tot <= 1e-12:
        return 0.0
    hf = float(np.trapezoid(psd[hf_mask], FREQ_GRID_HZ[hf_mask]))
    return float(np.clip(hf / tot, 0.0, 1.0))


def _dist_stats(vals: list[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def analyze_policy(
    name: str,
    ckpt_path: Path,
    task_mode: str,
    *,
    n_episodes: int = 120,
    workers: int = 8,
    latency_steps: int = 2,
    base_seed: int = 7000,
) -> dict[str, Any]:
    n_eps = max(100, int(n_episodes))
    n_w = max(1, min(int(workers), n_eps))
    q, rem = divmod(n_eps, n_w)
    tasks = []
    cur = base_seed
    for idx in range(n_w):
        cnt = q + (1 if idx < rem else 0)
        if cnt > 0:
            tasks.append((str(ckpt_path), task_mode, cnt, cur, int(latency_steps)))
            cur += cnt

    if n_w == 1 or len(tasks) == 1:
        chunks = [_rollout_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as pool:
            chunks = list(pool.map(_rollout_worker, tasks))

    agg_counts: dict[str, int] = {}
    oob_h_zones = {z: 0 for z in OOB_ZONES}
    oob_a_zones = {z: 0 for z in OOB_ZONES}
    pitch_hist = np.zeros((24, 14), dtype=np.int64)

    psd_rs_w, psd_rp_w, psd_es_w, psd_ep_w = [], [], [], []
    psd_weights = []
    rms_f, rms_tau, pk_v, pk_w, duty, a_del, u_del, sh_spd, gl_spd = [], [], [], [], [], [], [], [], []

    for ch in chunks:
        for k, v in ch["counts"].items():
            agg_counts[k] = agg_counts.get(k, 0) + int(v)
        for z in OOB_ZONES:
            oob_h_zones[z] += int(ch["oob_home_zones"][z])
            oob_a_zones[z] += int(ch["oob_away_zones"][z])
        pitch_hist += np.asarray(ch["pitch_hist"], dtype=np.int64)
        w_n = int(ch["n_psd_eps"])
        if w_n > 0 and ch["psd_raw_slide"]:
            psd_rs_w.append(np.asarray(ch["psd_raw_slide"], dtype=np.float64) * w_n)
            psd_rp_w.append(np.asarray(ch["psd_raw_spin"], dtype=np.float64) * w_n)
            psd_es_w.append(np.asarray(ch["psd_eff_slide"], dtype=np.float64) * w_n)
            psd_ep_w.append(np.asarray(ch["psd_eff_spin"], dtype=np.float64) * w_n)
            psd_weights.append(w_n)
        rms_f.extend(ch["ep_rms_slide_force_maxrod"])
        rms_tau.extend(ch["ep_rms_spin_torque_maxrod"])
        pk_v.extend(ch["ep_peak_slide_v"])
        pk_w.extend(ch["ep_peak_spin_w"])
        duty.extend(ch["ep_duty_cycle"])
        a_del.extend(ch["action_deltas"])
        u_del.extend(ch["eff_cmd_deltas"])
        sh_spd.extend(ch["shot_speeds_mps"])
        gl_spd.extend(ch["goal_speeds_mps"])

    tot_psd_w = max(1, sum(psd_weights))
    psd_raw_slide = np.sum(psd_rs_w, axis=0) / tot_psd_w if psd_rs_w else np.zeros(PSD_N_BINS)
    psd_raw_spin = np.sum(psd_rp_w, axis=0) / tot_psd_w if psd_rp_w else np.zeros(PSD_N_BINS)
    psd_eff_slide = np.sum(psd_es_w, axis=0) / tot_psd_w if psd_es_w else np.zeros(PSD_N_BINS)
    psd_eff_spin = np.sum(psd_ep_w, axis=0) / tot_psd_w if psd_ep_w else np.zeros(PSD_N_BINS)

    rms_i_slide = [f / SLIDE_FORCE_PER_AMP for f in rms_f]
    rms_i_spin = [t / SPIN_KT_NM_PER_A for t in rms_tau]

    f_stats = _dist_stats(rms_f)
    tau_stats = _dist_stats(rms_tau)
    i_slide_stats = _dist_stats(rms_i_slide)
    i_spin_stats = _dist_stats(rms_i_spin)
    pk_v_stats = _dist_stats(pk_v)
    pk_w_stats = _dist_stats(pk_w)
    duty_stats = _dist_stats(duty)
    adel_stats = _dist_stats(a_del)
    udel_stats = _dist_stats(u_del)

    tot_eps = max(1, agg_counts["n_episodes"])
    tot_goals = agg_counts["home_goals"]
    bank_goals = agg_counts["goals_bank_1wall"] + agg_counts["goals_bank_multiwall"]

    spectral = {
        "raw_slide_gt_15hz_frac": _hf_power_fraction(psd_raw_slide, 15.0),
        "raw_slide_gt_20hz_frac": _hf_power_fraction(psd_raw_slide, 20.0),
        "raw_spin_gt_15hz_frac": _hf_power_fraction(psd_raw_spin, 15.0),
        "raw_spin_gt_20hz_frac": _hf_power_fraction(psd_raw_spin, 20.0),
        "eff_slide_gt_15hz_frac": _hf_power_fraction(psd_eff_slide, 15.0),
        "eff_slide_gt_20hz_frac": _hf_power_fraction(psd_eff_slide, 20.0),
        "eff_spin_gt_15hz_frac": _hf_power_fraction(psd_eff_spin, 15.0),
        "eff_spin_gt_20hz_frac": _hf_power_fraction(psd_eff_spin, 20.0),
        "freqs_hz": FREQ_GRID_HZ.tolist(),
        "psd_raw_slide": psd_raw_slide.tolist(),
        "psd_raw_spin": psd_raw_spin.tolist(),
        "psd_eff_slide": psd_eff_slide.tolist(),
        "psd_eff_spin": psd_eff_spin.tolist(),
    }

    hardware_safety = {
        "rms_slide_force_N": f_stats,
        "rms_slide_current_A": i_slide_stats,
        "rms_spin_torque_Nm": tau_stats,
        "rms_spin_current_A": i_spin_stats,
        "peak_slide_vel_mps": pk_v_stats,
        "peak_spin_vel_rads": pk_w_stats,
        "duty_cycle": duty_stats,
        "raw_action_delta_l2": adel_stats,
        "eff_cmd_delta_l2": udel_stats,
        "p99_within_slide_mech_cap": bool(f_stats["p99"] <= SLIDE_MECH_CAP_N),
        "p99_within_slide_thermal_cont": bool(f_stats["p99"] <= SLIDE_THERMAL_CONT_N),
        "p99_within_spin_mech_cap": bool(tau_stats["p99"] <= SPIN_MECH_CAP_NM),
        "p99_within_spin_odrive_thermal": bool(tau_stats["p99"] <= SPIN_ODRIVE_THERMAL_NM),
        "p99_within_spin_vel_cap": bool(pk_w_stats["p99"] <= SPIN_W_MAX_RADS * 1.05),
    }

    skill_decomp = {
        "n_episodes": tot_eps,
        "total_steps": agg_counts["total_steps"],
        "goal_rate": float(tot_goals / tot_eps),
        "concede_rate": float(agg_counts["away_goals"] / tot_eps),
        "own_goal_rate": float(agg_counts["own_goals"] / tot_eps),
        "oob_home_fault_rate": float(agg_counts["oob_home_faults"] / tot_eps),
        "oob_away_fault_rate": float(agg_counts["oob_away_faults"] / tot_eps),
        "oob_home_zones": oob_h_zones,
        "oob_away_zones": oob_a_zones,
        "defensive_save_rate_per_shot": float(agg_counts["defensive_saves"] / max(1, agg_counts["incoming_shots_faced"])),
        "defensive_saves_per_ep": float(agg_counts["defensive_saves"] / tot_eps),
        "pass_any_per_ep": float(agg_counts["pass_any_completed"] / tot_eps),
        "pass_5_to_3_completion_per_attempt": float(agg_counts["pass_5_to_3_completed"] / max(1, agg_counts["pass_attempts_fwd"])),
        "pass_5_to_3_rate": float(agg_counts["pass_5_to_3_completed"] / tot_eps),
        "pass_5_to_3_catch_rate": float(agg_counts["pass_5_to_3_caught"] / tot_eps),
        "dribble_adj_rate": float(agg_counts["dribble_adj_eps"] / tot_eps),
        "dribble_skip_rate": float(agg_counts["dribble_skip_eps"] / tot_eps),
        "dribble_12_rate": float(agg_counts["dribble_12_eps"] / tot_eps),
        "dribble_23_rate": float(agg_counts["dribble_23_eps"] / tot_eps),
        "dribble_13_rate": float(agg_counts["dribble_13_eps"] / tot_eps),
        "bank_shot_attempts": agg_counts["bank_shot_attempts"],
        "bank_goals_total": bank_goals,
        "bank_goals_1wall": agg_counts["goals_bank_1wall"],
        "bank_goals_multiwall": agg_counts["goals_bank_multiwall"],
        "accidental_straight_goals": agg_counts["goals_straight"],
        "bank_conversion_per_attempt": float(bank_goals / max(1, agg_counts["bank_shot_attempts"])),
        "bank_share_of_goals": float(bank_goals / max(1, tot_goals)),
        "straight_share_of_goals": float(agg_counts["goals_straight"] / max(1, tot_goals)),
        "skill_assisted_share_of_goals": float(agg_counts["goals_skill_any"] / max(1, tot_goals)),
        "shot_speed_mps": _dist_stats(sh_spd),
        "goal_speed_mps": _dist_stats(gl_spd),
    }

    return {
        "name": name,
        "task_mode": task_mode,
        "checkpoint": str(ckpt_path),
        "spectral": spectral,
        "hardware_safety": hardware_safety,
        "skill_decomposition": skill_decomp,
        "_raw_samples": {
            "rms_slide_force_N": rms_f,
            "rms_spin_torque_Nm": rms_tau,
            "peak_spin_vel_rads": pk_w,
            "action_deltas": a_del,
            "shot_speeds_mps": sh_spd,
            "goal_speeds_mps": gl_spd,
            "pitch_hist": pitch_hist.tolist(),
        },
    }


def _plot_spectral(reports: list[dict[str, Any]], out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0), dpi=160)
    fig.suptitle("Action-Space Spectral Analysis (Welch FFT PSD Over 100+ Rollouts @ 100 Hz Control)", fontsize=12, fontweight="bold")
    palette = ["#5c6b73", "#2b5c8f", "#d95f02", "#7570b3", "#1b9e77", "#e7298a", "#66a61e"]

    for idx, rep in enumerate(reports):
        col = palette[idx % len(palette)]
        sp = rep["spectral"]
        f = np.asarray(sp["freqs_hz"])
        psd_s = np.maximum(np.asarray(sp["psd_eff_slide"]), 1e-9)
        psd_w = np.maximum(np.asarray(sp["psd_eff_spin"]), 1e-9)
        lbl_s = f"{rep['name']} (>15Hz: {sp['eff_slide_gt_15hz_frac']:.1%})"
        lbl_w = f"{rep['name']} (>20Hz: {sp['eff_spin_gt_20hz_frac']:.1%})"
        axes[0].semilogy(f[1:], psd_s[1:], lw=2.0, color=col, label=lbl_s)
        axes[1].semilogy(f[1:], psd_w[1:], lw=2.0, color=col, label=lbl_w)

    axes[0].axvline(15.0, color="#c0392b", ls="--", lw=1.5, label="15 Hz Slide Actuator Bandwidth")
    axes[0].axvspan(15.0, 50.0, color="#c0392b", alpha=0.07)
    axes[0].set_title("Linear Slide Command PSD (u_slide)")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Power Spectral Density (cmd²/Hz)")
    axes[0].legend(fontsize=7.8, loc="upper right")
    axes[0].grid(alpha=0.25, which="both")

    axes[1].axvline(20.0, color="#c0392b", ls="--", lw=1.5, label="20 Hz Spin Actuator Bandwidth")
    axes[1].axvspan(20.0, 50.0, color="#c0392b", alpha=0.07)
    axes[1].set_title("Rotational Spin Command PSD (u_spin)")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Power Spectral Density (cmd²/Hz)")
    axes[1].legend(fontsize=7.8, loc="upper right")
    axes[1].grid(alpha=0.25, which="both")

    fig.tight_layout()
    out_p = out_dir / "fft_action_psd.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def _plot_control_effort(reports: list[dict[str, Any]], out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), dpi=160)
    fig.suptitle("Control Effort, RMS Force/Torque & Action-Delta Distributions (100+ Rollouts, 99th Percentile vs. Hardware Caps)", fontsize=11.5, fontweight="bold")
    palette = ["#5c6b73", "#2b5c8f", "#d95f02", "#7570b3", "#1b9e77", "#e7298a", "#66a61e"]

    for idx, rep in enumerate(reports):
        col = palette[idx % len(palette)]
        raw = rep["_raw_samples"]
        hs = rep["hardware_safety"]
        nm = rep["name"]

        # 1. RMS Slide Force (N)
        axes[0, 0].hist(raw["rms_slide_force_N"], bins=22, alpha=0.38, density=True, color=col, label=f"{nm} (p99={hs['rms_slide_force_N']['p99']:.1f}N / {hs['rms_slide_current_A']['p99']:.1f}A)")
        axes[0, 0].axvline(hs["rms_slide_force_N"]["p99"], color=col, ls=":", lw=1.8)

        # 2. RMS Spin Torque (Nm)
        axes[0, 1].hist(raw["rms_spin_torque_Nm"], bins=22, alpha=0.38, density=True, color=col, label=f"{nm} (p99={hs['rms_spin_torque_Nm']['p99']:.2f}Nm / {hs['rms_spin_current_A']['p99']:.1f}A)")
        axes[0, 1].axvline(hs["rms_spin_torque_Nm"]["p99"], color=col, ls=":", lw=1.8)

        # 3. Peak Spin Velocity (rad/s)
        axes[1, 0].hist(raw["peak_spin_vel_rads"], bins=22, alpha=0.38, density=True, color=col, label=f"{nm} (p99={hs['peak_spin_vel_rads']['p99']:.1f} rad/s)")
        axes[1, 0].axvline(hs["peak_spin_vel_rads"]["p99"], color=col, ls=":", lw=1.8)

        # 4. Action Delta ||a_t - a_{t-1}||_2
        if raw["action_deltas"]:
            axes[1, 1].hist(raw["action_deltas"], bins=30, alpha=0.35, density=True, color=col, label=f"{nm} (p99={hs['raw_action_delta_l2']['p99']:.2f})")
            axes[1, 1].axvline(hs["raw_action_delta_l2"]["p99"], color=col, ls=":", lw=1.8)

    axes[0, 0].axvline(SLIDE_THERMAL_CONT_N, color="#d95f02", ls="--", lw=1.8, label=f"42BLS80 Cont. Thermal ({SLIDE_THERMAL_CONT_N:.1f}N / 4.8A)")
    axes[0, 0].axvline(SLIDE_MECH_CAP_N, color="#c0392b", ls="-", lw=2.0, label=f"GT2 Belt Cap ({SLIDE_MECH_CAP_N:.0f}N)")
    axes[0, 0].set_title("Per-Episode Active-Rod RMS Slide Force")
    axes[0, 0].set_xlabel("RMS Slide Force (N)")
    axes[0, 0].set_ylabel("Density")
    axes[0, 0].legend(fontsize=7.3, loc="best")
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].axvline(SPIN_ODRIVE_THERMAL_NM, color="#d95f02", ls="--", lw=1.8, label=f"ODrive S1 25A Thermal ({SPIN_ODRIVE_THERMAL_NM:.2f}Nm)")
    axes[0, 1].axvline(SPIN_MECH_CAP_NM, color="#c0392b", ls="-", lw=2.0, label=f"M8325s Cont. Cap ({SPIN_MECH_CAP_NM:.2f}Nm)")
    axes[0, 1].set_title("Per-Episode Active-Rod RMS Spin Torque")
    axes[0, 1].set_xlabel("RMS Spin Torque (N·m)")
    axes[0, 1].legend(fontsize=7.3, loc="best")
    axes[0, 1].grid(alpha=0.25)

    axes[1, 0].axvline(SPIN_W_MAX_RADS, color="#c0392b", ls="-", lw=2.0, label=f"Servo Speed Cap ({SPIN_W_MAX_RADS:.0f} rad/s)")
    axes[1, 0].set_title("Peak Angular Velocity Distribution (|ω_spin|)")
    axes[1, 0].set_xlabel("Peak Rod Angular Speed (rad/s)")
    axes[1, 0].set_ylabel("Density")
    axes[1, 0].legend(fontsize=7.5, loc="best")
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].set_title("Action Smoothness Distribution (||a_t − a_{t-1}||₂)")
    axes[1, 1].set_xlabel("Step-to-Step L2 Action Delta")
    axes[1, 1].legend(fontsize=7.5, loc="best")
    axes[1, 1].grid(alpha=0.25)

    fig.tight_layout()
    out_p = out_dir / "control_effort_distributions.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def _plot_state_and_skill_decomposition(reports: list[dict[str, Any]], out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.5), dpi=160)
    fig.suptitle("State-Visitation, Shot Speeds, OOB Exit Zones & Skill Goal Decomposition (100+ Rollouts)", fontsize=12, fontweight="bold")
    palette = ["#5c6b73", "#2b5c8f", "#d95f02", "#7570b3", "#1b9e77", "#e7298a", "#66a61e"]

    names = [r["name"] for r in reports]
    x = np.arange(len(reports))

    # 1. Shot & Goal Speed Distributions
    for idx, rep in enumerate(reports):
        spds = rep["_raw_samples"]["shot_speeds_mps"] or rep["_raw_samples"]["goal_speeds_mps"]
        if spds:
            axes[0, 0].hist(
                spds,
                bins=20,
                alpha=0.38,
                density=True,
                color=palette[idx % len(palette)],
                label=f"{rep['name']} (mean={np.mean(spds):.2f} m/s)",
            )
    axes[0, 0].set_title("On-Target Shot & Goal Ball Velocity Distribution")
    axes[0, 0].set_xlabel("Ball Speed (m/s)")
    axes[0, 0].set_ylabel("Density")
    if axes[0, 0].get_legend_handles_labels()[0]:
        axes[0, 0].legend(fontsize=7.8)
    axes[0, 0].grid(alpha=0.25)

    # 2. Goal Decomposition: Bank Goals (1-wall + multi-wall) vs Accidental/Direct Straight Goals & Skill Share
    bank_1 = [r["skill_decomposition"]["bank_goals_1wall"] / max(1, r["skill_decomposition"]["n_episodes"]) * 100 for r in reports]
    bank_m = [r["skill_decomposition"]["bank_goals_multiwall"] / max(1, r["skill_decomposition"]["n_episodes"]) * 100 for r in reports]
    straight = [r["skill_decomposition"]["accidental_straight_goals"] / max(1, r["skill_decomposition"]["n_episodes"]) * 100 for r in reports]
    axes[0, 1].bar(x, straight, 0.52, label="Direct / Accidental Straight Goals", color="#5c6b73")
    axes[0, 1].bar(x, bank_1, 0.52, bottom=straight, label="1-Wall Sidewall Bank Goals", color="#2b5c8f")
    axes[0, 1].bar(x, bank_m, 0.52, bottom=np.array(straight) + np.array(bank_1), label="≥2-Wall Bank Goals", color="#1b9e77")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(names, rotation=16, ha="right", fontsize=8)
    axes[0, 1].set_ylabel("Goals per 100 Episodes")
    axes[0, 1].set_title("Goal Type Decomposition (Bank Conversion vs. Straight Goals)")
    axes[0, 1].legend(fontsize=7.8)
    axes[0, 1].grid(axis="y", alpha=0.25)

    # 3. Home-Fault OOB Breakdown by 5 Physical Cabinet Zones
    zone_colors = ["#2b5c8f", "#d95f02", "#1b9e77", "#c0392b", "#7570b3"]
    bottoms = np.zeros(len(reports), dtype=np.float64)
    for z, zcol in zip(OOB_ZONES, zone_colors):
        vals = np.array([r["skill_decomposition"]["oob_home_zones"][z] / max(1, r["skill_decomposition"]["n_episodes"]) * 100 for r in reports])
        axes[1, 0].bar(x, vals, 0.52, bottom=bottoms, label=z, color=zcol)
        bottoms += vals
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(names, rotation=16, ha="right", fontsize=8)
    axes[1, 0].set_ylabel("Home-Fault OOBs per 100 Episodes (%)")
    axes[1, 0].set_title("Out-of-Bounds (OOB) Breakdown by Ball Exit Zone")
    axes[1, 0].legend(fontsize=7.5, loc="best")
    axes[1, 0].grid(axis="y", alpha=0.25)

    # 4. 2D Ball State-Visitation Heatmap of the primary policy (latest skilled/KotH or last report)
    featured = reports[-1]
    grid = np.asarray(featured["_raw_samples"]["pitch_hist"], dtype=np.float64).T
    grid_prob = grid / max(1.0, float(np.sum(grid))) * 100.0
    im = axes[1, 1].imshow(
        grid_prob,
        origin="lower",
        extent=[-0.60, 0.60, -0.34, 0.34],
        aspect="auto",
        cmap="viridis",
    )
    for rx in (-0.525, -0.375, -0.075, 0.225):
        axes[1, 1].axvline(rx, color="#5bc0eb", ls="--", lw=1.0, alpha=0.7)
    for rx in (-0.225, 0.075, 0.375, 0.525):
        axes[1, 1].axvline(rx, color="#ff6b6b", ls=":", lw=1.0, alpha=0.7)
    fig.colorbar(im, ax=axes[1, 1], label="Ball Occupancy (%)")
    axes[1, 1].set_title(f"2D Ball State-Visitation Heatmap: {featured['name']} (Home Blue → +x)")
    axes[1, 1].set_xlabel("Table X (m, Home Goal -0.60 → Away Goal +0.60)")
    axes[1, 1].set_ylabel("Table Y (m)")

    fig.tight_layout()
    out_p = out_dir / "state_visitation_and_skill_decomposition.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def run_diagnostics_suite(
    skills_dir: Path = SKILLS_DIR,
    *,
    n_episodes: int = 120,
    workers: int = 8,
    latency_steps: int = 2,
) -> dict[str, Any]:
    eval_dir = skills_dir / "eval"
    plots_dir = skills_dir / "plots"
    eval_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[tuple[str, Path, str]] = [
        ("warmstart_seed_2rod", SIM_ROOT / "runs" / "seeds" / "r6_vel_optA_2rod_v2_calm_best.npz", "game_baseline"),
        ("pi_dribble", skills_dir / "pi_dribble" / "best_policy.npz", "drill_dribble"),
        ("pi_bank", skills_dir / "pi_bank" / "best_policy.npz", "drill_bank"),
        ("pi_pass", skills_dir / "pi_pass" / "best_policy.npz", "drill_pass"),
        ("pi_game_baseline", skills_dir / "pi_game_baseline" / "best_policy.npz", "game_baseline"),
        ("pi_game_skilled_4a", skills_dir / "pi_game_skilled_phase4a" / "best_policy.npz", "game_skilled"),
        ("pi_game_skilled_4b_koth", skills_dir / "pi_game_skilled_phase4b_koth" / "best_policy.npz", "game_skilled"),
    ]

    reports_full: list[dict[str, Any]] = []
    for name, path, tm in candidates:
        if not path.exists():
            continue
        print(f"[DIAG] Analyzing {name} ({n_episodes} rollouts, task={tm}) on CPU...", flush=True)
        rep = analyze_policy(name, path, tm, n_episodes=n_episodes, workers=workers, latency_steps=latency_steps)
        reports_full.append(rep)

    if not reports_full:
        return {}

    p_fft = _plot_spectral(reports_full, plots_dir)
    p_eff = _plot_control_effort(reports_full, plots_dir)
    p_sk = _plot_state_and_skill_decomposition(reports_full, plots_dir)
    print(f"[DIAG] Plots saved: {p_fft.name}, {p_eff.name}, {p_sk.name}", flush=True)

    # Strip bulky raw sample arrays before writing clean JSON summary
    clean_reports = [
        {k: v for k, v in r.items() if k != "_raw_samples"}
        for r in reports_full
    ]
    payload = {
        "n_episodes_per_policy": max(100, int(n_episodes)),
        "control_hz": CTRL_HZ,
        "eval_latency_steps": latency_steps,
        "policies": clean_reports,
    }
    json_path = eval_dir / "hardware_and_skill_diagnostics.json"
    md_path = eval_dir / "hardware_and_skill_diagnostics.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        f"# Hardware Spectral, Duty-Cycle & Skill Decomposition Diagnostics (`{max(100, int(n_episodes))}` Rollouts/Policy)",
        "",
        "## 1. Action-Space Spectral Analysis (FFT PSD) & 99th-Percentile Hardware Safety",
        "",
        "| Policy | Raw / 2-Rod Slide >15 Hz | Raw / 2-Rod Spin >20 Hz | p99 RMS Slide (N / A) | p99 RMS Spin (N·m / A) | p99 Peak |ω| (rad/s) | p99 ||Δa||₂ / ||Δu||₂ | Mech / Thermal |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in clean_reports:
        sp = r["spectral"]
        hs = r["hardware_safety"]
        mech = "PASS" if (hs["p99_within_slide_mech_cap"] and hs["p99_within_spin_mech_cap"]) else "WARN"
        therm = "CONT" if (hs["p99_within_slide_thermal_cont"] and hs["p99_within_spin_odrive_thermal"]) else "BURST"
        md.append(
            f"| `{r['name']}` | `{sp['raw_slide_gt_15hz_frac']:.1%}` / `{sp['eff_slide_gt_15hz_frac']:.1%}` "
            f"| `{sp['raw_spin_gt_20hz_frac']:.1%}` / `{sp['eff_spin_gt_20hz_frac']:.1%}` "
            f"| `{hs['rms_slide_force_N']['p99']:.1f} N` (`{hs['rms_slide_current_A']['p99']:.2f} A`) "
            f"| `{hs['rms_spin_torque_Nm']['p99']:.2f} N·m` (`{hs['rms_spin_current_A']['p99']:.1f} A`) "
            f"| `{hs['peak_spin_vel_rads']['p99']:.1f}` "
            f"| `{hs['raw_action_delta_l2']['p99']:.2f}` / `{hs['eff_cmd_delta_l2']['p99']:.2f}` "
            f"| **{mech}** (`{therm}`) |"
        )

    md.extend([
        "",
        "## 2. State-Visitation, Tactical Rates & Bank vs. Straight Goal Decomposition",
        "",
        "| Policy | Goal % | Shot Spd (m/s) | Save % | 5→3 Pass / Catch % | Dribble Adj / Skip % | Bank Goals / Straight Goals (Bank Share) | Self-Goal % | Home OOB % (Top Zone) |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for r in clean_reports:
        sd = r["skill_decomposition"]
        zones = sd["oob_home_zones"]
        top_z = max(zones.items(), key=lambda kv: kv[1])
        top_z_str = f"{top_z[0]}={top_z[1]}" if top_z[1] > 0 else "none"
        md.append(
            f"| `{r['name']}` | `{sd['goal_rate']:.1%}` | `{sd['shot_speed_mps']['mean']:.2f}` (p95 `{sd['shot_speed_mps']['p95']:.2f}`) "
            f"| `{sd['defensive_save_rate_per_shot']:.1%}` | `{sd['pass_5_to_3_rate']:.1%}` / `{sd['pass_5_to_3_catch_rate']:.1%}` "
            f"| `{sd['dribble_adj_rate']:.1%}` / `{sd['dribble_skip_rate']:.1%}` "
            f"| `{sd['bank_goals_total']}` / `{sd['accidental_straight_goals']}` (`{sd['bank_share_of_goals']:.0%}` bank, `{sd['bank_conversion_per_attempt']:.1%}` conv) "
            f"| `{sd['own_goal_rate']:.1%}` | `{sd['oob_home_fault_rate']:.1%}` (`{top_z_str}`) |"
        )

    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[DIAG] Wrote {json_path} and {md_path}", flush=True)
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Run 100+ rollout FFT, control-effort, and skill/OOB-zone diagnostics on CPU")
    p.add_argument("--skills-dir", type=Path, default=SKILLS_DIR)
    p.add_argument("--episodes", type=int, default=120)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--latency-steps", type=int, default=2)
    args = p.parse_args()
    run_diagnostics_suite(
        args.skills_dir,
        n_episodes=args.episodes,
        workers=args.workers,
        latency_steps=args.latency_steps,
    )


if __name__ == "__main__":
    main()
