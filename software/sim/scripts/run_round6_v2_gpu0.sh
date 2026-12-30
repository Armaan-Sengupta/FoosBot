#!/usr/bin/env bash
set -euo pipefail

SIM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SIM_DIR"

export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
export PYTHONUNBUFFERED=1

PY="$SIM_DIR/.venv/bin/python"
OUT_ROOT="$SIM_DIR/runs/round6_v2_gpu0"
INIT_CKPT="$SIM_DIR/runs/round5_gpu1/r5_vel_dr_robust/best_policy.npz"
mkdir -p "$OUT_ROOT"

stage_dir="$OUT_ROOT/r6_vel_optA_2rod_v2_calm"
mkdir -p "$stage_dir"
if [[ -f "$stage_dir/done.flag" ]]; then
  echo "[R6V2-GPU0] SKIP r6_vel_optA_2rod_v2_calm (done.flag exists)"
else
  extra=()
  if [[ -f "$stage_dir/latest_policy.npz" ]]; then
    extra+=("--resume")
  else
    extra+=("--init-from" "$INIT_CKPT")
  fi

  echo "[R6V2-GPU0] START r6_vel_optA_2rod_v2_calm ($(date -Is))"
  "$PY" -u scripts/train_mjx.py \
    --config "configs/mjx_r6_vel_optA_2rod_v2_calm.yaml" \
    --output "$stage_dir" \
    --timesteps 180000000 \
    "${extra[@]}" 2>&1 | tee -a "$stage_dir/train.log"
  touch "$stage_dir/done.flag"
  echo "[R6V2-GPU0] DONE r6_vel_optA_2rod_v2_calm ($(date -Is))"
fi

if [[ -f "$stage_dir/best_policy.npz" && ! -f "$stage_dir/eval_final.json" ]]; then
  echo "[R6V2-GPU0] EVAL_FINAL start ($(date -Is))"
  CUDA_VISIBLE_DEVICES="" "$PY" - "$stage_dir" <<'PY'
import json
import sys
from pathlib import Path
import numpy as np
from sim.classical.controller import ClassicalFoosballPolicy
from sim.envs.env import FoosballEnv
from sim.envs.scripted import ScriptedAwayPolicy
from sim.eval.adapter import CallablePolicyAdapter, NumpyMLPPolicyAdapter, _attach_away_adapter

stage_dir = Path(sys.argv[1])
home = NumpyMLPPolicyAdapter(stage_dir / "best_policy.npz")

def eval_with_motion(away_pol):
    env = FoosballEnv(
        task="B", obs_mode="full", reset_mode="random",
        away_policy="scripted", max_episode_steps=4000,
        dead_ball_reserve_steps=150, oob_fault_loss=True, max_active_rods=2,
    )
    away = CallablePolicyAdapter(away_pol)
    _attach_away_adapter(env, away)
    h_goals = a_goals = oob_h = oob_a = 0
    steps_l, slides_l, spins_l, rews_l = [], [], [], []
    try:
        for i in range(20):
            ep_seed = 1000 + i
            home.reset(ep_seed); away.reset(ep_seed)
            obs, info = env.reset(seed=ep_seed)
            steps = 0; ep_rew = 0.0
            while True:
                obs, rew, term, trunc, info = env.step(home.act(obs))
                ep_rew += float(rew); steps += 1
                if term or trunc:
                    break
            h_goals += int(bool(info.get("home_goal", False)))
            a_goals += int(bool(info.get("away_goal", False)))
            oob_h += int(bool(info.get("oob_home_fault", False)))
            oob_a += int(bool(info.get("oob_away_fault", False)))
            steps_l.append(steps); rews_l.append(ep_rew)
            slides_l.append(float(info.get("ep_slide_m", 0.0)))
            spins_l.append(float(info.get("ep_spin_rad", 0.0)))
    finally:
        env.close()
    h_wins = h_goals + oob_a
    a_wins = a_goals + oob_h
    return {
        "n_episodes": 20, "home_goals": h_goals, "away_goals": a_goals,
        "home_wins": h_wins, "away_wins": a_wins, "draws": 20 - h_wins - a_wins,
        "oob_home_faults": oob_h, "oob_away_faults": oob_a,
        "mean_steps": float(np.mean(steps_l)), "mean_reward": float(np.mean(rews_l)),
        "mean_slide_m": float(np.mean(slides_l)), "mean_spin_rad": float(np.mean(spins_l)),
        "home_win_rate": float(h_wins / 20.0),
    }

probe = FoosballEnv(away_policy="zero")
opps = {"scripted": ScriptedAwayPolicy(seed=0)}
for d in ("easy", "medium", "hard"):
    c = ClassicalFoosballPolicy(team="away", difficulty=d, obs_spin_encoding="sincos")
    c.configure_from_model(probe.model)
    opps[f"classical_{d}"] = c
probe.close()

res = {}
for oname, away in opps.items():
    r = eval_with_motion(away)
    res[oname] = r
    print(
        f"[R6V2-GPU0 EVAL_FINAL] vs {oname:16s} | W-L-D={r['home_wins']:2d}-{r['away_wins']:2d}-{r['draws']:2d} "
        f"| goals={r['home_goals']:2d}-{r['away_goals']:2d} | oobH={r['oob_home_faults']:2d} oobA={r['oob_away_faults']:2d} "
        f"| slide={r['mean_slide_m']:.2f}m spin={r['mean_spin_rad']:.1f}rad",
        flush=True,
    )
(stage_dir / "eval_final.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
PY
fi
