#!/usr/bin/env bash
set -euo pipefail

SIM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SIM_DIR"

export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
export PYTHONUNBUFFERED=1

PY="$SIM_DIR/.venv/bin/python"
OUT_ROOT="$SIM_DIR/runs/round5_gpu0"
INIT_CKPT="$SIM_DIR/runs/round4_gpu0/r4_vel_sp_peak/best_policy.npz"
mkdir -p "$OUT_ROOT"

stage_dir="$OUT_ROOT/r5_vel_polish_low_oob"
mkdir -p "$stage_dir"
if [[ -f "$stage_dir/done.flag" ]]; then
  echo "[R5-GPU0] SKIP r5_vel_polish_low_oob (done.flag exists)"
else
  extra=()
  if [[ -f "$stage_dir/latest_policy.npz" ]]; then
    extra+=("--resume")
  else
    extra+=("--init-from" "$INIT_CKPT")
  fi

  echo "[R5-GPU0] START r5_vel_polish_low_oob ($(date -Is))"
  "$PY" -u scripts/train_mjx.py \
    --config "configs/mjx_r5_vel_polish_low_oob.yaml" \
    --output "$stage_dir" \
    --timesteps 180000000 \
    "${extra[@]}" 2>&1 | tee -a "$stage_dir/train.log"
  touch "$stage_dir/done.flag"
  echo "[R5-GPU0] DONE r5_vel_polish_low_oob ($(date -Is))"
fi

if [[ -f "$stage_dir/best_policy.npz" && ! -f "$stage_dir/eval_final.json" ]]; then
  echo "[R5-GPU0] EVAL_FINAL start ($(date -Is))"
  CUDA_VISIBLE_DEVICES="" "$PY" - "$stage_dir" <<'PY'
import json
import sys
from pathlib import Path
from scripts.eval_tournament import (
    ClassicalFoosballPolicy,
    FoosballEnv,
    NumpyMLPPolicyAdapter,
    ScriptedAwayPolicy,
    evaluate_matchup,
)

stage_dir = Path(sys.argv[1])
home = NumpyMLPPolicyAdapter(stage_dir / "best_policy.npz")
def make_env():
    return FoosballEnv(
        task="B", obs_mode="full", reset_mode="random",
        away_policy="scripted", max_episode_steps=4000, oob_fault_loss=True,
    )

opps = {
    "scripted": ScriptedAwayPolicy(),
    "classical_easy": ClassicalFoosballPolicy(team="away", difficulty="easy"),
    "classical_medium": ClassicalFoosballPolicy(team="away", difficulty="medium"),
    "classical_hard": ClassicalFoosballPolicy(team="away", difficulty="hard"),
}
res = {}
for oname, away in opps.items():
    r = evaluate_matchup(home, away, make_env, n_episodes=20, base_seed=1000)
    res[oname] = r
    print(
        f"[R5-GPU0 EVAL_FINAL] vs {oname:16s} | W-L-D={r['home_wins']:2d}-{r['away_wins']:2d}-{r['draws']:2d} "
        f"| goals={r['home_goals']:2d}-{r['away_goals']:2d} | oobH={r['oob_home_faults']:2d} oobA={r['oob_away_faults']:2d}",
        flush=True,
    )
(stage_dir / "eval_final.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
PY
fi
