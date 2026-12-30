#!/usr/bin/env bash
set -euo pipefail

SIM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SIM_DIR"

export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
export PYTHONUNBUFFERED=1

PY="$SIM_DIR/.venv/bin/python"
OUT_ROOT="$SIM_DIR/runs/round2_gpu0"
BC_CKPT="$SIM_DIR/runs/round2_bc/bc_classical_hard_vel.npz"
mkdir -p "$OUT_ROOT"

run_stage() {
  local name="$1"
  local cfg="$2"
  local steps="$3"
  shift 3
  local stage_dir="$OUT_ROOT/$name"
  mkdir -p "$stage_dir"
  if [[ -f "$stage_dir/done.flag" ]]; then
    echo "[R2-GPU0] SKIP $name (done.flag exists)"
    return 0
  fi
  local extra=("$@")
  if [[ -f "$stage_dir/latest_policy.npz" ]]; then
    extra+=("--resume")
  fi
  echo "[R2-GPU0] START $name ($(date -Is))"
  "$PY" -u scripts/train_mjx.py \
    --config "$cfg" \
    --output "$stage_dir" \
    --timesteps "$steps" \
    "${extra[@]}" 2>&1 | tee -a "$stage_dir/train.log"
  touch "$stage_dir/done.flag"
  echo "[R2-GPU0] DONE $name ($(date -Is))"
}

run_stage "r2_vel_bc_ppo_vs_hard" "configs/mjx_r2_vel_bc_ppo.yaml" 60000000 \
  --init-from "$BC_CKPT" \
  --opponent classical_hard

run_stage "r2_vel_bc_ppo_selfplay_dr" "configs/mjx_r2_vel_bc_ppo.yaml" 60000000 \
  --init-from "$OUT_ROOT/r2_vel_bc_ppo_vs_hard/best_policy.npz" \
  --opponent self_play \
  --domain-rand \
  --critic-warmup-updates 20 \
  --anneal-start 0.90

echo "[R2-GPU0] ALL STAGES COMPLETE ($(date -Is))"
