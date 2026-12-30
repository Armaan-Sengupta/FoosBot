#!/usr/bin/env bash
set -euo pipefail

SIM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SIM_DIR"

export CUDA_VISIBLE_DEVICES=1
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
export PYTHONUNBUFFERED=1

PY="$SIM_DIR/.venv/bin/python"
OUT_ROOT="$SIM_DIR/runs/gpu1_suite"
mkdir -p "$OUT_ROOT"

run_stage() {
  local name="$1"
  local cfg="$2"
  local steps="$3"
  shift 3
  local stage_dir="$OUT_ROOT/$name"
  mkdir -p "$stage_dir"
  if [[ -f "$stage_dir/done.flag" ]]; then
    echo "[GPU1] SKIP $name (done.flag exists)"
    return 0
  fi
  local extra=("$@")
  if [[ -f "$stage_dir/latest_policy.npz" ]]; then
    extra+=("--resume")
  fi
  echo "[GPU1] START $name ($(date -Is))"
  "$PY" -u scripts/train_mjx.py \
    --config "$cfg" \
    --output "$stage_dir" \
    --timesteps "$steps" \
    "${extra[@]}" 2>&1 | tee -a "$stage_dir/train.log"
  touch "$stage_dir/done.flag"
  echo "[GPU1] DONE $name ($(date -Is))"
}

run_stage "mjx_01_full_hybrid_curriculum" "configs/mjx_full_table_hybrid.yaml" 60000000
run_stage "mjx_02_full_hybrid_selfplay" "configs/mjx_full_table_hybrid.yaml" 60000000 \
  --opponent self_play \
  --domain-rand \
  --init-from "$OUT_ROOT/mjx_01_full_hybrid_curriculum/best_policy.npz"
run_stage "mjx_03_full_vel_curriculum" "configs/mjx_full_table_vel.yaml" 60000000
run_stage "mjx_04_full_vel_selfplay" "configs/mjx_full_table_vel.yaml" 60000000 \
  --opponent self_play \
  --domain-rand \
  --init-from "$OUT_ROOT/mjx_03_full_vel_curriculum/best_policy.npz"

echo "[GPU1] ALL STAGES COMPLETE ($(date -Is))"
