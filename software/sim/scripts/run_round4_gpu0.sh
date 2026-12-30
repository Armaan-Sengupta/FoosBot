#!/usr/bin/env bash
set -euo pipefail

SIM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SIM_DIR"

export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
export PYTHONUNBUFFERED=1

PY="$SIM_DIR/.venv/bin/python"
OUT_ROOT="$SIM_DIR/runs/round4_gpu0"
INIT_CKPT="$SIM_DIR/runs/round3_gpu1/r3_vel_bc_selfplay_direct/best_policy.npz"
mkdir -p "$OUT_ROOT"

stage_dir="$OUT_ROOT/r4_vel_sp_peak"
mkdir -p "$stage_dir"
if [[ -f "$stage_dir/done.flag" ]]; then
  echo "[R4-GPU0] SKIP r4_vel_sp_peak (done.flag exists)"
  exit 0
fi
extra=()
if [[ -f "$stage_dir/latest_policy.npz" ]]; then
  extra+=("--resume")
else
  extra+=("--init-from" "$INIT_CKPT")
fi

echo "[R4-GPU0] START r4_vel_sp_peak ($(date -Is))"
"$PY" -u scripts/train_mjx.py \
  --config "configs/mjx_r4_vel_sp_peak.yaml" \
  --output "$stage_dir" \
  --timesteps 180000000 \
  "${extra[@]}" 2>&1 | tee -a "$stage_dir/train.log"
touch "$stage_dir/done.flag"
echo "[R4-GPU0] DONE r4_vel_sp_peak ($(date -Is))"
