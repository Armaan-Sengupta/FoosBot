#!/usr/bin/env bash
set -euo pipefail

SIM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SIM_DIR"

export CUDA_VISIBLE_DEVICES=1
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
export PYTHONUNBUFFERED=1

PY="$SIM_DIR/.venv/bin/python"
OUT_ROOT="$SIM_DIR/runs/round3_gpu1"
BC_CKPT="$SIM_DIR/runs/round3_bc/bc_classical_hard_v21.npz"
mkdir -p "$OUT_ROOT"

run_stage() {
  local name="$1"
  local cfg="$2"
  local steps="$3"
  shift 3
  local stage_dir="$OUT_ROOT/$name"
  mkdir -p "$stage_dir"
  if [[ -f "$stage_dir/done.flag" ]]; then
    echo "[R3-GPU1] SKIP $name (done.flag exists)"
    return 0
  fi
  local extra=("$@")
  if [[ -f "$stage_dir/latest_policy.npz" ]]; then
    extra+=("--resume")
  fi
  echo "[R3-GPU1] START $name ($(date -Is))"
  "$PY" -u scripts/train_mjx.py \
    --config "$cfg" \
    --output "$stage_dir" \
    --timesteps "$steps" \
    "${extra[@]}" 2>&1 | tee -a "$stage_dir/train.log"
  touch "$stage_dir/done.flag"
  echo "[R3-GPU1] DONE $name ($(date -Is))"
}

run_stage "r3_vel_bc_selfplay_direct" "configs/mjx_r3_vel_bc_ppo.yaml" 60000000 \
  --seed 42 \
  --init-from "$BC_CKPT" \
  --opponent self_play \
  --self-play-classical-prob 0.40 \
  --log-std-init -1.6

run_stage "r3_vel_bc_selfplay_dr2" "configs/mjx_r3_vel_bc_ppo.yaml" 60000000 \
  --seed 43 \
  --init-from "$OUT_ROOT/r3_vel_bc_selfplay_direct/best_policy.npz" \
  --opponent self_play \
  --domain-rand \
  --self-play-classical-prob 0.35 \
  --critic-warmup-updates 20 \
  --anneal-start 0.90

echo "[R3-GPU1] ALL STAGES COMPLETE ($(date -Is))"
