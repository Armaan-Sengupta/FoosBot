#!/usr/bin/env bash
set -euo pipefail

SIM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SIM_DIR"

export PYTHONUNBUFFERED=1
PY="$SIM_DIR/.venv/bin/python"
OUT_ROOT="$SIM_DIR/runs/round4_cpu_macro"
mkdir -p "$OUT_ROOT"

run_stage() {
  local name="$1"
  local cfg="$2"
  local steps="$3"
  shift 3
  local stage_dir="$OUT_ROOT/$name"
  mkdir -p "$stage_dir"
  if [[ -f "$stage_dir/done.flag" ]]; then
    echo "[R4-CPU] SKIP $name (done.flag exists)"
    return 0
  fi
  local extra=("$@")
  if [[ -f "$stage_dir/latest_model.zip" ]]; then
    extra+=("--resume")
  fi
  echo "[R4-CPU] START $name ($(date -Is))"
  "$PY" -u scripts/train_v2.py \
    --config "$cfg" \
    --output "$stage_dir" \
    --timesteps "$steps" \
    "${extra[@]}" 2>&1 | tee -a "$stage_dir/train.log"
  touch "$stage_dir/done.flag"
  echo "[R4-CPU] DONE $name ($(date -Is))"
}

run_stage "r4_macro_20hz_mixed" "configs/cpu_r4_macro_20hz.yaml" 3000000

run_stage "r4_macro_20hz_mixed_dr" "configs/cpu_r4_macro_20hz.yaml" 2500000 \
  --domain-rand \
  --init-from "$OUT_ROOT/r4_macro_20hz_mixed/best_model.zip"

echo "[R4-CPU] ALL STAGES COMPLETE ($(date -Is))"
