#!/usr/bin/env bash
set -euo pipefail

SIM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SIM_DIR"

export PYTHONUNBUFFERED=1
PY="$SIM_DIR/.venv/bin/python"

"$PY" -u scripts/overnight_train_v2.py \
  --output runs/cpu_v2_suite \
  --n-envs 10 \
  --stages "01_single_rod_gk,02_single_rod_fwd,05_full_table_macro"
