#!/usr/bin/env bash
# Overnight PPO: seed0 40M, then seed1 30M, then no_direct 20M.
# A new launch replaces runs/overnight/. Each job writes:
#   model.zip, evaluations.npz, train.log, eval_report.json
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source .venv/bin/activate

LOG_DIR="$ROOT/runs/overnight"
mkdir -p "$LOG_DIR"
echo "Overnight dir: $LOG_DIR"
echo "Started: $(date)" | tee "$LOG_DIR/schedule.log"

run_one() {
  local name="$1"
  local seed="$2"
  local steps="$3"
  local config="$4"
  local out="$LOG_DIR/$name"
  rm -rf "$out"
  mkdir -p "$out"
  echo "[$(date)] START $name seed=$seed steps=$steps config=$config -> $out" | tee -a "$LOG_DIR/schedule.log"
  python scripts/train.py \
    --config "$config" \
    --output "$out" \
    --seed "$seed" \
    --timesteps "$steps" \
    2>&1 | tee "$out/train.log"
  echo "[$(date)] DONE $name" | tee -a "$LOG_DIR/schedule.log"

  python scripts/evaluate.py --mode policy \
    --model "$out/model.zip" \
    --output "$out/eval_report.json" \
    2>&1 | tee -a "$out/train.log"
  echo "[$(date)] EVAL $name model=$out/model.zip" | tee -a "$LOG_DIR/schedule.log"
}

# ~40M / 6k fps ≈ 1.9h; 30M ≈ 1.4h; 20M ≈ 0.9h  → ~4+ hours if FPS holds
# If thermal throttle drops to ~2k fps, this stretches toward overnight.
run_one seed0 0 40000000 configs/ppo_config.yaml
run_one seed1 1 30000000 configs/ppo_config.yaml

# Same hyperparams, but a goal only counts if the first touch did not score it.
python - <<PY
from pathlib import Path
import yaml
src = Path("configs/ppo_config.yaml")
dst = Path("$LOG_DIR/no_direct.yaml")
cfg = yaml.safe_load(src.read_text())
cfg["constraint"] = "no_direct"
cfg["seed"] = 2
dst.write_text(yaml.safe_dump(cfg, sort_keys=False))
print(f"wrote {dst}")
PY
run_one no_direct 2 20000000 "$LOG_DIR/no_direct.yaml"

echo "Finished: $(date)" | tee -a "$LOG_DIR/schedule.log"
echo "Results under $LOG_DIR"
