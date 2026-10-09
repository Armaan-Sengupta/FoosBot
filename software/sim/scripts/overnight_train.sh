#!/usr/bin/env bash
# Overnight PPO training (~6–10h at ~5–7k FPS on this machine).
# seed0 40M -> seed1 30M -> no_direct 20M, with eval after each.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source .venv/bin/activate

LOG_DIR="$ROOT/runs/overnight_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
echo "Overnight log dir: $LOG_DIR"
echo "Started: $(date)" | tee "$LOG_DIR/schedule.log"

run_one() {
  local name="$1"
  local seed="$2"
  local steps="$3"
  local config="$4"
  local out="$LOG_DIR/$name"
  echo "[$(date)] START $name seed=$seed steps=$steps config=$config -> $out" | tee -a "$LOG_DIR/schedule.log"
  python scripts/train.py \
    --config "$config" \
    --output "$out" \
    --seed "$seed" \
    --timesteps "$steps" \
    2>&1 | tee "$LOG_DIR/${name}_train.log"
  echo "[$(date)] DONE $name" | tee -a "$LOG_DIR/schedule.log"

  local model="$out/best/best_model.zip"
  if [[ ! -f "$model" ]]; then
    model="$out/ppo_foosball_final.zip"
  fi
  python scripts/evaluate.py --mode policy \
    --model "$model" \
    --output "$out/eval_report.json" \
    2>&1 | tee "$LOG_DIR/${name}_eval.log"
  echo "[$(date)] EVAL $name model=$model" | tee -a "$LOG_DIR/schedule.log"
}

# ~40M / 6k fps ≈ 1.9h; 30M ≈ 1.4h; 20M ≈ 0.9h  → ~4+ hours if FPS holds
# If thermal throttle drops to ~2k fps, this stretches toward overnight.
run_one overnight_seed0 0 40000000 configs/ppo_overnight.yaml
run_one overnight_seed1 1 30000000 configs/ppo_overnight.yaml

# Constraint variant (same overnight hyperparams, different constraint)
python - <<'PY'
from pathlib import Path
import yaml
src = Path("configs/ppo_overnight.yaml")
dst = Path("configs/ppo_overnight_no_direct.yaml")
cfg = yaml.safe_load(src.read_text())
cfg["constraint"] = "no_direct"
cfg["seed"] = 2
dst.write_text(yaml.safe_dump(cfg, sort_keys=False))
print(f"wrote {dst}")
PY
run_one overnight_no_direct 2 20000000 configs/ppo_overnight_no_direct.yaml

echo "Finished: $(date)" | tee -a "$LOG_DIR/schedule.log"
echo "Results under $LOG_DIR"
