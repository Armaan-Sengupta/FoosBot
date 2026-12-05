#!/usr/bin/env bash
# Launch CPU Watcher + GPU 0 + GPU 1 pipelines inside detached tmux session `foosbot_skills`
set -euo pipefail

SIM_DIR="/home/sitansh/FoosBot-skills/software/sim"
PY="${SIM_DIR}/.venv/bin/python"
cd "${SIM_DIR}"
mkdir -p runs/skills

chmod +x scripts/run_skills_gpu0.sh scripts/run_skills_gpu1.sh

SESSION="foosbot_skills"
if tmux has-session -t "${SESSION}" 2>/dev/null; then
    echo "tmux session ${SESSION} already exists. Use: tmux attach -t ${SESSION}"
    exit 0
fi

# Window 0: Non-blocking CPU watcher (strictly CPU + EGL)
tmux new-session -d -s "${SESSION}" -n "cpu_watcher" \
    "cd ${SIM_DIR} && CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu MUJOCO_GL=egl ${PY} -u scripts/cpu_watcher.py --poll-seconds 30 2>&1 | tee -a runs/skills/cpu_watcher.log"

# Window 1: GPU 0 pipeline
tmux new-window -t "${SESSION}" -n "gpu0_skilled" \
    "cd ${SIM_DIR} && bash scripts/run_skills_gpu0.sh 2>&1 | tee -a runs/skills/gpu0_master.log"

# Window 2: GPU 1 pipeline
tmux new-window -t "${SESSION}" -n "gpu1_baseline" \
    "cd ${SIM_DIR} && bash scripts/run_skills_gpu1.sh 2>&1 | tee -a runs/skills/gpu1_master.log"

echo "Launched detached tmux session '${SESSION}' with windows: cpu_watcher, gpu0_skilled, gpu1_baseline"
tmux list-windows -t "${SESSION}"
