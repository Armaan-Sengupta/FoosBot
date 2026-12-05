#!/usr/bin/env bash
# Detached GPU 1 Pipeline: pi_bank (90M) -> pi_pass (80M) -> pi_game_baseline (200M)
set -euo pipefail

SIM_DIR="/home/sitansh/FoosBot-skills/software/sim"
PY="${SIM_DIR}/.venv/bin/python"
cd "${SIM_DIR}"

export CUDA_VISIBLE_DEVICES="1"
export XLA_PYTHON_CLIENT_MEM_FRACTION="0.85"

wait_for_gpu_free() {
    while true; do
        used_mb=$(nvidia-smi --id=1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
        if [ "${used_mb:-0}" -lt 1500 ]; then
            echo "[GPU1] GPU 1 is free (${used_mb} MiB used). Starting pipeline at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
            break
        fi
        echo "[GPU1] Waiting for GPU 1 to be free (${used_mb} MiB currently used)..."
        sleep 20
    done
}

run_stage() {
    local stage_name="$1"
    local cfg="$2"
    local out_dir="$3"
    local init_ckpt="$4"

    if [ -f "${out_dir}/DONE.json" ]; then
        echo "[GPU1] ${stage_name} already completed (${out_dir}/DONE.json). Skipping."
        return 0
    fi

    echo "[GPU1] === Launching ${stage_name} ($(date -u +%Y-%m-%dT%H:%M:%SZ)) ==="
    if [ -f "${out_dir}/latest_resume.pkl" ] && [ -f "${out_dir}/latest_policy.npz" ]; then
        "${PY}" -u scripts/train_mjx.py --config "${cfg}" --output "${out_dir}" --resume 2>&1 | tee -a "${out_dir}_train.log"
    else
        "${PY}" -u scripts/train_mjx.py --config "${cfg}" --output "${out_dir}" --init-from "${init_ckpt}" 2>&1 | tee -a "${out_dir}_train.log"
    fi
}

mkdir -p runs/skills
wait_for_gpu_free

# Stage 1: pi_bank (90M steps)
run_stage "pi_bank" \
    "configs/skills_gpu1_1_pi_bank.yaml" \
    "runs/skills/pi_bank" \
    "runs/seeds/r6_vel_optA_2rod_v2_calm_best.npz"

# Stage 2: pi_pass (80M steps)
run_stage "pi_pass" \
    "configs/skills_gpu1_2_pi_pass.yaml" \
    "runs/skills/pi_pass" \
    "runs/seeds/r6_vel_optA_2rod_v2_calm_best.npz"

# Stage 3: pi_game_baseline (200M steps, pure game rewards without skill bonuses — A/B control)
run_stage "pi_game_baseline" \
    "configs/skills_gpu1_3_game_baseline.yaml" \
    "runs/skills/pi_game_baseline" \
    "runs/seeds/r6_vel_optA_2rod_v2_calm_best.npz"

echo "[GPU1] ALL GPU 1 STAGES COMPLETE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
