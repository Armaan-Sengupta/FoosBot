#!/usr/bin/env bash
# Detached GPU 0 Pipeline: pi_dribble (90M) -> pi_game_skilled Phase 4A PFSP (120M) -> Phase 4B KotH (80M)
set -euo pipefail

SIM_DIR="/home/sitansh/FoosBot-skills/software/sim"
PY="${SIM_DIR}/.venv/bin/python"
cd "${SIM_DIR}"

export CUDA_VISIBLE_DEVICES="0"
export XLA_PYTHON_CLIENT_MEM_FRACTION="0.85"

wait_for_gpu_free() {
    while true; do
        used_mb=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
        if [ "${used_mb:-0}" -lt 1500 ]; then
            echo "[GPU0] GPU 0 is free (${used_mb} MiB used). Starting pipeline at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
            break
        fi
        echo "[GPU0] Waiting for GPU 0 to be free (${used_mb} MiB currently used)..."
        sleep 20
    done
}

run_stage() {
    local stage_name="$1"
    local cfg="$2"
    local out_dir="$3"
    local init_ckpt="$4"

    if [ -f "${out_dir}/DONE.json" ]; then
        echo "[GPU0] ${stage_name} already completed (${out_dir}/DONE.json). Skipping."
        return 0
    fi

    echo "[GPU0] === Launching ${stage_name} ($(date -u +%Y-%m-%dT%H:%M:%SZ)) ==="
    if [ -f "${out_dir}/latest_resume.pkl" ] && [ -f "${out_dir}/latest_policy.npz" ]; then
        "${PY}" -u scripts/train_mjx.py --config "${cfg}" --output "${out_dir}" --resume 2>&1 | tee -a "${out_dir}_train.log"
    else
        "${PY}" -u scripts/train_mjx.py --config "${cfg}" --output "${out_dir}" --init-from "${init_ckpt}" 2>&1 | tee -a "${out_dir}_train.log"
    fi
}

mkdir -p runs/skills
wait_for_gpu_free

# Stage 1: pi_dribble (90M steps)
run_stage "pi_dribble" \
    "configs/skills_gpu0_1_pi_dribble.yaml" \
    "runs/skills/pi_dribble" \
    "runs/seeds/r6_vel_optA_2rod_v2_calm_best.npz"

# Stage 2: pi_game_skilled Phase 4A PFSP Foundation (120M steps, warm-start from pi_dribble)
run_stage "pi_game_skilled_phase4a" \
    "configs/skills_gpu0_2_game_skilled_phase4a.yaml" \
    "runs/skills/pi_game_skilled_phase4a" \
    "runs/skills/pi_dribble/best_policy.npz"

# Stage 3: pi_game_skilled Phase 4B Anchored KotH (80M steps, warm-start & freeze Champion A from Phase 4A)
run_stage "pi_game_skilled_phase4b_koth" \
    "configs/skills_gpu0_3_game_skilled_phase4b_koth.yaml" \
    "runs/skills/pi_game_skilled_phase4b_koth" \
    "runs/skills/pi_game_skilled_phase4a/best_policy.npz"

echo "[GPU0] ALL GPU 0 STAGES COMPLETE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
