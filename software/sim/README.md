# Sim

MuJoCo foosball simulation for RL training (Gymnasium + Stable-Baselines3), with a path toward sim-to-real and creativity-under-constraints experiments.

## Quick start

```bash
cd software/sim
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python scripts/smoke_test.py
python scripts/train.py ppo_config -t 20k -o ppo
# One-rod curriculum (forward only + track/touch shaping):
python scripts/train.py one_rod -t 100k
# Logs land in runs/<name>/train.log automatically (no tee needed).
python scripts/evaluate.py --mode baseline --output runs/baseline_report.json
python scripts/evaluate.py --mode constraints --output runs/constraint_report.json

# Training curves (from train.log + evaluations.npz) and policy diagnose plots:
python scripts/plot_training.py --run runs/one_rod
python scripts/diagnose_policy.py --model runs/one_rod/model.zip --config configs/ppo_one_rod.yaml
```

## Package layout

- `sim/mujoco_models/` — MuJoCo XML (`table_v1.xml`)
- `sim/envs/` — Gymnasium env, scripted policies, debug replay
- `sim/rewards/` — reward + rule-layer constraints
- `sim/training/` — SB3 PPO/SAC harness
- `sim/eval/` — benchmarks and creativity metrics
- `sim/real_interface/` — actuator/sensor APIs, domain rand, latency contracts
- `sim/docs/` — v1 spec, calibration checklist, HIL plan

## Spec

See [sim/docs/v1_env_spec.md](sim/docs/v1_env_spec.md).
