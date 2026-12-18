# Sim

MuJoCo foosball simulation for RL training (Gymnasium + Stable-Baselines3), classical baseline control, and sim-to-real research.

## Quick start

```bash
cd software/sim
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Sanity check (env, spawn modes, action wrappers, real_interface)
python scripts/smoke_test.py

# Interactive MuJoCo table viewer & classical AI demo
python scripts/view_table.py --model v2
python scripts/demo_classical.py --home classical_hard --away classical_medium --episodes 3

# Train a single-rod forward striker or full-table RL policy
python scripts/train.py --config configs/cpu/single_rod_fwd.yaml --output runs/fwd --timesteps 100000
python scripts/overnight_train.py --output runs/overnight --n-envs 6

# Watch, diagnose, plot, and benchmark trained policies
python scripts/play_policy.py --model runs/fwd/best_model.zip --config configs/cpu/single_rod_fwd.yaml
python scripts/diagnose_policy.py --model runs/fwd/best_model.zip --config configs/cpu/single_rod_fwd.yaml
python scripts/plot_training.py --run runs/fwd
python scripts/evaluate.py --mode baseline --output runs/baseline_report.json
python scripts/evaluate.py --mode constraints --model runs/fwd/best_model.zip --config configs/cpu/single_rod_fwd.yaml --output runs/constraint_report.json
```

## Layout

- `configs/cpu/` — ready-to-run CPU PPO training configs (`single_rod_gk.yaml`, `single_rod_fwd.yaml`, `full_table_vel.yaml`, `full_table_pos.yaml`, `full_table_macro.yaml`)
- `scripts/` — CLI entrypoints (`train.py`, `overnight_train.py`, `play_policy.py`, `diagnose_policy.py`, `plot_training.py`, `evaluate.py`, `demo_classical.py`, `view_table.py`, `smoke_test.py`, `collect_sim_data.py`)
- `sim/physics/` — `TableSpec`, `PhysicsConfig`, procedural `xml_builder.py`
- `sim/mujoco_models/` — generated MJCF models (`table_v2.xml`, `table_single_rod.xml`)
- `sim/envs/` — `FoosballEnv`, `spawn.py`, `scripted.py`, `debug.py`
- `sim/events.py` — `SimEvents` & `EventDetector` (kept separate from policy observations)
- `sim/rewards/` — `AnnealedRewardEngine` (`engine.py`) & rule-layer `constraints.py`
- `sim/actions.py` — swappable action wrappers (`vel`, `pos_pd`, `hybrid`, `macro`)
- `sim/classical/` — trajectory predictor, skill primitives, `ClassicalFoosballPolicy`
- `sim/training/` — SB3 PPO trainer (`trainer.py`) with `SubprocVecEnv`, pause/resume, TensorBoard
- `sim/eval/` — `PolicyAdapter`, `evaluate_matchup`, constraint benchmarks, curve plotting
- `sim/real_interface.py` — actuator/sensor contracts, domain randomization, latency budget

## Docs

- [Developer Walkthrough](docs/walkthrough.md) — setup, architecture tour, training/resume, playback, and MJX scaling notes
- [Environment Spec](docs/env_spec.md) — `FoosballEnv` v2 observation/action/reward/event contracts
- [Calibration Checklist](docs/calibration_checklist.md) — physical table measurements mapped to MuJoCo fields
- [Hardware & HIL Plan](docs/hardware_hil.md) — sensing, actuation, compute, and HIL stages
- [Design Notes](docs/design_notes.md) — sim architecture rationale
