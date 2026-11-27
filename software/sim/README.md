# FoosBot MuJoCo Simulation & RL Stack

MuJoCo (`table_v2`) + MJX GPU simulation, classical baselines, continuous & macro RL training, tournament evaluation, and video playout tools for the Autonomous Foosball Table (`rl/mjx-gpu-training`).

For the full multi-round experimental history, physics calibration forensics, and ablation tables, see **[`RL_REPORT.md`](RL_REPORT.md)**.

---

## Current Physics & Match Rules (`table_v2`, `458341d`)

- **Table & Ball (`sim/physics/table_spec.py`, `table_v2.xml`):** `1.20 m × 0.68 m` ITSF surface, `0.20 m` goal mouth, `0.16 m` walls (**no ceiling**), `36 mm` / `25 g` urethane ball, `direct_solref` contact stiffness `k = 1.0e5`, `e_floor = 0.339`, `e_wall = 0.655`, `condim = 6`, `viscosity = 0.0`, `dt = 0.0005 s` (`100 Hz` control = `20` substeps).
- **Match Termination (`oob_fault_loss=True`):** Out-of-bounds (`ball_z` exiting walls) awards a full loss (`-1.0` / `+1.0`) to the last-player-touch team; dead balls between rods auto-reserve after `150` stuck steps (`1.5 s`). Training horizon `30 s` (`3000` steps), official tournament horizon `40 s` (`4000` steps).
- **Zero-OOB `Classical Hard` Benchmark (`458341d`):** Tuned classical multi-rod controller across both CPU (`sim/classical/`) and MJX (`sim/mjx/opponents.py`) with airborne ball guards and smooth follow-through (`0` self-OOBs across 30 `Hard vs Hard` and 20 `Hard vs Medium` self-checks).

---

## Headline Leaderboard (40s Official Tournament, Zero-OOB `Classical Hard`, `seeds 1000..1019`)

| Policy | Track | vs Scripted | vs Classical Easy | vs Classical Med | vs Classical Hard | 80-Game Total |
| --- | --- | --- | --- | --- | --- | --- |
| **`R5_GPU1_vel_dr_robust`** (`best_policy.npz`) | **MJX `vel` (100 Hz)** | `18–2–0` (`90%`) | `17–3–0` (`85%`) | **`17–3–0` (`85%`)** | **`19–1–0` (`95%`, `16–1` G, `oobH=0`)** | **`71–9–0` (`88.8%`, `0` draws)** |
| **`R4_GPU0_vel_peak`** (`best_policy.npz`) | MJX `vel` (100 Hz) | `20–0–0` (`100%`) | `17–2–1` (`85%`) | `14–5–1` (`70%`) | `16–4–0` (`80%`, `16–1` G) | `67–11–2` (`83.8%`) |
| **`R5_GPU0_vel_low_oob`** (`best_policy.npz`) | MJX `vel` (100 Hz) | `20–0–0` (`100%`) | `19–1–0` (`95%`) | `13–4–3` (`65%`) | `13–7–0` (`65%`, `13–1` G) | `65–12–3` (`81.3%`) |
| **`R4_GPU1_vel_gdr`** (`best_policy.npz`) | MJX `vel` (100 Hz) | `18–2–0` (`90%`) | `16–1–3` (`80%`) | `13–6–1` (`65%`) | `14–6–0` (`70%`, `12–2` G) | `61–15–4` (`76.3%`) |
| **`R3_GPU1_sp_direct`** *(R3 baseline)* | MJX `vel` (100 Hz) | `18–0–2` (`90%`) | `17–2–1` (`85%`) | `16–3–1` (`80%`) | `9–6–5` (`45%`, `9–3` G) | `60–11–9` (`75.0%`) |
| **`R5_Macro20_dr_best`** | SB3 `macro` (20 Hz) | `20–0–0` (`100%`) | `12–3–5` (`60%`) | `13–3–4` (`65%`) | **`10–8–2` (`50%`, `10–6` G)** | `55–14–11` (`68.8%`) |
| **`R6_Macro20_s1_last`** *(0 self-OOBs)* | SB3 `macro` (20 Hz) | `19–1–0` (`95%`) | `11–0–9` (`55%`) | `9–4–7` (`45%`) | `8–8–4` (`40%`, `8–8` G, `oobH=0`) | `47–13–20` (`58.8%`) |

*(Note: `W–L–D` counts wins + opponent OOB fault losses; `G` = goals scored/conceded.)*

---

## Quick Start & Verification

```bash
cd software/sim
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# CPU env + wrapper sanity test
python scripts/smoke_test.py

# CPU vs. GPU MJX physics & throughput parity check
python scripts/test_mjx_parity.py

# Interactive 3D viewer of table_v2 (requires display)
python scripts/view_table.py --model v2 --camera top_angled
```

---

## Training Workflows

### 1. GPU MJX Continuous Velocity Control (`vel`, `100 Hz`)

Pure-JAX vectorization (`1,024` parallel envs @ `~7,100 sps` on RTX A4500) using BC+DAgger warm-start followed by PFSP self-play + `35–40%` Classical Hard mix:

```bash
# Optional: train BC+DAgger warm-start from Classical Hard
python scripts/bc_warmstart_mjx.py

# Launch Round 5 champion training + automatic 20-ep eval_final.json
bash scripts/run_round5_gpu1.sh

# Or run single-stage MJX PPO directly
CUDA_VISIBLE_DEVICES=1 python scripts/train_mjx.py \
  --config configs/mjx_r5_vel_dr_robust.yaml \
  --output runs/custom_mjx_vel \
  --init-from runs/round4_gpu0/r4_vel_sp_peak/best_policy.npz
```

### 2. CPU SB3 Hierarchical Macro Control (`macro`, `20 Hz`)

16-worker `SubprocVecEnv` PPO selecting discrete per-rod skills over classical primitives (`decision_skip=5`):

```bash
# Round 5 20 Hz 9-skill curriculum (4M Stage-1 + 3M DR Stage-2)
bash scripts/run_round5_cpu_macro.sh

# Round 6 20 Hz 6-skill low-OOB curriculum ([256, 256] net)
bash scripts/run_round6_cpu_macro.sh
```

---

## Evaluation & Video Rendering

```bash
# Unified 20-episode tournament across all tracks (CPU MuJoCo ground truth)
CUDA_VISIBLE_DEVICES="" python scripts/eval_tournament.py --n-episodes 20 --output runs/tournament_latest

# Render 3D headless EGL match videos (.webp, .gif, and highlight .gif)
CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl python scripts/render_match_video.py \
  --checkpoint runs/round5_gpu1/r5_vel_dr_robust/best_policy.npz \
  --opponent hard
```

Trained `.npz` checkpoints run via `NumpyMLPPolicyAdapter` (`sim/eval/adapter.py`) in pure NumPy with zero JAX/PyTorch runtime overhead for deployment.

---

## Package Layout

- `sim/mujoco_models/` — `table_v2.xml` (calibrated ITSF v2.1 table), `table_v1.xml`, `table_single_rod.xml`
- `sim/physics/` — `PhysicsConfig`, XML builder (`table_spec.py`, `xml_builder.py`), parity checks
- `sim/envs/` — CPU Gymnasium env (`env.py`), scripted opponent, v1 env
- `sim/mjx/` — GPU MuJoCo MJX env (`env.py`), GPU classical opponents (`opponents.py`), JAX PPO + PFSP (`ppo.py`), domain randomization
- `sim/classical/` — Classical foosball controller (`controller.py`) and ball-control primitives (`primitives.py`)
- `sim/actions/` — Action modes (`vel`, `pos_pd`, `hybrid`, `macro`) and wrappers (`wrappers.py`)
- `sim/rewards/` & `sim/events/` — Dense shaping, last-touch tracking, OOB fault detector (`detector.py`, `v2.py`)
- `sim/eval/` — `PolicyAdapter`, `NumpyMLPPolicyAdapter`, `SB3PolicyAdapter`, `evaluate_matchup`
- `configs/` & `scripts/` — YAML configs, training suites, parity checks, tournament eval, and 3D video renderer
