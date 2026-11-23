# FoosBot Sim & RL Developer Walkthrough

Practical guide to running, inspecting, training, and evaluating the MuJoCo foosball simulation, classical AI, and RL stack inside `software/sim/`.

For high-level design rationale and the 1-month schedule, see [ideas.md](../rl/ideas.md) and [plan.md](../rl/plan.md). Legacy v1 and hardware specs live in [v1_env_spec.md](sim/docs/v1_env_spec.md), [calibration_checklist.md](sim/docs/calibration_checklist.md), and [hardware_hil.md](sim/docs/hardware_hil.md).

---

## 1. Environment Setup

Run all commands from `software/sim/`.

**Windows (PowerShell):**

```powershell
cd software/sim
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

**macOS / Linux:**

```bash
cd software/sim
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

> **Worktree Note:** If running inside a separate git worktree while `.venv` is installed editable against the main repo, point `PYTHONPATH` to your worktree's `software/sim` folder before invoking Python or `pytest`:
> ```powershell
> $env:PYTHONPATH = "<WORKTREE_PATH>\software\sim"
> python -c "import sim; print(sim.__file__)"
> ```

---

## 2. Directory Map & Module Responsibilities

```text
software/sim/
├── configs/
│   ├── cpu_single_rod_gk.yaml      # Single-rod goalkeeper defense (Task C)
│   ├── cpu_single_rod_fwd.yaml     # Single-rod striker curriculum (Task B)
│   ├── cpu_full_table_vel.yaml     # Full 8-rod velocity RL (Track B)
│   ├── cpu_full_table_pos.yaml     # Full 8-rod Position+Angle PD RL (Track A)
│   ├── cpu_full_table_macro.yaml   # Full 8-rod discrete macro-action RL (Track D)
│   └── ppo_*.yaml                  # Legacy v1 training configs
├── scripts/
│   ├── view_table.py               # Interactive MuJoCo viewer (--model v2|v1|single_rod)
│   ├── demo_classical.py           # Live viewer & headless video/keyframe Classical AI demo
│   ├── train_v2.py                 # CPU SB3 PPO trainer with pause/resume & TensorBoard
│   ├── overnight_train_v2.py       # Resumable multi-stage overnight CPU training + eval runner
│   ├── play_policy.py              # Watch any trained SB3 v2 checkpoint live or export GIF/keyframes
│   ├── smoke_test.py               # Quick env + real_interface sanity check
│   ├── evaluate.py / diagnose_policy.py / plot_training.py
├── sim/
│   ├── physics/                    # TableSpec, PhysicsConfig, procedural xml_builder.py
│   ├── mujoco_models/              # table_v2.xml, table_single_rod.xml, legacy table_v1.xml
│   ├── envs/                       # FoosballEnv, spawn.py, scripted.py, debug.py
│   ├── events/                     # SimEvents & EventDetector (outside policy obs)
│   ├── rewards/                    # AnnealedRewardEngine (v2.py), legacy RewardComputer, constraints.py
│   ├── actions/                    # ActionWrappers (vel, pos_pd, hybrid, macro)
│   ├── classical/                  # Trajectory predictor, primitives, ClassicalFoosballPolicy
│   ├── training/                   # Windows-safe SubprocVecEnv trainer w/ pause/resume
│   ├── eval/                       # PolicyAdapter, evaluate_matchup, creativity analysis
│   └── real_interface/             # LatencyBudget, DomainRandomizationRanges, HIL contracts
└── tests/                          # Pytest suites (physics, classical, events/rewards/actions, resume)
```

---

## 3. Physics Model (`TableSpec` -> XMLs)

Table geometry and motor limits are defined once in `sim/physics/table_spec.py` (`TableSpec` and `PhysicsConfig` dataclasses) and compiled into MJCF XML by `sim/physics/xml_builder.py`:

- **Generated models (`sim/mujoco_models/`):**
  - `table_v2.xml`: Default (`model_variant="v2"`). Full 8-rod ITSF-scale table (`1.20 m × 0.68 m`, `150 mm` rod pitch, `1-2-5-3` lineup, `36 mm` / `25 g` ball, `8 mm` foot-to-floor clearance).
  - `table_single_rod.xml`: (`model_variant="single_rod"`). Same table walls, corner ramps, and goals, isolating `home_gk_rod` at `x = -0.525` for focused defense/interception training.
  - `table_v1.xml`: Legacy static XML (`model_variant="v1"`, uses `.obj` corner ramp meshes).
- **MJX-friendly corner ramps:** The 4 `7°` corner wedges (`0.15 m` legs) are built from tilted primitive `box` geoms flush with the walls and floor (`z = 0`). Removing `.obj` meshes eliminates corner dead spots and keeps `table_v2.xml` compatible with Cloud GPU MuJoCo MJX.
- **Actuator & solver limits:** `FoosballEnv` (`ENV_VERSION = "2.0.0"`) defaults to `v_slide_max = 1.5 m/s` (`kv = 60`, `forcerange = [-120, 120]`) and `w_spin_max = 40.0 rad/s` (`kv = 2.0`, `forcerange = [-10, 10]`). Solver uses `timestep = 0.0005 s` (`frame_skip = 20` -> `100 Hz` control), `implicitfast`, `pyramidal` friction cone, `condim = 3`, and `ccd_iterations = 50` so `40 rad/s` strikes never tunnel through ball or walls.
- **Observation & reward modes:** `obs_spin_encoding="sincos"` is the default (`50-D` full / `15-D` reduced with `[slide, sin(spin), cos(spin), slide_v, spin_v]` per rod); pass `obs_spin_encoding="angle"` for legacy `42-D` / `14-D` observations. `reward_mode="v2"` uses `EventDetector` + `AnnealedRewardEngine` (`set_anneal_progress(frac)`), with `reward_mode="v1"` available for legacy `RewardComputer`.

---

## 4. Interactive MuJoCo Viewer

Inspect the table, bounce physics, and corner ramps interactively using [scripts/view_table.py](scripts/view_table.py):

```bash
# Default v2 full table (drops ball from above with random lateral velocity)
python scripts/view_table.py --model v2

# Single-rod goalkeeper table or legacy v1 XML
python scripts/view_table.py --model single_rod
python scripts/view_table.py --model v1
```

Press **Backspace** (Reset) or **Reload** inside the MuJoCo viewer to drop a fresh ball onto the field. The model includes a pre-framed `top_angled` camera for both interactive inspection and offscreen rendering.

---

## 5. Classical AI Pipeline (Track 0)

The classical controller lives in `sim/classical/` and runs in real time from raw kinematics without learned weights:

1. **Trajectory Prediction (`predictor.py`):** `predict_ball_intercept(...)` projects 2D ball motion forward with rolling friction deceleration (`decel = 0.25`) and multi-bounce side-wall reflections (`y = ±0.322 m`, `restitution = 0.85`), returning an `InterceptPrediction` (`will_reach`, `t_intercept`, `y_intercept`, `vy_at_intercept`, `speed_at_intercept`).
2. **Skill Primitives (`primitives.py`):** Stateless normalized `[-1, 1]` controllers per rod:
   - `track_y`: Selects the nearest reachable figure on that rod and drives slide commands within joint limits.
   - `block_goal`: Closes the geometric shot ray from the ball into the `0.20 m` goal mouth.
   - `timed_kick`: Cocks figures back as the ball approaches the strike window (`[x_rod - 0.03, x_rod + 0.06]`) and whips forward cleanly without backward self-kicks.
   - `lift_out_of_way`: Rotates rod horizontal (`±pi/2`) to clear shooting lanes for back-line rods.
   - `execute_rod_skill(skill, ...)`: Dispatcher supporting `"defend"`, `"block_lane"`, `"clear"`, `"pass_to"`, `"shoot"`, `"catch"`, `"lift"` (reused by Track D macro wrappers).
3. **Policy Controller (`controller.py`):** `ClassicalFoosballPolicy(team="home"|"away", difficulty="easy"|"medium"|"hard")` calls `configure_from_model(model)` to adapt to any MuJoCo XML, handles both `42-D` v1 and `50-D` v2 (`sin/cos`) observations, and mirrors coordinates cleanly when playing `"away"`. Also selectable directly in `FoosballEnv(away_policy="classical_easy"|"classical_medium"|"classical_hard")`.

**Run the demo:**

```bash
# Live MuJoCo viewer at 100 Hz (defaults to table_v2.xml, 1.5 m/s, 40 rad/s)
python scripts/demo_classical.py --home classical_hard --away classical_medium --episodes 3

# Headless evaluation + MP4/GIF (automatically saves a *_keyframes.png contact sheet fallback)
python scripts/demo_classical.py --headless --episodes 3 --save-video runs/classical_demo.mp4
```

---

## 6. Events, Annealed Rewards & RL Action Wrappers

### `SimEvents` (`sim/events/detector.py`)
`EventDetector` scans MuJoCo contacts and ball kinematics each step and outputs a `SimEvents` dataclass (and `Monitor`-safe scalar keys in `info`) **strictly separate** from the agent's kinematic `Observation`:
- Touch & possession: `home_touched`, `away_touched`, `home_touch_rod`, `away_touch_rod`, `wall_bank`, `pass_completed`.
- Shot & defense quality: `shot_on_target`, `save_block`, `own_goal`.
- Outcome & anti-exploit flags: `goal_home`, `goal_away`, `oob`, `ball_stalled` (`< 0.03 m/s` for 50 steps), `spin_spam` (`|spin_cmd| > 0.75` off-ball for 15 steps), and `touch_cooldown_active` (`5`-step anti-juggle lock).

### `AnnealedRewardEngine` (`sim/rewards/v2.py`)
Consumes `SimEvents` and kinematics to return `(total_reward, components)`:
- **Unannealed outcomes:** `goal_home = +1.0`, `goal_away = -1.0`.
- **Annealed dense shaping (`shaping_scale` decays linearly `1.0 -> 0.05` via `set_anneal_progress`):** `ball_progress` (`0.02`, sign-flipped only on full-table `task = "C"` role-swap; positive clearance for single-rod `control_rod = "gk"` defense), `ball_track` (`0.08`), `touch` (`0.02`, gated by cooldown), `touch_forward` (`0.05`), `shot_on_target` (`0.08`), `save_block` (`0.15`), `pass_completed` (`0.05`).
- **Unannealed anti-hack penalties:** `alive = -0.0001`, `oob_penalty = 0.25`, `stall_penalty = 0.005`, `spin_spam_penalty = 0.002`, `own_goal_penalty = 0.30`.
- Rule-layer constraints (`no_direct`, `require_pass`, `no_same_rod_spam`) remain available via `sim/rewards/constraints.py`.

### RL Action Wrappers (`sim/actions/wrappers.py`)
Wrap any 2-D (`control_rod`) or 8-D `FoosballEnv` using `wrap_action_mode(env, mode=...)`:

| `mode` | Wrapper Class | Policy Command Meaning |
|---|---|---|
| `"vel"` | `VelocityActionWrapper` | Track B: Clipped `[-1, 1]` velocity commands directly scaled to `±1.5 m/s`, `±40 rad/s`. |
| `"pos_pd"` | `PositionPDActionWrapper` | Track A: Target `[slide_norm, angle_norm]` in `[-1, 1]` tracked via shortest-arc PD into velocity commands. |
| `"hybrid"` | `HybridSkillActionWrapper` | Track C: `[slide_norm, kick_or_tilt]` (`>0.3` whip strike, `<-0.3` lift `±pi/2`, else hold vertical). |
| `"macro"` | `MacroActionWrapper` | Track D: `Discrete(N)` / `MultiDiscrete([N]*4)` skills over `decision_skip = 10` steps (`10 Hz`), wired to `sim.classical.primitives.execute_rod_skill`. |

---

## 7. CPU RL Training, Pause/Resume & Monitoring

### Ready-to-Run CPU Configs (`configs/`)
- `configs/cpu_single_rod_gk.yaml` — Single-rod goalkeeper defense (`model_variant: single_rod`, `control_rod: gk`, `task: C`, `reset_mode: goalie_shots`, `500k` steps).
- `configs/cpu_single_rod_fwd.yaml` — Single-rod forward striker (`control_rod: fwd`, `task: B`, `rod_targeted`, `500k` steps).
- `configs/cpu_full_table_vel.yaml` — Full 8-rod velocity RL (`action_mode: vel`, `away_policy: scripted`, `2M` steps).
- `configs/cpu_full_table_pos.yaml` — Full 8-rod Position+Angle PD RL (`action_mode: pos_pd`, `away_policy: scripted`, `2M` steps).
- `configs/cpu_full_table_macro.yaml` — Full 8-rod discrete macro-action RL (`action_mode: macro`, `decision_skip: 10`, `away_policy: scripted`, `300k` steps).

### Launching, Pausing & Resuming (`scripts/train_v2.py` & `scripts/overnight_train_v2.py`)

`sim/training/trainer.py` uses a top-level picklable `FoosballEnvFactory` for Windows-safe `SubprocVecEnv`, wraps with `Monitor` + `VecNormalize(norm_obs=True, norm_reward=False)`, syncs normalization stats to `eval_env`, and updates `anneal_progress` over training.

```bash
# Start a fresh single-rod striker run
python scripts/train_v2.py --config configs/cpu_single_rod_fwd.yaml --output runs/fwd_v2

# Override parallelism, action wrapper, or total steps from CLI
python scripts/train_v2.py --config configs/cpu_full_table_pos.yaml --output runs/full_pos --n-envs 8 --timesteps 1000000 --action-mode pos_pd

# Interrupt safely anytime with Ctrl+C (SIGINT), then resume to the target step count:
python scripts/train_v2.py --config configs/cpu_full_table_pos.yaml --output runs/full_pos --resume

# Run all 5 stages sequentially overnight (resumable, generates plots/diagnostics/summary.md):
python scripts/overnight_train_v2.py --output runs/overnight_v2 --n-envs 6
```

Each run folder stores:
- `latest_model.zip`, `latest_vecnormalize.pkl`, `train_state.json` (periodic + signal-safe resume state)
- `best_model.zip`, `best_vecnormalize.pkl`, `evaluations.npz` (updated by `EvalCallback`)
- `tb/` (TensorBoard event logs including `rollout/home_goal_rate` & `rollout/away_goal_rate`)

### Monitoring, Playback & Policy Evaluation

```bash
# Live TensorBoard curves
tensorboard --logdir runs/

# Watch a trained policy live or export headless GIF + keyframes
python scripts/play_policy.py --model runs/overnight_v2/02_single_rod_fwd/best_model.zip --config configs/cpu_single_rod_fwd.yaml --episodes 3
python scripts/play_policy.py --model runs/overnight_v2/02_single_rod_fwd/best_model.zip --config configs/cpu_single_rod_fwd.yaml --headless --save-video runs/fwd_rollout.mp4

# Diagnostics & training curves
python scripts/diagnose_policy.py --model runs/overnight_v2/02_single_rod_fwd/best_model.zip --config configs/cpu_single_rod_fwd.yaml
python scripts/plot_training.py --run runs/overnight_v2/02_single_rod_fwd
```

For head-to-head evaluation across backends, `sim/eval/adapter.py` defines `PolicyAdapter`:
- `SB3PolicyAdapter(model_path, vecnormalize_path=...)` normalizes raw observations directly using saved `obs_rms` stats.
- `CallablePolicyAdapter(fn)` wraps classical or scripted policies.
- `evaluate_matchup(home_adapter, away_adapter, env_factory, n_episodes=10)` produces win/draw/goal/OOB tallies across deterministic seeds.

---

## 8. Running Tests

Run the simulation test suite from `software/sim/` (using `PYTHONPATH` if inside a worktree):

```bash
pytest -v tests/
```

---

## 9. Plugging into Week-2+ MJX GPU Scaling & Self-Play

Everything built in v2 carries straight into Cloud GPU training without changing policy or evaluation contracts:
1. **Physics parity:** `table_v2.xml` contains zero `.obj` meshes, allowing `mujoco.mjx.put_model(...)` to compile the exact same table and `1.5 m/s` / `40 rad/s` actuators across `2048+` GPU envs.
2. **Vectorized shaping:** `EventDetector` and `AnnealedRewardEngine` operate purely on ball/rod kinematics and contact events, translating directly into `jax.vmap` step functions while preserving the exact `50-D` `Observation` layout.
3. **League & Elo tournament:** Because `SB3PolicyAdapter`, JAX-exported policies, and `ClassicalFoosballPolicy` all expose the same `(obs) -> action` `PolicyAdapter` interface, Week-4 Round-Robin Elo tournaments and self-play opponent pools compare all 5 tracks cleanly on equal footing.
