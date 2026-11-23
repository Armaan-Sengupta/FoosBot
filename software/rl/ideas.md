This document captures the modular architecture for `software/sim/` so the foosball stack is easy to follow and cleanly extends across tasks, action spaces, algorithms, and training backends (CPU Stable-Baselines3 vs. GPU MuJoCo MJX/JAX).

For the 1-month execution schedule and locked specs, see [plan.md](plan.md). For day-to-day developer commands, see [WALKTHROUGH.md](../sim/WALKTHROUGH.md). For the legacy v1 baseline contract, see [v1_env_spec.md](../sim/sim/docs/v1_env_spec.md).

### General Requirements for Project

- **Simulator (`MuJoCo` + `Gymnasium`)**
  - Physics-faithful table, 8 rods (1–2–5–3 lineup), figures, corner ramps, and ball rendered in 3D via MuJoCo.
  - Pure step transition (`reset`, `step`) advancing rigid-body contacts at `2 kHz` (`dt = 0.0005 s`, `frame_skip = 20` -> `100 Hz` control) and returning purely physical `Observation` kinematics.
  - Geometry generated procedurally from one `TableSpec` source of truth so CPU MuJoCo and GPU MuJoCo MJX share identical mechanics.

- **Training & Control**
  - **Dual-stack backend:** Support CPU `Stable-Baselines3` (PPO, SAC) for local iteration, debugging, and classical/macro baselines, plus Cloud GPU `MuJoCo MJX + JAX PPO` for `2048+` parallel environments and self-play. *Ray RLlib is deferred* until multi-node orchestration is actually needed; `PolicyAdapter` preserves a clean boundary if added later.
  - **Standardized artifacts:** Update policy weights and biases into standardized `.zip` models + `.pkl` `VecNormalize` statistics + `train_state.json` metadata with clean pause/resume on `SIGINT`/`SIGTERM`.
  - **Decoupled tasks, actions, and events:**
    - *Tasks:* Score (`B`), progress (`A`), defend (`C`), ball dribbling/passing drills, and single-rod vs. full-table curricula (`control_rod`).
    - *Actions:* Swappable control representations (Track 0 Classical plus RL Tracks A–D) wrapping a single physical velocity-actuated table.
    - *Events:* Physics/game milestones (touches, passes, shots on target, saves, wall banks, stalls, own-goals) detected per step and consumed by rewards, constraints, and logging.

- **Answering the State vs. Events Question (`Observation` vs. `SimEvents`)**
  > *Original question:* Should we extend the environment observation state with event flags, or keep more inputs separate?
  - **Decision: Keep `Observation` and `SimEvents` strictly separated.**
  - **`Observation` (policy input — pure kinematics only):** Ball `(x, y, z)` position and `(vx, vy, vz)` velocity, per-rod `slide`, `sin(spin)`, `cos(spin)`, `slide_vel`, `spin_vel`, and ball-to-goal `(dx, dy)` vectors (`50-D` full / `15-D` reduced in v2; `42-D` / `14-D` in v1). Keeping observations purely kinematic ensures policies only see signals measurable by the real overhead camera and rod encoders ([architecture.md](../../docs/architecture.md)).
  - **`SimEvents` (reward/logging input — simulator metadata only):** Step event flags (`home_touched`, `away_touched`, `home_touch_rod`, `away_touch_rod`, `wall_bank`, `pass_completed`, `shot_on_target`, `save_block`, `own_goal`, `goal_home`, `goal_away`, `oob`, `ball_stalled`, `spin_spam`, `touch_cooldown_active`) produced by `EventDetector` and returned in `info` / fed to `AnnealedRewardEngine` and `ConstraintTracker`. Mixing simulator-internal contact heuristics into `Observation` would leak privileged cues and complicate sim-to-real deployment.

### Software Organisation

All simulation, classical control, RL wrappers, training, and evaluation live inside `software/sim/sim/` with strict single-responsibility boundaries:

| Module | Responsibility | Key Components |
|---|---|---|
| `sim/physics/` | Single source of truth for table geometry, inertia, and motor limits | `TableSpec`, `PhysicsConfig`, `xml_builder.py` -> `table_v2.xml` & `table_single_rod.xml` |
| `sim/envs/` | CPU Gymnasium environment, ball spawn curricula, scripted sanity opponents, and replay logging | `FoosballEnv`, `BallSpawnConfig` (`spawn.py`), `ScriptedAwayPolicy` (`scripted.py`), `StateLogger` (`debug.py`) |
| `sim/events/` | Contact- and kinematics-derived game event detection (strictly outside policy `obs`) | `SimEvents`, `EventDetector` (`detector.py`) |
| `sim/rewards/` | Dense-to-sparse annealed reward shaping, anti-hack penalties, and rule-layer constraints | `AnnealedRewardEngine` (`v2.py`), legacy `RewardComputer` (`__init__.py`), `ConstraintTracker` (`constraints.py`) |
| `sim/actions/` | Swappable `gym.ActionWrapper` layers over the velocity-actuated env | `VelocityActionWrapper`, `PositionPDActionWrapper`, `HybridSkillActionWrapper`, `MacroActionWrapper`, `wrap_action_mode` (`wrappers.py`) |
| `sim/classical/` | Analytic trajectory prediction, geometric skill primitives, and tiered classical AI | `predict_ball_intercept` (`predictor.py`), `primitives.py`, `ClassicalFoosballPolicy` (`controller.py`) |
| `sim/training/` | Windows-safe CPU SB3 trainer with pause/resume + future Cloud GPU MJX/JAX PPO | `train_sb3_ppo`, `FoosballEnvFactory` (`trainer.py`), legacy `train_ppo`/`train_sac` (`__init__.py`) |
| `sim/eval/` | Backend-agnostic policy inference, head-to-head matchups, Elo tournaments, and trajectory metrics | `PolicyAdapter`, `SB3PolicyAdapter`, `CallablePolicyAdapter`, `evaluate_matchup` (`adapter.py`), `runner.py`, `analysis.py` |
| `sim/real_interface/` | Hardware/HIL contracts, latency budgets, and domain randomization ranges | `RobotActuatorAPI`, `TableStateEstimatorAPI`, `LatencyBudget`, `DomainRandomizationRanges` (`__init__.py`) |

#### 5 Parallel Control Tracks

All tracks drive the exact same MuJoCo table (`v_slide_max = 1.5 m/s`, `w_spin_max = 40.0 rad/s`) so scores and Elo ratings are directly comparable:

1. **Track 0 — Classical AI (`sim/classical/`):** Multi-bounce wall intercept predictor + geometric skill primitives (`track_y`, `block_goal`, `timed_kick`, `lift_out_of_way`). Serves as immediate benchmark, curriculum opponent, and Track D executor.
2. **Track A — Position + Angle PD (`pos_pd` / `PositionPDActionWrapper`):** Policy outputs normalized target `[slide_norm, angle_norm]` in `[-1, 1]`; wrapper computes shortest-arc wrapped angle error and outputs bounded PD velocity commands. Smooth and aligned with physical position/velocity servos.
3. **Track B — Direct Velocity (`vel` / `VelocityActionWrapper`):** Policy directly outputs normalized `[slide_vel, spin_vel]` scaled to `±1.5 m/s` and `±40.0 rad/s`. Maximum agility; relies on `AnnealedRewardEngine` and single-rod warmups to overcome early exploration noise.
4. **Track C — Hybrid Skills (`hybrid` / `HybridSkillActionWrapper`):** Policy chooses lateral target `slide_norm` plus a high-level spin mode `kick_or_tilt` (`> 0.3` proportional cock/whip kick, `< -0.3` lift figures horizontal `±pi/2` out of the shooting lane, else hold ready vertical).
5. **Track D — Discrete Macro-Actions (`macro` / `MacroActionWrapper`):** Policy picks discrete per-rod skills (`"defend"`, `"block_lane"`, `"clear"`, `"pass_to"`, `"shoot"`, `"catch"`, `"lift"`) at `10 Hz` (`decision_skip = 10`), delegating low-level rod actuation to `primitives.py` or PD fallbacks.

