# FoosBot Simulation & RL Engineering Plan

1-month engineering roadmap to take the FoosBot simulation stack from CPU single-rod prototyping to GPU-accelerated full-table self-play and a Round-Robin Elo tournament.

Related docs: [ideas.md](ideas.md) (module philosophy) · [WALKTHROUGH.md](../sim/WALKTHROUGH.md) (developer guide) · [architecture.md](../../docs/architecture.md) (system block diagram) · [v1_env_spec.md](../sim/sim/docs/v1_env_spec.md) (legacy v1 baseline).

---

## 1. Locked Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| **Dual-Stack RL** | CPU MuJoCo + SB3 (local) / Cloud GPU MuJoCo MJX + JAX PPO (scale) | Fast local debugging & classical/macro baselines on Windows/CPU; `2048+` parallel envs on GPU for full-table PPO & self-play. *Ray RLlib deferred.* |
| **Obs vs. Events Split** | Pure kinematics in `Observation`; step flags in `SimEvents` | Policies only consume vision/encoder-observable kinematics (sim-to-real ready); rewards & TensorBoard consume `SimEvents` via `info`. |
| **Spin Encoding (v2)** | Continuous `(sin(theta), cos(theta))` per rod (`50-D` full / `15-D` reduced) | Eliminates `±pi` wraparound discontinuity in neural policy inputs (classical policies auto-handle both 42-D v1 and 50-D v2). |
| **MJX-Ready Geometry** | Primitive tilted `box` wedges for 7° corner ramps (`table_v2.xml`) | Removes `.obj` mesh assets (`corner_ramp.obj`) that fail or slow down MJX GPU collision pipelines while eliminating corner dead spots. |
| **Physical Actuation** | Velocity motors (`±1.5 m/s` slide, `±40.0 rad/s` spin) underneath `ActionWrapper`s | Matches [motor_sizing.py](../../tools/motor_sizing.py) and [motor_sizing_linear.py](../../tools/motor_sizing_linear.py); lets Tracks A–D share one physics backend. |
| **Windows Multiprocessing** | Picklable top-level `FoosballEnvFactory` + `SubprocVecEnv` | Avoids Windows `spawn` pickling errors with nested closures/lambdas. |
| **Checkpointing** | Periodic + `SIGINT`/`SIGTERM` save (`latest_model.zip`, `latest_vecnormalize.pkl`, `train_state.json`) | Exact step accounting (`reset_num_timesteps=False`) lets long runs pause and resume seamlessly. |
| **Unified Evaluation** | `PolicyAdapter` ABC (`SB3PolicyAdapter`, `CallablePolicyAdapter`) | Same `evaluate_matchup` runner evaluates Classical, SB3, and future JAX checkpoints head-to-head. |

---

## 2. System Architecture Flow

```mermaid
flowchart LR
    TS["TableSpec and PhysicsConfig"] --> XB["xml_builder.py"]
    XB --> XML["table_v2.xml and table_single_rod.xml"]
    XML --> CPU["CPU MuJoCo FoosballEnv"]
    XML --> GPU["Cloud GPU MuJoCo MJX"]

    CPU --> OBS["Observation (Kinematics Only)"]
    CPU --> DET["EventDetector -> SimEvents"]
    GPU --> OBS
    GPU --> DET

    OBS --> T0["Track 0: ClassicalFoosballPolicy"]
    OBS --> POL["RL Policy (Tracks A/B/C/D)"]

    POL --> WRP["ActionWrapper (pos_pd / vel / hybrid / macro)"]
    T0 --> CTRL["Physical Velocity Commands (±1.5 m/s, ±40 rad/s)"]
    WRP --> CTRL
    CTRL --> CPU
    CTRL --> GPU

    DET --> REW["AnnealedRewardEngine (1.0 -> 0.05 shaping)"]
    DET --> LOG["Monitor / TensorBoard / Constraints"]
    REW --> SB3["CPU SB3 PPO (Pause and Resume)"]
    REW --> JAX["GPU JAX PPO and Self-Play Pool"]

    SB3 --> CKPT["Checkpoints (.zip + vecnormalize.pkl)"]
    JAX --> CKPT
    T0 --> ADPT["PolicyAdapter"]
    CKPT --> ADPT
    ADPT --> TOURN["Round-Robin Elo Tournament"]
    TOURN --> REAL["Deployment -> software/control/"]
```

---

## 3. `TableSpec` & Actuator Specifications

Physical constants in `sim/physics/table_spec.py` follow ITSF table geometry and hardware motor sizing in [motor_sizing.py](../../tools/motor_sizing.py) and [motor_sizing_linear.py](../../tools/motor_sizing_linear.py):

| Parameter | Value | Notes |
|---|---|---|
| Playing surface | `1.20 m × 0.68 m` (`half_x = 0.60`, `half_y = 0.34`) | `z = 0` top plane |
| Goal mouth | `0.20 m` wide × `0.15 m` high (`y ∈ [-0.10, 0.10]`) | Home defends `-x`, scores at `+x` |
| Rod positions (`x`) | `[-0.525, -0.375, -0.225, -0.075, 0.075, 0.225, 0.375, 0.525]` m | `150 mm` spacing, `1-2-5-3` lineup per side |
| Rod bar & mass | `16 mm` solid bar, `2.0 kg` per rod | Non-colliding bar; figures/feet take ball contact |
| Rod height & clearance | Axis `z = 0.079375 m`, foot bottom `z ≈ 0.008 m` | `8 mm` floor clearance avoids ball pinching |
| Ball | `36 mm` diameter (`r = 0.018 m`), `25 g` (`0.025 kg`) | Tuned rolling & wall restitution (`0.45–0.85` bounce ratio) |
| Slide travel limits | `gk: ±0.11`, `def: ±0.185`, `mid: ±0.08`, `fwd: ±0.12` m | Non-wall collision bounds |
| Corner ramps | 4× tilted primitive `box` wedges (`7°` slope, `~0.15 m` legs) | Flush with floor/walls; MJX-safe, zero dead spots |
| Slide actuator | `±1.5 m/s` (`kv = 60`, `forcerange = [-120, 120] N`) | Sized for `150 mm` rapid lateral coverage |
| Spin actuator | `±40.0 rad/s` (`kv = 2.0`, `forcerange = [-10, 10] N·m`) | Sized for `~90°` strike target in [motor_sizing.py](../../tools/motor_sizing.py) |
| Solver & timing | `dt = 0.0005 s`, `frame_skip = 20` (`100 Hz`), `implicitfast`, `pyramidal`, `ccd_iterations = 50`, `condim = 3` | Prevents high-speed (`40 rad/s`) foot/wall tunneling |

Both `table_v2.xml` (full 8-rod) and `table_single_rod.xml` (full walls/goals + single `home_gk_rod` at `x = -0.525`) are generated procedurally by `xml_builder.py` via `build_xml_string(variant=..., single_rod=...)`.

---

## 4. `SimEvents` & Annealed Reward Specification

### `SimEvents` (`sim/events/detector.py`)

| Event Flag | Trigger Logic | Purpose |
|---|---|---|
| `home_touched` / `away_touched` | Ball-to-figure/foot contact on respective team; outputs `home_touch_rod` / `away_touch_rod` | Contact attribution & cooldown gating |
| `wall_bank` | Ball contacts side/end wall geom | Bank-shot detection & constraint checks |
| `pass_completed` | Distinct home rod touch following prior home rod touch with no away touch in between | Team play shaping & `require_pass` constraint |
| `shot_on_target` | Home touch imparting `ball_vx >= 0.6 m/s` whose linear ray to `x = +0.60` lies in `\|y\| <= 0.12` | Rewards purposeful strikes before goal sparsity clears |
| `save_block` | Home `gk`/`def` touch when incoming ball had `prev_vx <= -0.4 m/s` aimed at `\|y_proj\| <= 0.14` and post-touch `ball_vx > -0.1` | Directly teaches goalkeeper & defense blocks |
| `own_goal` | `goal_away` immediately following last touch by `"home"` | Penalizes backward self-kicks |
| `ball_stalled` | Ball speed `< 0.03 m/s` for `>= 50` steps | Prevents stalling/time-wasting exploits |
| `spin_spam` | Mean `\|spin_cmd\| > 0.75` for `>= 15` steps while ball is `> 0.15 m` from controlled rod(s) | Eliminates blind helicopter spinning |
| `touch_cooldown_active` | Within `5` steps of previous home touch | Blocks touch-juggling reward farming |
| `goal_home` / `goal_away` / `oob` | Ball enters `+x` / `-x` goal site or leaves table bounds | Episode outcome & termination/truncation |

### `AnnealedRewardEngine` (`sim/rewards/v2.py`)

`total_reward = outcomes + shaping_scale * dense_shaping + regularizers`, where `shaping_scale` anneals linearly with `anneal_progress ∈ [0.0, 1.0]` from `1.0` down to `min_shaping_scale = 0.05`.

| Category | Term | Default Weight | Notes |
|---|---|---|---|
| **Outcomes (unannealed)** | `goal_home` / `goal_away` | `+1.0` / `-1.0` | Primary win/loss objective; `invalid_goal_penalty = 0.0` under constraints |
| **Dense Shaping (annealed)** | `ball_progress` | `0.02` | Sign flips automatically for `task = "C"` (defend) |
| | `ball_track` | `0.08` | Lateral alignment progress toward ball |
| | `touch` / `touch_forward` | `0.02` / `0.05` | `touch` suppressed when `touch_cooldown_active`; `touch_forward` scales with `max(0, ball_vx)` |
| | `shot_on_target` / `save_block` / `pass_completed` | `0.08` / `0.15` / `0.05` | Event-driven skill shaping from `SimEvents` |
| **Regularizers (unannealed)** | `alive` | `-0.0001` | Mild urgency penalty |
| | `oob_penalty` / `own_goal_penalty` | `-0.25` / `-0.30` | Penalizes ejecting ball or kicking into own goal |
| | `stall_penalty` / `spin_spam_penalty` | `-0.005` / `-0.002` | Suppresses dead-ball stalling and off-ball spinning |

---

## 5. Five-Track Control Contracts

| Track | Wrapper / Policy | `action_mode` | Action Space (per rod / full) | Execution Contract | Best Fit |
|---|---|---|---|---|---|
| **Track 0** | `ClassicalFoosballPolicy` | N/A (`callable`) | N/A -> `8-D` physical norm `[-1, 1]` | Multi-bounce intercept predictor + `track_y`/`block_goal`/`timed_kick`/`lift_out_of_way` | Benchmark, curriculum opponent, Track D executor |
| **Track A** | `PositionPDActionWrapper` | `"pos_pd"` | `Box(-1, 1, shape=(2 or 8,))` | `[slide_norm, angle_norm]` -> shortest-arc PD tracking to physical velocity | Smooth sim-to-real & precise positioning |
| **Track B** | `VelocityActionWrapper` | `"vel"` | `Box(-1, 1, shape=(2 or 8,))` | Direct clipped `[slide_vel, spin_vel]` pass-through (`±1.5 m/s`, `±40 rad/s`) | Raw peak speed / unconstrained RL ceiling |
| **Track C** | `HybridSkillActionWrapper` | `"hybrid"` | `Box(-1, 1, shape=(2 or 8,))` | `[slide_norm, kick_or_tilt]`: `>0.3` cock+whip, `<-0.3` lift `±pi/2`, else ready vertical | Clean separation of positioning vs. shot timing |
| **Track D** | `MacroActionWrapper` | `"macro"` | `Discrete(N)` / `MultiDiscrete([N]*4)` | Selects discrete skills (`defend`, `block_lane`, `clear`, `pass_to`, `shoot`, `catch`, `lift`) at `10 Hz` (`decision_skip=10`) | Long-horizon multi-rod strategy & passing |

---

## 6. 1-Month Roadmap (Weeks 1–4)

### Week 1 — Sim v2, Single-Rod Curriculum & Classical v1
- **Deliverables:**
  - `TableSpec` + procedural `table_v2.xml` & `table_single_rod.xml` passing restitution, rolling friction, corner-wedge return, and `40 rad/s` anti-tunneling tests.
  - `SimEvents` + `EventDetector`, `AnnealedRewardEngine`, and all 4 action wrappers (`vel`, `pos_pd`, `hybrid`, `macro`).
  - Classical AI v1 (`predictor.py`, `primitives.py`, `controller.py`) beating `RandomPolicy` and competitive vs. `ScriptedAwayPolicy`.
  - CPU SB3 trainer (`train_v2.py`, `cpu_*.yaml`) with Windows-safe `SubprocVecEnv`, `VecNormalize`, SIGINT/periodic resume, TensorBoard, and `PolicyAdapter`.
  - Phase 2 integration wiring `table_v2.xml`, 50-D/15-D `sin/cos` observations, `EventDetector`, `AnnealedRewardEngine`, and `control_rod` Task C support into `FoosballEnv`, plus initial CPU single-rod GK & FWD runs (`500k` steps).
- **Exit Gate:** `pytest` green across all suites; single-rod GK saves `>60%` of curriculum interceptions and single-rod FWD scores reliably against `zero` opponent.

### Week 2 — Cloud GPU MJX Scaling, Action Track Bake-Off & Classical v2
- **Deliverables:**
  - Port primitive-only `table_v2.xml` to **MuJoCo MJX + JAX PPO** on Cloud GPU (`2048+` envs); verify contact/bounce parity against CPU MuJoCo.
  - Run controlled single-rod + full-table benchmarks comparing Tracks A (`pos_pd`), B (`vel`), C (`hybrid`), and D (`macro`) under identical `TableSpec` and `AnnealedRewardEngine` budgets.
  - Upgrade **Classical AI v2**: intentional rod-to-rod passing (`mid -> fwd`), bank-shot corner aiming, automatic rod-lifting on own back-line clears, and GK/Def zone handoff.
- **Exit Gate:** MJX reaches `>= 20,000 env steps/s` on GPU without tunneling; winning action tracks identified against Classical v1/v2.

### Week 3 — Full-Table RL, Curriculum & Sim-to-Real Hardening
- **Deliverables:**
  - Full 8-rod training curriculum progressing from `away_policy: zero` -> `ClassicalFoosballPolicy("away", "easy" -> "medium" -> "hard")`.
  - Enable `DomainRandomizationRanges` (ball mass `22–28 g`, friction `0.85–1.15x`, motor delay `0–3` steps, sensor noise) and rule-layer creativity constraints (`no_direct`, `require_pass`).
  - Validate top policies against `LatencyBudget` (`100 Hz`, `20 ms` max obs age, `8 ms` action deadline).
- **Exit Gate:** Top full-table RL agent achieves positive goal differential vs. `Classical("hard")` over a 50-seed mirrored evaluation.

### Week 4 — Self-Play League & Round-Robin Elo Tournament
- **Deliverables:**
  - Prioritized Fictitious Self-Play (PFSP) league on MJX GPU maintaining historical checkpoints across skill tiers to eliminate blind spots and deterministic exploits.
  - Unified **Round-Robin Elo Tournament** via `PolicyAdapter` & `evaluate_matchup` across: Classical v2 (`easy/med/hard`), Track A/B/C/D champions, Self-Play League champion, and `ScriptedAwayPolicy`.
  - Video contact-sheet diagnostics + export top policy weights (ONNX / C++ or Python inference runtime) into `software/control/` (Domain 3).
- **Exit Gate:** Reproducible Elo leaderboard (`>= 100` games per pairing, mirrored seeds) and verified inference runtime meeting `< 8 ms` step budget.

---

## 7. Risk Register & Cut-Off Criteria

| Risk | Likelihood / Impact | Mitigation | Cut-Off Criterion |
|---|---|---|---|
| **Reward hacking** (spin-spam, ball juggling, off-table yeets) | High / High | `touch_cooldown=5`, `spin_spam_penalty`, `stall_penalty`, `oob_penalty`, shaping anneal `1.0 -> 0.05` | If policy `spin_spam` rate `>15%` or goals drop as shaping anneals, freeze dense weights & tighten `spin_spam_penalty` before scaling. |
| **MJX vs. CPU MuJoCo physics divergence** | Medium / High | Primitive box ramps only, `pyramidal` cone, `implicitfast`, `dt = 0.0005`, parity test suite | If MJX `40 rad/s` kick tunnels or ball-drop restitution drifts `>15%` from CPU, sub-step MJX or cap effective spin in MJX before Week 3 full-table runs. |
| **Raw Velocity (Track B) fails to learn full-table play** | Medium / Medium | Parallel Tracks A (`pos_pd`), C (`hybrid`), D (`macro`) share the same env & eval pipeline | **End of Week 2 cut-off:** Drop any track that fails to beat `ScriptedAwayPolicy` or lags Track A/C by `>30%` win rate after equal GPU budget. |
| **CPU `SubprocVecEnv` hangs or breaks resume on Windows** | Medium / Low | Top-level picklable `FoosballEnvFactory`, `if __name__ == "__main__":`, signal-safe checkpoint test | Caught automatically in Week 1 `test_training_resume.py`; fall back to `DummyVecEnv` per worker or Linux/WSL2 if OS pipe instability recurs. |
| **Sim-to-Real gap on physical hardware** | Medium / High | `DomainRandomizationRanges`, `DelayedActionBuffer`, `calibration_checklist.md` empirical fit | Do not deploy to physical table motors until policy survives `0–30 ms` delayed obs + `±15%` friction randomization with `<20%` Elo drop. |
