# Foosball Sim Environment Spec

**Environment ID:** `FoosballEnv` (`ENV_VERSION = "2.0.0"`)  
**Stack:** MuJoCo (`table_v2.xml` / `table_single_rod.xml`) + Gymnasium + Stable-Baselines3 (PPO)

## Game Slice

- **Field:** Full-size playing surface, `1.20 m × 0.68 m` (`half_x = 0.60`, `half_y = 0.34`). Goal mouth `0.20 m × 0.15 m`.
- **Corners:** Four `7°` tilted primitive box wedges (`0.15 m` legs, zero `.obj` mesh dependencies for MuJoCo MJX compatibility).
- **Rods:** 8 total in `table_v2.xml` (4 per team, `150 mm` pitch, `1–2–5–3` lineup from each goal); `table_single_rod.xml` isolates `home_gk` at `x = -0.525`.
  - Home (`-x` to `+x` attack): `gk` (`-0.525`), `def` (`-0.375`), `mid` (`-0.075`), `fwd` (`0.225`).
  - Away (`+x` to `-x` attack): `fwd` (`-0.225`), `mid` (`0.075`), `def` (`0.375`), `gk` (`0.525`).
- **Rod mass:** solid `16 mm` bar, `2.0 kg` each; `8.0 mm` foot-to-floor clearance.
- **Ball:** `36 mm` sphere, `25 g`.

## Timing

| Parameter | Value | Notes |
|---|---|---|
| Physics timestep (`dt`) | `0.0005 s` | MuJoCo `option/timestep`, `implicitfast`, `pyramidal` cone, `condim=3`, `ccd_iterations=50` |
| Frame skip | `20` | `100 Hz` control (`0.01 s` per step) |
| Max episode steps | `3000` | `30 s` of control time (default) |
| Gravity | `-9.81 m/s²` | World `-Z` |

## Action Space

Base `FoosballEnv` uses velocity-controlled actuators with defaults `v_slide_max = 1.5 m/s` (`kv = 60`, `forcerange = [-120, 120]`) and `w_spin_max = 40.0 rad/s` (`kv = 2.0`, `forcerange = [-10, 10]`).

- **Full team (`control_rod=None`):** `Box(-1, 1, shape=(8,), dtype=float32)` ordered `[gk_slide, gk_spin, def_slide, def_spin, mid_slide, mid_spin, fwd_slide, fwd_spin]`.
- **Single-rod curriculum (`control_rod=gk|def|mid|fwd`):** `Box(-1, 1, shape=(2,), dtype=float32)` for `[slide, spin]`.

Swappable wrappers in `sim.actions` (`wrap_action_mode(env, mode=...)`):
- `"vel"` (`VelocityActionWrapper`) — clipped `[-1, 1]` velocity commands
- `"pos_pd"` (`PositionPDActionWrapper`) — normalized `[slide_norm, angle_norm]` targets via shortest-arc PD
- `"hybrid"` (`HybridSkillActionWrapper`) — `[slide_norm, kick_or_tilt]`
- `"macro"` (`MacroActionWrapper`) — discrete tactical skills over `decision_skip` steps

## Observation Space

All rod states use 5-float `sincos` encoding: `[slide, sin(spin), cos(spin), slide_v, spin_v]`.

- **Full (`obs_mode="full"`):** `Box(-inf, inf, shape=(50,), dtype=float32)`
  - `0:3` — ball `(x, y, z)` (m)
  - `3:6` — ball linear velocity `(vx, vy, vz)` (m/s)
  - `6:26` — home rods (`gk, def, mid, fwd` × 5 floats)
  - `26:46` — away rods (`gk, def, mid, fwd` × 5 floats)
  - `46:48` — ball → home goal `(dx, dy)` (m)
  - `48:50` — ball → away goal `(dx, dy)` (m)
- **Reduced (`obs_mode="reduced"`, requires `control_rod`):** `Box(-inf, inf, shape=(15,), dtype=float32)` — ball pos/vel (`6`) + controlled rod (`5`) + goal xy vectors (`4`).

## Events & Rewards (`sim.events` & `sim.rewards`)

- `EventDetector` emits `SimEvents` (`home_touched`, `away_touched`, `wall_bank`, `pass_completed`, `shot_on_target`, `save_block`, `own_goal`, `goal_home`, `goal_away`, `oob`, `oob_fault_team`, `timeout`, `ball_stalled`, `spin_spam`, `touch_cooldown_active`) outside policy observations.
- `AnnealedRewardEngine` combines:
  - **Unannealed outcomes:** `goal_home = +1.0`, `goal_away = -1.0`
  - **Annealed dense shaping (`shaping_scale`: `1.0 -> 0.05` via `set_anneal_progress`):** `ball_progress` (`0.02`), `ball_track` (`0.08`), `touch` (`0.02`), `touch_forward` (`0.05`), `shot_on_target` (`0.08`), `save_block` (`0.15`), `pass_completed` (`0.05`)
  - **Unannealed regularization / anti-hack:** `alive = -0.0001`, `oob_fault_loss = True` (faulting team loses; otherwise `oob_penalty = 0.25`), `timeout_penalty = 0.50`, `stall_penalty = 0.005`, `spin_spam_penalty = 0.002`, `own_goal_penalty = 0.30`

## Tasks & Constraints

- **Tasks:** `A` (progress), `B` (score, default), `C` (defend — full-table vs `scripted` swaps roles onto away rods; single-rod `control_rod="gk"` stays on `home_gk`).
- **Constraints (`sim.rewards.constraints`):** `none`, `no_direct`, `require_pass`, `no_same_rod_spam`.

## Reset Modes (`sim.envs.spawn`)

`SPAWN_MODES`: `standard`, `deterministic`, `random`, `rod_targeted`, `curriculum_interception`, `goalie_shots`.

## Hardware & Domain Randomization

See [`sim/real_interface.py`](../sim/real_interface.py), [`calibration_checklist.md`](calibration_checklist.md), and [`hardware_hil.md`](hardware_hil.md).
