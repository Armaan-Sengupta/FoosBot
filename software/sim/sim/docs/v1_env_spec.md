# Foosball Sim v1 Environment Spec

**Environment ID:** `Foosball-v1`  
**Version:** `1.3.0`  
**Stack:** MuJoCo + Gymnasium + Stable-Baselines3 (PPO)

## Game Slice

- **Field:** Full-size playing surface, 1.20 m × 0.68 m. Goal mouth 0.20 m wide.
- **Rods:** 8 total (4 per team), lineup 1–2–5–3 from each goal. From the home goal (−x) to the away goal (+x): home goalkeeper, home defense, away forward, home midfield, away midfield, home forward, away defense, away goalkeeper.
  - Home (controlled): goalkeeper (1), defense (2), midfield (5), forward (3).
  - Away (scripted/optional): the same lineup, mirrored.
- **Rod mass:** solid 16 mm bar, 2 kg each.
- **Ball:** 36 mm sphere, 25 g, with contact friction.

## Timing

| Parameter | Value | Notes |
|-----------|-------|-------|
| Physics timestep (`dt`) | 0.0005 s | MuJoCo `option/timestep` |
| Frame skip | 20 | Control at 100 Hz |
| Max episode steps | 1000 | ~10 s of control time |
| Gravity | −9.81 m/s² | World −Z |

## Action Space

### Full team (default)

`Box(low=-1, high=1, shape=(8,), dtype=float32)`

For home rods `[gk, def, mid, fwd]`, interleaved as slide then spin:

| Index | Meaning | Mapping |
|-------|---------|---------|
| 0, 2, 4, 6 | GK, defense, midfield, forward slide velocity | scaled to `±v_slide_max` (m/s) |
| 1, 3, 5, 7 | GK, defense, midfield, forward spin velocity | scaled to `±ω_spin_max` (rad/s) |

Defaults: `v_slide_max = 0.8`, `ω_spin_max = 25.0`. Actions are clipped to `[-1, 1]` before scaling.

Away rods are either held fixed or driven by a scripted policy (not in the agent action vector for v1).

### One-rod curriculum (`control_rod=gk|def|mid|fwd`)

`Box(low=-1, high=1, shape=(2,), dtype=float32)` — `[slide, spin]` for that rod only. Other home rods are held at zero command. Default spawn becomes `rod_targeted` for `home_<control_rod>` when `reset_mode` is left at `random`.

## Observation Space

### Full (default, `obs_mode=full`)

`Box(low=-inf, high=inf, shape=(42,), dtype=float32)`

| Slice | Content | Units |
|-------|---------|-------|
| 0–2 | Ball position `(x, y, z)` | m |
| 3–5 | Ball linear velocity | m/s |
| 6–21 | Home rods, in order gk, defense, midfield, forward. Each is slide, spin, slide vel, spin vel | m, rad, m/s, rad/s |
| 22–37 | Away rods, same order and packing | m, rad, m/s, rad/s |
| 38–39 | Ball → home goal vector (xy) | m |
| 40–41 | Ball → away goal vector (xy) | m |

Spin angles are wrapped to `[−π, π]` in observations.

### Reduced (`obs_mode=reduced`, requires `control_rod`)

`Box(..., shape=(14,), dtype=float32)` — ball pos/vel (6) + controlled rod slide/spin/vels (4) + goal xy vectors (4).

## Goals and Termination

- **Home scores** when ball center enters the **+x** goal volume.
- **Away scores** when ball center enters the **−x** goal volume.
- Episode **terminates** on either goal or when `max_episode_steps` is reached.
- Out-of-bounds (ball leaves table bounds vertically or laterally beyond soft limits) triggers a **truncated** reset of ball to midfield with small random velocity (episode continues unless configured otherwise). Default: OOB ends episode as truncated.

## Reward Terms (units: dimensionless scalars)

| Term | Weight | Description |
|------|--------|-------------|
| `goal_home` | +1.0 | Sparse reward for valid home goal |
| `goal_away` | −1.0 | Penalty if away scores |
| `ball_progress` | 0.01 | Dense: Δ(ball.x) toward +x goal (Task A/B) |
| `ball_track` | 0.0 (off) | Dense: reward for reducing lateral gap between a figure on the controlled rod and the ball |
| `touch` | 0.0 (off) | Small bonus when the controlled (or any home) rod newly contacts the ball |
| `touch_forward` | 0.0 (off) | On touch: `touch_forward * max(0, ball_vx)` — pays for crisp forward shots |
| `oob_penalty` | 0.0 (off) | Subtracted when the ball goes out of bounds |
| `alive` | −0.0001 | Small time penalty |
| `constraint_violation` | 0.0 (info only) | Tracked separately; see constraints |

Primary success signal remains sparse goal reward. Dense terms are optional via env/config (`ball_track`, `touch`, `ball_progress`). One-rod curriculum enables track + touch by default in `configs/ppo_one_rod.yaml`.

## Tasks

| Task ID | Name | Objective |
|---------|------|-----------|
| `A` | progress | Maximize ball progress toward opponent goal |
| `B` | score | Score under standard rules (default) |
| `C` | defend | Prevent scripted attacker from scoring |

## Constraints (rule layer; physics unchanged)

| Constraint ID | Rule | Valid score requires |
|---------------|------|----------------------|
| `none` | Standard play | Any home goal |
| `no_direct` | No direct goal from first touch | ≥1 additional touch or wall rebound after first home touch |
| `require_pass` | Pass before score | Touch sequence includes ≥2 distinct home rods |
| `no_same_rod_spam` | Limit same-rod spam | Not more than `N` consecutive touches by same rod before score (default N=3) |

Constraint satisfaction/violations are logged in `info` and do **not** alter physics. Invalid goals grant no sparse success reward (or optional small penalty via config).

## Reset Modes

Set on the env (`reset_mode` or `spawn=BallSpawnConfig(...)`) or per call via `reset(options={"reset_mode": ...})`. `options["target_rod"]` selects the rod for the targeted modes (`home_forward`, `home_fwd`, `away_mid`, or home index `0..3`).

- **standard / deterministic:** Fixed ball at center `(0, 0, ball_r)`, rods at mid-travel, zero velocities. Seed only affects RNG consumers outside physics init.
- **random:** Ball xy sampled in the central box; small velocity; rod slides jittered within joint limits. This remains the constructor default.
- **rod_targeted:** Ball starts just in front of `target_rod`, with y near one of that rod's figures, and velocity aimed at the figure.
- **curriculum_interception:** Ball is already moving across `target_rod`'s x-line. Speed and the angle off a straight crossing are sampled.

## Seeding and Evaluation Protocol

- Training seeds: `{0, 1, 2}` by default.
- Evaluation seed suite: `{100, 101, 102, 103, 104}` (fixed, versioned with env).
- Reproducibility requires: same `env_version`, MuJoCo model hash, `frame_skip`, and SB3 seed.
- Environment versioning: bump `ENV_VERSION` in `sim/envs/env.py` on any observation/action/reward contract change.

## Domain Randomization (prepared for sim-to-real)

Optional ranges (disabled by default in v1 training):

- Ball mass, table friction, restitution
- Rod armature / damping
- Motor delay (action buffer steps)
- Observation noise (Gaussian on ball and rod sensors)

See `sim/real_interface/` for contracts.
