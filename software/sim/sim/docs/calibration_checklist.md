# Foosball Table Calibration Checklist

Use this checklist when the physical table is available. Each measured real value should be mapped into the MuJoCo model / domain randomization ranges.

## Mechanical

| Real measurement | Sim field | How to measure | Status |
|------------------|-----------|----------------|--------|
| Ball mass (kg) | `body_mass[ball]` | Scale | |
| Ball diameter (m) | `geom_size[ball_geom]` | Calipers | |
| Table length / width (m) | wall/floor geom sizes | Tape measure | |
| Goal opening width/height | `site size goal_*` | Tape measure | |
| Rod slide travel limits | `jnt_range[*_slide]` | End-stop travel | |
| Figure spacing on rods | player geom `fromto` y offsets | Ruler | |

## Contact / Dynamics

| Real measurement | Sim field | How to measure | Status |
|------------------|-----------|----------------|--------|
| Surface friction | `PhysicsConfig.floor_friction` → `geom_friction[floor]` | Slide tests / video tracking | |
| Ball bounce restitution | `PhysicsConfig.floor_restitution` / `wall_restitution` (direct `solref`) | Drop tests | |
| Rod damping (slide/spin) | `jnt_damping` | Free decay after impulse | |
| Player-ball friction | `PhysicsConfig.player_friction` | Strike tests | |

## Actuation

| Real measurement | Sim field / software | How to measure | Status |
|------------------|----------------------|----------------|--------|
| Max slide speed | `v_slide_max` / actuator `ctrlrange` | Open-loop step response | |
| Max spin speed | `w_spin_max` | Tachometer / encoder | |
| Torque limits | actuator `forcerange` | Stall current × Kt | |
| Command-to-motion delay | `DelayedActionBuffer.delay_steps` | Timestamped step tests | |
| Backlash / deadzone | future actuator model | Direction reverse tests | |

## Sensing

| Real measurement | Sim field / software | How to measure | Status |
|------------------|----------------------|----------------|--------|
| Ball tracking noise σ | `ball_pos_noise_std` | Static ball RMS | |
| Ball velocity noise σ | `ball_vel_noise_std` | Optical flow vs encoder table | |
| Rod encoder resolution | obs quantization | Datasheet | |
| Camera / estimator latency | `LatencyBudget.max_obs_age_ms` | LED blink sync | |
| Dropped frame rate | `dropped_frame_policy` | Stress logging | |

## Safety / HIL Gates

1. Open-loop rod motion within software travel limits.
2. E-stop stops all rods within budgeted time.
3. Closed-loop ball tracking with actuators disabled.
4. Low-speed policy rollout with human override.
5. Full gameplay with torque/speed envelopes.

## Software contracts

- `RobotActuatorAPI` — `sim/real_interface/__init__.py`
- `TableStateEstimatorAPI` — same module
- Latency budget defaults: 100 Hz control, 20 ms max obs age, 8 ms action deadline
