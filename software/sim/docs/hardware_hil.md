# Hardware Retrofit & HIL Plan

## Sensing options

1. **Overhead camera + CV ball tracking** (recommended first): AprilTag or color blob; rod state from encoders.
2. **Embedded table sensors**: IR beams / capacitive strips — higher complexity.

## Actuation

- One slide + one spin motor (or motor + clutch) per controlled rod.
- Prefer current-limited brushless/stepper with absolute or incremental encoders.
- Mechanical hard stops + software travel limits + e-stop interlock.

## Compute

- External PC runs policy at 100 Hz; MCU does low-level velocity loops.
- Timestamp all observations; reject stale obs per `LatencyBudget`.

## HIL stages

1. Policy + sim observations + sim actuators (baseline).
2. Policy + real observations + sim actuators.
3. Policy + sim observations + real actuators (open-loop safe trajectories).
4. Full closed-loop with conservative speed/torque envelopes.
