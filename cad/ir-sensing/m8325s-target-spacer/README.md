# M8325s IR target spacer (powered rods)

![render](build/m8325s_ir_target_spacer.png)
![context](build/m8325s_ir_target_spacer_context.png)

This part sits between the ODrive M8325s shell face and the [PR #15 rod coupler](https://github.com/Armaan-Sengupta/FoosBot/pull/15). The spacer's sensor-facing side is a Ø170 × 2.5 disc (Ø176 in rev 1). A GP2Y0A21 on the robot-side cabinet wall, with its emitter 53 mm below the rod centre, reads that disc. The 90 mm tube puts the disc 100 mm past the rod end, so the disc stays at least 117.5 mm from the sensor lens even at full push. For the check, see [../README.md](../README.md).

- **Motor end:** 4× M3 clearance holes on Ø31, with Ø7 driver channels down to a 6 mm floor (use M3 × 12 SHCS), plus a Ø3.3 × 7 pocket for the motor's 3 × 6 pin. Torque goes through the shell face, as ODrive specifies.
- **Coupler end:** 4× M3 heat-set inserts (Ø4.0 × 6) on Ø31, rotated 45° from the motor bolts. A centre Ø2.95 × 8 hole takes a pressed 3 × 14 dowel, which fits the coupler's pin pocket. Bolt the coupler on rotated 45°.
- **Mass and size:** volume 192,447 mm³, matching the hand calculation. That's about 245 g at 100% PETG; print the tube at about 30% infill. Bounding box is 170 × 92.5 × 170. check_model reports it healthy. All 7 sketches are fully defined, with no fallback.
- **Spin inertia:** the disc adds about 3.0e-4 kg·m², roughly 24% of our 1.2e-3 rod estimate. That cost, plus the clash between the goalie and 2-bar discs, is why the long-term plan is a non-rotating flag on the linear carriage.
- **Motor position:** the motor sits 92.5 mm farther out than it does with the coupler alone, so plan the linear actuator envelope for that.
