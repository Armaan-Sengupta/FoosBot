# Rod tail IR target cap (non-powered / human rods)

![render](build/rod_tail_ir_target_cap.png)
![context](build/rod_tail_ir_target_cap_context.png)

This cap replaces the dome end cap on the **tail** of each human rod, the end that sticks out on our side. Its outer face is a flat Ø114 × 4 disc (Ø90 in rev 1), and the rod end bottoms against the back of it. A GP2Y0A21 on the robot-side 3030 frame faces the table with its emitter axis parallel to the rod and **25 mm below it**, not coaxial. It reads an annulus of the cap face, and the mount plate stays clear of the rod's line. Ø114 = 2 × (25 offset + 27 Sharp spot radius + 5 margin). When installing, set the sensor so the cap is about **120 mm** from the lens at its closest, which is when the human pushes the rod fully in. The farthest it gets is then 120 mm plus the stroke (at most 490 mm on the 2-bar).

- **Hub:** Ø30 × 22, with a Ø16.1 bore for the 5/8" rod (Armaan measured 15.85).
- **Clamp:** 2× M3 set screws in heat-set inserts (Ø4.0 holes), 90° apart, 15 mm from the face. Use cup-point screws.
- **Mass and size:** volume 51,762 mm³, matching the hand calculation, about 66 g in PETG. Bounding box 114 × 26 × 114. check_model reports it healthy. All 5 sketches are fully defined, with no fallback.
- **Needs:** at least 22 mm of bare tail with the rod pulled fully toward the handle. Measure this before printing.
