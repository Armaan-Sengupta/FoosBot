# Rod tail IR target extension (non-powered / human rods), rev 3

![mockup](build/rod_tail_ir_mockup_annotated.png)
![part](build/rod_tail_ir_target_extension.png)

Rev 3 follows Armaan's Discord message on Nov 25: the sensor goes **on the table** (the robot-side cabinet wall), not on an outside frame, and the printed part pushes the disc out past the end of the shaft so it stays in range. This part replaces the rev 1/2 tail cap.

- **Layout:** the part clamps on the rod tail and carries a **Ø154 × 2.5** disc **132 mm past the rod end**. The sensor reads the disc's table-facing side. A GP2Y0A21 on the [universal mount](../gp2y0a21-sensor-mount/) screws to the cabinet wall with its emitter axis parallel to the rod and **45 mm off it**. That's the same arrangement as the powered rods (53 mm there), and nothing is coaxial.
- **Range:** with the tail out 20 mm at full pull (ASSUMPTION, measure) and the lens 32.5 mm off the wall, D_min = 20 + 132 − 32.5 = **119.5 mm**. That's above the 110 mm design minimum; the sensor is non-monotonic below 100 mm. D_max = 119.5 + stroke, 490 mm on the 2-bar.
- **Disc size** (Sharp app note, detectable-area figure: spot r = 27 mm at 20–80 cm): emitter offset = hub R15 + 27 + 3 clearance = 45, and disc R = 45 + 27 + 5 margin = 77, so **Ø154**. The Ø30 clamp hub is the biggest thing between the sensor and the disc, so it sets the offset.
- **Clamp:** a Ø30 hub with a Ø16.1 × 18 mm blind bore. The rod end bottoms on a 4 mm floor. 2× M3 cup-point set screws go in heat-set inserts, 90° apart, 9 mm from the floor. It needs at least 20 mm of bare tail at full pull.
- **Extension:** solid Ø20 tube, 128 mm free. Print it upright with 3–4 perimeters.
- **Stiffness and mass** ([`../build/ext_stiffness.py`](../build/ext_stiffness.py), PETG E = 1.7 GPa): about 125 g if solid (disc 59 g, tube 51 g), and roughly 60–70 g at 25% infill. Static sag at the tip is 0.04 mm with a 1.6 arcmin tilt. The axial reading error from that tilt at the 45 mm beam radius is 0.02 mm. The first bending mode is about 80 Hz. The disc adds 1.75e-4 kg·m² of spin inertia to a human rod.
- **CAD:** volume 98,500 mm³, matching the hand calculation. Bounding box 154 × 152.5 × 154. check_model reports it healthy. All 6 sketches are fully defined, with no fallback.
