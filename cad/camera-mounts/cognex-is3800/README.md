# Cognex In-Sight 3801M camera mount (3030 extrusion)

Holds the team's Cognex In-Sight 3801M (IS3800 series) pointing straight down at the playfield. It bolts under a standard 3030 slot-8 extrusion (Nov 22 frame BOM: M6 T-nuts, M6x16 SHCS).

Built in SolidWorks 2025 SP4 (Student) on Armaan's G15 through the foosbot-cad bridge.

| File | What |
|---|---|
| `cognex_is3800_3030_mount.SLDPRT` | Native part (SW 2025, won't open in older releases) |
| `cognex_is3800_3030_mount.step` | STEP |
| `build/cognex_is3800_3030_mount.png` | Isometric render of the part |
| `build/cognex_is3800_3030_mount_context.png` | Render on a 3030 beam stub with an approximate IS3800 body envelope (not part of the file) |
| `build/SK_M3_holes_fully_defined.png` | Screenshot of the fully defined `SK_M3_holes` sketch |
| `build/SK_M6_holes_fully_defined.png` | Screenshot of the fully defined `SK_M6_holes` sketch |
| `build/cognex_is3800_3030_mount_job.py` | Build script (SolidWorks bridge job) that regenerates the part |

Scripts and images are in the `build/` folder. The part files (SLDPRT, STEP) and this README stay at the top level.

## Geometry
- Plus-shaped plate, 8 mm thick, 110 x 110 mm overall (a 110 x 76 mm body plus a 30 mm broad cross strip). The top surface rests against the beam.
- 4x 6.6 mm (M6 normal-fit) holes at (±47, 0) and (0, ±47) mm. Use whichever pair sits under the beam. The beam can run either direction across the camera, so the image's long axis can align with the table length. All four holes lie outside the camera's 68.9 x 89.8 mm footprint, so the M6 bolts can be driven from below with the camera installed.
- Camera holes: 4x M3 clearance (3.4 mm) on the camera's 38.5 x 58.5 mm bottom-plate layout. Each carries an ISO 4762 counterbore (Ø6.5 x 3.3 mm) on the beam side and a Ø8 x 2 mm standoff boss on the camera side. The bosses hold the plate away from the cooling fins and label and leave an air gap.
- Volume 73,666 mm³, matching the hand calculation. Roughly 199 g in 6061.

## Sketches (all fully defined)
Every sketch is fully defined with design-intent dimensions. The build job checks this and fails if any sketch isn't fully defined. Geometry and volume are unchanged from the first version (73,666 mm³).
- `SK_plate_arm_X`, `SK_plate_arm_Z`: 110 x 76 and 30 x 110 rectangles, each centred on the origin (construction diagonal with its midpoint on the origin).
- `SK_camera_bosses`: 4x Ø8 (the others are equal to it) on the camera's 38.5 x 58.5 M3 pattern. One boss is 19.25 / 29.25 from the origin, and the rest are placed by the 38.5 and 58.5 pitches plus alignment relations.
- `SK_M6_holes`: 4x Ø6.6 (equal), each on an arm centreline (aligned with the origin) and 47 from the centre.
- `SK_M3_counterbores` (Ø6.5, 3.3 deep) and `SK_M3_holes` (Ø3.4 through): the same pattern scheme as the bosses. See `build/SK_M3_holes_fully_defined.png`.

## Hardware
- 2x M6x16 SHCS + 2x M6 T-nuts (frame BOM).
- 4x **M3x10** SHCS into the camera. That provides 3.3 mm of thread in the 4.5 mm deep holes. Cognex's maximum torque is 0.90 N·m.

## Material
6061-T6 plate (waterjet or mill + drill). Cognex specifies the camera to be grounded through its bottom-plate mounting points, and an aluminium plate on the frame achieves that. A PETG print (at minimum 40% infill) also functions, but then run a ground lead from one of the M3 screws to frame ground. The camera can draw up to 48 W with lighting, so keep the boss air gap clear.

## Why IS3801M
`camera-tracking/foosbot_ball_tracking.jobx` (Owen, Nov 9) logs `"CameraType":"IS3801M"`, firmware 26.2.1, 1440 x 1080 acquisition. A Nov 19 Discord note that it "consumes up to 48W" matches the IS3800's 24 V supply.

## Sources
- In-Sight 3800 specs: four M3 threaded attachment holes, 38.5 x 58.5 mm pattern. https://docs.cognex.com/is2d_2410/web/EN/is3800-manual/Content/Topics/specifications/specifications-3800.htm
- In-Sight 3800 Quick Reference Guide: dimensions (68.9 x 89.8 x 49.4 mm smart camera only, 4x M3 4.5 mm deep), grounding note, 0.90 N·m torque. https://docs.cognex.com/isvs_2530/EN/IS3800_Quick_Reference.pdf

## Assumptions / check before cutting
- The lens and cover setup isn't known: C-mount cover, autofocus module, or Torch light. The plate only uses the bottom-plate pattern, so the front-end choice doesn't affect it.
- The hole pattern is assumed to be centred on the 68.9 mm width. The plate is symmetric anyway.
- The image's long axis is assumed to run along the camera's 68.9 mm width. If it doesn't, use the other M6 pair to turn the camera 90° on the beam.
- This assumes standard 3030 slot-8 extrusion. On Studica V-rail, use M3 hammer-head nuts plus washers through the 6.6 mm holes.
- There is no tilt adjustment. The camera points directly down. Set the height with whichever beam it bolts to.
