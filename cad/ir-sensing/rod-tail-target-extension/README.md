# Rod tail IR target extension (non-powered / human rods), rev 4

![mockup](build/rod_tail_ir_mockup_annotated.png)
![part](build/rod_tail_ir_target_extension.png)

The sensor sits **on the table** (the robot-side cabinet wall). This printed part pushes the disc out past the end of the shaft so it stays in range. Only the 4 human rods use it. The powered rods read their vertical beam coupler instead.

- **Layout:** a Ø20 sleeve on the rod tail carries a **Ø144 × 2.5** disc **132 mm past the rod end**. A GP2Y0A21 on the [tape mount](../gp2y0a21-tape-mount/) sits on the cabinet wall, emitter axis parallel to the rod and **40 mm below it**, and reads the disc's table-facing side.
- **Range:** with the tail out 20 mm at full pull (ASSUMPTION, measure) and the lens 32.5 mm off the wall, D_min = 20 + 132 − 32.5 = **119.5 mm**, above the 110 mm design minimum. D_max = 119.5 + stroke, 490 mm on the 2-bar.
- **Disc size** (Sharp app note, detectable-area figure: spot r = 27 mm at 20–80 cm): emitter offset = sleeve R10 + 27 + 3 clearance = 40, and disc R = 40 + 27 + 5 margin = 72, so **Ø144**. That leaves 5 mm between the def and goalie human discs at 149.2 mm pitch.
- **Fit:** Ø16.1 × 18 mm blind bore, and the rod end bottoms on a 4 mm floor. Bond it with 2-part epoxy. Rev 3's Ø30 hub with M3 set screws is gone, because it forced a Ø154 disc that hit the neighbouring human rod. To remove the part, cut the sleeve off.
- **Extension:** one Ø20 cylinder from the disc to the sleeve end. Print it upright with 4 perimeters.
- **Stiffness and mass** ([`../build/ext_stiffness.py`](../build/ext_stiffness.py), PETG E = 1.7 GPa): about 107 g if solid (disc 52 g, tube 53 g). Static tip sag is 0.04 mm with a 1.5 arcmin tilt. The first bending mode is about 82 Hz.
- **CAD:** volume 84,195 mm³, matching the hand calculation. Bounding box 144 × 152.5 × 144. check_model reports it healthy. All 3 sketches are fully defined, with no fallback.
