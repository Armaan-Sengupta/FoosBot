# IR rod-position sensing (Studica IR Range Sensor, 10-80 cm)

One GP2Y0A21 range sensor per rod, on all 8 rods, each reading a flat, round target that moves with the rod. The target is a face perpendicular to the rod, so the reading tracks the rod's linear position and doesn't change with rotation.

**Everything is on the robot side** (Armaan, Discord, Nov 25: keep the electronics on one side so it can be enclosed). The human players' side gets nothing.

| Part | Qty | What it is |
|---|---|---|
| [`m8325s-target-spacer/`](m8325s-target-spacer/) | 4 (powered rods) | Ø170 target disc on a 90 mm torque tube, bolted between the M8325s shell face and the PR #15 coupler |
| [`rod-tail-target-extension/`](rod-tail-target-extension/) | 4 (human rods) | Clamps on the rod **tail** (robot side) and carries a Ø154 disc 132 mm past the rod end. The sensor is on the **cabinet wall**, 45 mm off the rod axis (rev 3) |
| [`gp2y0a21-sensor-mount/`](gp2y0a21-sensor-mount/) | 8 | Standoff plate for the sensor; screws to the robot-side cabinet wall (all 8 rods, rev 3) or to a 3030 face (M6, 64 c-c) |

All parts are PETG prints, grey `#A9ADB2`, built in SolidWorks 2026 SP5.2 through the G15 bridge. Every sketch is fully defined, with no fallback, and every part's volume matches a hand calculation. The job scripts and renders are in each part's `build/` folder.

## The sensor (verified)

Studica's "IR Range Sensor (10 cm to 80 cm)" is the **Sharp GP2Y0A21YK0F**: the Studica product text names it. The studica.ca page itself sits behind a Cloudflare check, so I couldn't download Studica's STEP file. Every dimension below comes from Sharp's datasheet (sheet E4-A00201EN), shown in [`build/gp2y0a21_datasheet_outline.png`](build/gp2y0a21_datasheet_outline.png).

- 2× Ø3.2 mounting holes at **37.0 c-c** on R3.75 tabs (44.5 overall), body 29.5 × 13 × 13.5 deep
- Emitter lens centre is 4.5 mm in from the body edge, and the detector is **20.0 ± 0.1 mm** further along. Both sit on the hole centre line.
- The sensor's range is 10-80 cm. Under about 10 cm the output folds back, so one voltage maps to two distances. The design keeps **≥ 11 cm** at the closest point.
- **Beam footprint (rev 2, after Armaan asked about the cone angle).** The GP2Y0A21 is a triangulation sensor. What matters is the emitter spot on the target, plus anything else the detector can see. Sharp's application note (GP2Y0A/GP2Y0D series, "Example of the detectable area characteristics", [`build/gp2y0a21_appnote_detectable_area.png`](build/gp2y0a21_appnote_detectable_area.png)) shows a reflector edge changing the output out to about **±1.5 cm at 10 cm** and **±2.5-2.7 cm from 20 to 80 cm**. So the sensitive zone isn't a cone from a point. It's a nearly parallel band about 5.4 cm wide. At 80 cm that works out to 2·atan(27/800) ≈ **3.9° full angle**, which fits Armaan's "< 5°". At the 12-50 cm we actually use, though, the same 5.4 cm width is 6-26° in angle, so the angle alone can't shrink the targets. Olimex's GP2Y0A21 sheet quotes a wider "detection area diameter 12 cm @ 80 cm" (8.6°). We never go past 51 cm, and the design uses Sharp's own curve.
  - The model is r = min(27, 3 + 0.12·z) mm around the **emitter axis**: a 6.8° half-angle growth up to 200 mm, then a constant 27 mm. Rev 1 also widened it ±10 mm along the emitter-detector baseline as extra caution. Rev 2 drops that, because the spot is the emitter's light, and adds a 5 mm margin to the target edge (mount tolerance ±3 mm, plus about 2 mm of rod runout and sag).
  - Do a quick bench check before printing all 8: point a sensor at a grey disc at 50 cm and slide a dark card in from the side to confirm the reading holds until the card is within about 27 mm of the beam centre.
- Best practice from Sharp's notes and the datasheet: use a matte target (not a mirror), keep the target's edges out of the footprint, keep direct light off the detector, and calibrate on the real target. Bare PETG grey works. Matte white is slightly better.

## Why not "clamp it past the handle"

The rods barely stick out of the cabinet. Tornado rods are 38.9-48.4 in long against a cabinet about 763 mm wide at the rods. Take off the stroke and the handle insertion, and the rod end comes within about **2-6 cm of the wall at full push**. So a disc next to the handle would get closer to a wall-mounted sensor than the 10 cm minimum. A sensor looking back from outside would sit in the player's hand. Moving the human rods' targets to the **tail** on the robot side, as Armaan asked, puts nobody's hand near them.

**Human rods, rev 3 (Armaan: sensor on the table, extend the print past the shaft).** The sensor goes on the robot-side cabinet wall, like the powered rods. A printed extension clamps on the tail and holds the disc 132 mm past the rod end, so the closest reading is 119.5 mm when the rod is pulled fully toward the handle. The emitter axis sits 45 mm off the rod: the Ø30 clamp hub is between the sensor and the disc, so the offset is hub R15 + 27 spot + 3 clearance. The disc is 45 + 27 + 5 margin = R77, so **Ø154**. History: rev 1 used a coaxial sensor on an outside frame with a Ø90 cap, and rev 2 an off-axis sensor on an outside frame with a Ø114 cap. Armaan rejected both, because the sensor has to be on the table.

On the **powered rods**, a disc clamped on the rod between the wall and the coupler has the same problem: it's too close at full push. So the target goes *outboard* of the coupler instead. The spacer tube puts the disc 100 mm past the rod end. As long as the PR #15 coupler clears the wall (rod end ≥ 50 mm out), the disc is ≥ 117.5 mm from the lens at full push.

A custom handle with a built-in disc would give the same geometry as the tail extension, just on the wrong (human) side. It isn't better here.

## Line-of-sight check

[`build/ir_line_of_sight_check.py`](build/ir_line_of_sight_check.py) produces the table and both plots.

![distance](build/ir_los_distance.png)
![layout](build/ir_los_layout.png)

| Pos | Rod | Side | Target | Stroke | D min | D max | Footprint r | Clear of coupler / hub | Margin on target | mV/mm @ far end | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | gk | powered | spacer disc Ø170 | 220 | 118 | 338 | 27 | 3 | 5 | 1.7 | PASS |
| 2 | def | powered | spacer disc Ø170 | 370 | 143 | 513 | 27 | 3 | 5 | 0.7 | PASS |
| 3 | fwd | human (tail ext.) | tail extension disc Ø154 | 240 | 120 | 360 | 27 | 3 | 5 | 1.4 | PASS |
| 4 | mid | powered | spacer disc Ø170 | 160 | 118 | 278 | 27 | 3 | 5 | 2.5 | PASS |
| 5 | mid | human (tail ext.) | tail extension disc Ø154 | 160 | 120 | 280 | 27 | 3 | 5 | 2.5 | PASS |
| 6 | fwd | powered | spacer disc Ø170 | 240 | 146 | 386 | 27 | 3 | 5 | 1.2 | PASS |
| 7 | def | human (tail ext.) | tail extension disc Ø154 | 370 | 120 | 490 | 27 | 3 | 5 | 0.7 | PASS |
| 8 | gk | human (tail ext.) | tail extension disc Ø154 | 220 | 120 | 340 | 27 | 3 | 5 | 1.6 | PASS |

Distances are in mm. "Clear of coupler / hub" is the radial gap between the footprint and the coupler flange or tube (powered) or the clamp hub (human). "Margin on target" is how far inside the target's edge the whole footprint stays, at the far end of travel.

- **Range: all 8 pass.** The closest distance is 118 mm and the farthest is 513 mm (2-bar). Resolution is lowest on the 2-bars at the far end, about 0.7 mV/mm, or roughly 1.2 mm per count on a 12-bit 3.3 V ADC.
- **Rotation:** both targets are axisymmetric, so the reading doesn't depend on rod angle. Runout from a tilted print or clamp shows up as a small ripple: 1° of tilt gives about ±0.9 mm at the 53 mm beam offset (±0.8 mm at 45 mm).
- **Blockage:** on the powered rods, the emitter axis runs 53 mm below the rod axis. Its footprint clears the coupler flange and tube (R23) by 3 mm and stays 5 mm inside the disc edge. The bumper (Ø59) sits behind the lens plane. On the human rods, the emitter axis is 45 mm off the rod. The footprint clears the Ø30 clamp hub by 3 mm and stays 5 mm inside the Ø154 disc edge.
- **❌ Neighbours clash: every adjacent pair overlaps.** The rods are 149.2 mm apart, and the targets on neighbouring rods sweep the same axial band (118-513 mm from the wall). So two targets clear only if their radii add up to less than 149.2. With the app note's 27 mm spot: powered R85 + human R77 overlap by **13 mm** (5 pairs), goalie/2-bar powered R85 + R85 by **21 mm**, and human/human R77 + R77 by **5 mm**. Rev 2's coaxial-ish Ø114 caps on an outside frame cleared, but the wall-mounted sensor needs the beam to pass outside the clamp hub, and that pushes the disc out to Ø154. Every target radius is about 2 × spot radius + the hub or coupler radius + margins, so **the spot size is the whole problem**.
  - **What would fix it:** if the real spot radius (where the reading starts to change) is **≤ 21 mm**, the discs shrink to **Ø130 (human) and Ø146 (powered)**, and every pair clears, goalie/2-bar included. The app note's plateau edges sit at about ±2.0-2.3 cm at 30-80 cm, so this is plausible but not proven. **Bench-test one sensor before printing more:** grey target at 30 cm and 50 cm, slide a card in from the side, and note where the reading starts to move.
  - If the bench test shows ~27 mm, the fallback is a **non-rotating flag** instead of a disc. For powered rods, that's a flag on the linear carriage. For human rods, it's a flag on a bearing collar running on a small guide rail. A flag only has to be about 60 mm wide, so neighbours clear easily.
- **Nesting by axial stagger (checked, not adopted):**  Script: [`build/ir_nest_stagger_check.py`](build/ir_nest_stagger_check.py).

  best stagger: farthest reading 740 mm (sensor limit 800)
  | Rod | Stroke | Band now (mm) | Staggered band (mm) | Extra extension (mm) | mV/mm at far end |
  |---|---|---|---|---|---|
  | gkP | 220 | 118-338 | 118-338 | 0 | 1.65 |
  | defP | 370 | 143-513 | 370-740 | 227 | 0.31 |
  | fwdH | 240 | 120-360 | 120-360 | 0 | 1.44 |
  | midP | 160 | 118-278 | 370-530 | 252 | 0.63 |
  | midH | 160 | 120-280 | 120-280 | 0 | 2.48 |
  | fwdP | 240 | 146-386 | 500-740 | 354 | 0.31 |
  | defH | 370 | 120-490 | 120-490 | 0 | 0.74 |
  | gkH | 220 | 120-340 | 500-720 | 380 | 0.33 |
- **Sensor plates vs neighbours:** each plate (80 × 26, 45 or 53 mm below its own rod) is on the wall, inside the 118 mm closest-approach distance of every disc, so no disc can reach a plate.
- **Cantilever:** the extension sags 0.04 mm at the tip (1.6 arcmin, so 0.02 mm of reading error), and its first bending mode is about 80 Hz. See [`build/ext_stiffness.py`](build/ext_stiffness.py) and the part README.

## Measure before printing (all are assumptions in the check)

1. **Tail stick-out with the rod pulled fully toward the handle**, dome cap off. The extension clamp needs ≥ 20 mm of bare rod, and the 132 mm extension assumes exactly 20 mm. If you measure more, the disc sits further out and the range grows by the same amount. If you measure less, tell me and I'll lengthen it.
2. **Rod end to wall with the rod pushed fully in**, on our side. It must be ≥ 50 mm for the PR #15 coupler anyway, and that guarantees ≥ 117.5 mm here.
3. **Stroke of each rod**. The check uses the sim values (gk 220, 2-bar 370, 5-bar 160, 3-bar 240). The T-3000 3-man goalie and 5-bar strokes are probably shorter, which only helps.
4. **Rod pitch**. The check uses 149.2 mm (T-3000).
5. Wall bolts or hardware where the sensor plates sit: 53 mm below each powered rod and 45 mm below each human rod.
