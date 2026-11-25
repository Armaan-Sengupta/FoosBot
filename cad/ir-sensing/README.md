# IR rod-position sensing (Studica IR Range Sensor, 10-80 cm)

One GP2Y0A21 range sensor per rod, on all 8 rods, each reading a flat, round target that moves with the rod. The target is a face perpendicular to the rod, so the reading tracks the rod's linear position and doesn't change with rotation.

**Everything is on the robot side** (Armaan, Discord, Nov 25: keep the electronics on one side so it can be enclosed). The human players' side gets nothing.

| Part | Qty | What it is |
|---|---|---|
| [`m8325s-target-spacer/`](m8325s-target-spacer/) | 4 (powered rods) | Ø170 target disc on a 90 mm torque tube, bolted between the M8325s shell face and the PR #15 coupler |
| [`rod-tail-target-cap/`](rod-tail-target-cap/) | 4 (human rods) | Ø114 target cap that replaces the dome end cap on the rod **tail** (the end that comes out on the robot side). The sensor sits 25 mm **below** the rod axis, not coaxial |
| [`gp2y0a21-sensor-mount/`](gp2y0a21-sensor-mount/) | 8 | Standoff plate for the sensor; screws to the cabinet wall or to a 3030 face (M6, 64 c-c) |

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

The rods barely stick out of the cabinet. Tornado rods are 38.9-48.4 in long against a cabinet about 763 mm wide at the rods. Take off the stroke and the handle insertion, and the rod end comes within about **2-6 cm of the wall at full push**. So a disc next to the handle would get closer to a wall-mounted sensor than the 10 cm minimum. A sensor looking back from outside would sit in the player's hand. Moving the human rods' targets to the **tail** on the robot side, as Armaan asked, fixes both problems: nobody's hand is there, and the sensor can sit as far out as it needs to.

**Human-rod sensor is offset, not coaxial (rev 2, Armaan: "coaxial to the rod wouldn't work").** The sensor's emitter axis runs parallel to the rod, **25 mm below it**, and reads an annulus of the tail cap's face. With that offset, the top edge of the mount plate sits 12 mm below the rod axis, 4 mm under the rod surface, so the rod's line is clear and the sensor stays out of the rod's path. The cap radius is 25 + 27 (spot) + 5 (margin) = 57 → **Ø114**. Moving the sensor further off-axis would make the cap bigger and squeeze the gap to the neighbouring powered discs. Rev 1 used a coaxial sensor with a Ø90 cap.

On the **powered rods**, a disc clamped on the rod between the wall and the coupler has the same problem: it's too close at full push. So the target goes *outboard* of the coupler instead. The spacer tube puts the disc 100 mm past the rod end. As long as the PR #15 coupler clears the wall (rod end ≥ 50 mm out), the disc is ≥ 117.5 mm from the lens at full push.

A custom handle with a built-in disc would give the same geometry as the tail cap, just on the wrong (human) side. It isn't better here.

## Line-of-sight check

[`build/ir_line_of_sight_check.py`](build/ir_line_of_sight_check.py) produces the table and both plots.

![distance](build/ir_los_distance.png)
![layout](build/ir_los_layout.png)

| Pos | Rod | Side | Target | Stroke | D min | D max | Footprint r | Clear of coupler | Margin on target | mV/mm @ far end | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | gk | powered | spacer disc Ø170 | 220 | 118 | 338 | 27 | 3 | 5 | 1.7 | PASS |
| 2 | def | powered | spacer disc Ø170 | 370 | 143 | 513 | 27 | 3 | 5 | 0.7 | PASS |
| 3 | fwd | human (tail) | tail cap Ø114 | 240 | 120 | 360 | 27 | - | 5 | 1.4 | PASS |
| 4 | mid | powered | spacer disc Ø170 | 160 | 118 | 278 | 27 | 3 | 5 | 2.5 | PASS |
| 5 | mid | human (tail) | tail cap Ø114 | 160 | 120 | 280 | 27 | - | 5 | 2.5 | PASS |
| 6 | fwd | powered | spacer disc Ø170 | 240 | 146 | 386 | 27 | 3 | 5 | 1.2 | PASS |
| 7 | def | human (tail) | tail cap Ø114 | 370 | 120 | 490 | 27 | - | 5 | 0.7 | PASS |
| 8 | gk | human (tail) | tail cap Ø114 | 220 | 120 | 340 | 27 | - | 5 | 1.6 | PASS |

Distances are in mm. "Clear of coupler" is the radial gap between the footprint and the coupler flange or tube. "Margin on target" is how far inside the target's edge the whole footprint stays, at the far end of travel.

- **Range: all 8 pass.** The closest distance is 118 mm and the farthest is 513 mm (2-bar). Resolution is lowest on the 2-bars at the far end, about 0.7 mV/mm, or roughly 1.2 mm per count on a 12-bit 3.3 V ADC.
- **Rotation:** both targets are axisymmetric, so the reading doesn't depend on rod angle. Runout from a tilted print or clamp shows up as a small ripple: 1° of tilt gives about ±0.9 mm at the 53 mm beam offset.
- **Blockage:** on the powered rods, the emitter axis runs 53 mm below the rod axis. Its footprint clears the coupler flange and tube (R23) by 3 mm and stays 5 mm inside the disc edge. The bumper (Ø59) sits behind the lens plane. On the human rods, the cap is the rod's outermost point, so nothing sits between the sensor and the cap. The beam, 25 mm below the rod, lands on the cap's face annulus, 5 mm inside its edge.
- **Neighbours:** the human tail cap (R57) clears the adjacent powered disc (R85) by 7 mm and the powered motor (R46) by 46 mm. Each sensor plate (80 × 26, centred 25 or 53 mm below its own rod) stays at least 14 mm outside the neighbouring rod's target radius. The powered beams point down and stay within ±27 mm of their emitter axis.
- **❌ One clash: goalie and 2-bar powered discs.** On a Tornado table, our goalie and 2-bar rods are next to each other, 149.2 mm apart, so two Ø170 discs still overlap by 21 mm. Shrinking the disc can't fix this: the disc radius is set by the coupler (R23) plus the 27 mm spot plus margins, so no disc under about Ø170 works with the PR #15 coupler. The discs would need to be Ø149 or smaller to clear when they pass the same plane. The other two powered rods (5-bar and 3-bar) have human tails as neighbours and are fine. Fix for those two: make their targets **non-rotating flags on the linear-actuator carriage**. A flag only needs to cover the area under the rod (±40 mm wide), so the pair clears easily. As a bonus, the rods carry no extra spin inertia. That has to wait for the carriage design. Until then, print discs for the 5-bar and 3-bar only.

## Measure before printing (all are assumptions in the check)

1. **Tail stick-out with the rod pulled fully toward the handle**, dome cap off. The tail cap needs ≥ 22 mm of bare rod. Also measure the stick-out at full push, which sets where the tail sensors go.
2. **Rod end to wall with the rod pushed fully in**, on our side. It must be ≥ 50 mm for the PR #15 coupler anyway, and that guarantees ≥ 117.5 mm here.
3. **Stroke of each rod**. The check uses the sim values (gk 220, 2-bar 370, 5-bar 160, 3-bar 240). The T-3000 3-man goalie and 5-bar strokes are probably shorter, which only helps.
4. **Rod pitch**. The check uses 149.2 mm (T-3000).
5. Wall bolts or hardware under each powered rod, where the sensor plate sits 53 mm below the rod centre.
