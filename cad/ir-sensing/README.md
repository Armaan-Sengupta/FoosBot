# IR rod-position sensing (Studica IR Range Sensor, 10-80 cm)

One GP2Y0A21 range sensor per rod, on all 8 rods. Each sensor reads a flat face perpendicular to the rod that moves with it, so the reading tracks the rod's linear position and doesn't change with rotation.

**Everything is on the robot side** (Armaan, Discord, Nov 25: keep the electronics on one side so it can be enclosed). The human players' side gets nothing.

**Rev 4 (Nov 25):**
- **Powered rods** no longer carry a disc. Their sensor reads the **vertical beam coupler**, the non-rotating plate that ties the rod to the belt carriage (Nov 24 sketch). It translates with the rod and never spins, so it's already a target.
- **Human rods** keep a disc, on a slimmer bonded extension.
- **All 8 sensors** screw straight to the cabinet wall by their own mounting tabs. No printed mount.

| Part | Qty | What it is |
|---|---|---|
| [`rod-tail-target-extension/`](rod-tail-target-extension/) | 4 (human rods) | Ø20 sleeve bonded on the rod **tail**, carrying a **Ø144** disc 132 mm past the rod end. The sensor is on the cabinet wall, 40 mm below the rod axis |

All parts are PETG prints, grey `#A9ADB2`, built in SolidWorks 2026 SP5.2 through the G15 bridge. Every sketch is fully defined, with no fallback, and every part's volume matches a hand calculation. The job scripts and renders are in each part's `build/` folder.

## The sensor (verified)

Studica's "IR Range Sensor (10 cm to 80 cm)" is the **Sharp GP2Y0A21YK0F**: the Studica product text names it. The studica.ca page itself sits behind a Cloudflare check, so I couldn't download Studica's STEP file. Every dimension below comes from Sharp's datasheet (sheet E4-A00201EN), shown in [`build/gp2y0a21_datasheet_outline.png`](build/gp2y0a21_datasheet_outline.png).

- 2× Ø3.2 mounting holes at **37.0 c-c** on R3.75 tabs (44.5 overall), tabs 1.5 thick, body 29.5 × 13 × 13.5 deep
- Emitter lens centre is 4.5 mm in from the body edge, and the detector is **20.0 ± 0.1 mm** further along. Both sit on the hole centre line.
- The sensor's range is 10-80 cm. Under about 10 cm the output folds back, so one voltage maps to two distances. The design keeps **≥ 11 cm** at the closest point.
- **Beam footprint (rev 2, after Armaan asked about the cone angle).** The GP2Y0A21 is a triangulation sensor. What matters is the emitter spot on the target, plus anything else the detector can see. Sharp's application note (GP2Y0A/GP2Y0D series, "Example of the detectable area characteristics", [`build/gp2y0a21_appnote_detectable_area.png`](build/gp2y0a21_appnote_detectable_area.png)) shows a reflector edge changing the output out to about **±1.5 cm at 10 cm** and **±2.5-2.7 cm from 20 to 80 cm**. So the sensitive zone isn't a cone from a point. It's a nearly parallel band about 5.4 cm wide. At 80 cm that works out to 2·atan(27/800) ≈ **3.9° full angle**, which fits Armaan's "< 5°". At the 12-50 cm we actually use, though, the same 5.4 cm width is 6-26° in angle, so the angle alone can't shrink the targets. Olimex's GP2Y0A21 sheet quotes a wider "detection area diameter 12 cm @ 80 cm" (8.6°). We never go past 51 cm, and the design uses Sharp's own curve.
  - The model is r = min(27, 3 + 0.12·z) mm around the **emitter axis**: a 6.8° half-angle growth up to 200 mm, then a constant 27 mm. Rev 1 also widened it ±10 mm along the emitter-detector baseline as extra caution. Rev 2 drops that, because the spot is the emitter's light, and adds a 5 mm margin to the target edge (mount tolerance ±3 mm, plus about 2 mm of rod runout and sag).
  - Do a quick bench check before printing all 8: point a sensor at a grey disc at 50 cm and slide a dark card in from the side to confirm the reading holds until the card is within about 27 mm of the beam centre.
- Best practice from Sharp's notes and the datasheet: use a matte target (not a mirror), keep the target's edges out of the footprint, keep direct light off the detector, and calibrate on the real target. Bare PETG grey works. Matte white is slightly better.

## Mounting: no printed part

The sensor already has what it needs (datasheet E4-A00201EN outline): two Ø3.2 holes at 37.0 c-c on 1.5 mm tabs. The tabs sit flush with the back face, and the lenses face straight out of it, 13.5 mm proud. The JST S3B-PH connector stays inside that depth and opens sideways, so the back can sit flat on the wall. Pololu's flat brackets for this sensor mount it the same way, with M3 × 5 screws and nuts. On the robot-side cabinet wall, which is perpendicular to the rods, the beam runs parallel to the rod.

- **Fasteners:** 2× #4 or M3 pan-head wood screws, about 12 mm long, into Ø2 pilot holes. A VHB pad on the back works too.
- **Orientation:** hole line horizontal, emitter on the rod's vertical centreline, connector facing down so the cable runs down the wall.
- **Drill spec:** tab-hole centres on the wall face, relative to the rod axis. x is along the table, positive toward the detector side; y is up. Keep the detector on the same side on all 8.

| Rod | Emitter below rod axis | Hole 1 (emitter side) x, y | Hole 2 x, y |
|---|---|---|---|
| gkP | 38 | -8.25, -38 | +28.75, -38 |
| defP | 38 | -8.25, -38 | +28.75, -38 |
| fwdH | 40 | -8.25, -40 | +28.75, -40 |
| midP | 38 | -8.25, -38 | +28.75, -38 |
| midH | 40 | -8.25, -40 | +28.75, -40 |
| fwdP | 38 | -8.25, -38 | +28.75, -38 |
| defH | 40 | -8.25, -40 | +28.75, -40 |
| gkH | 40 | -8.25, -40 | +28.75, -40 |

Mark from the rod centre with a square, and keep the holes within ±1 mm. The 5 mm target margin covers mounting tolerance.

## Powered rods: reading the vertical beam coupler

There is no CAD for the vertical coupler yet, so the check treats it as an **assumption** and states what it has to provide:

- **A flat, matte patch at least 64 × 64 mm** on its table-facing side, centred 38 mm below the rod axis (spot r27 + 5 mm margin each way). The emitter sits 38 mm below the rod: rod R8 + 27 spot + 3 clearance, so the beam passes under the rod where it goes through the plate. The patch has to be square to the rod within about 1°.
- **≥ 123.5 mm from the wall at its closest** (rod pushed fully in), which puts it ≥ 110 mm from the lens. Range is then 110 to 110 + stroke: 480 mm on the 2-bar.
- **A clear corridor** of radius 30 mm around the beam from the wall to the plate, over the whole stroke. The belt, rail and carriage must stay below about 68 mm under the rod axis, or the sensor moves to the side.
- If the coupler sits closer than that, the sensor needs a fixed surface further back, or it can look back at the plate's outboard side from a fixed surface beyond it.

## Human rods: tail extension

A printed extension bonds on the tail and holds a disc 132 mm past the rod end, so the closest reading is 138.5 mm with the rod pulled fully toward the handle. With the sensor flat on the wall instead of on a standoff, that's 28.5 mm above the 110 mm minimum, so once the tail stick-out is measured the extension can come down by up to about 19 mm. Rev 4 drops the Ø30 set-screw hub for a **Ø20 sleeve bonded with 2-part epoxy**. The beam then only has to clear R10, so the emitter axis moves to 10 + 27 + 3 = **40 mm** and the disc to 40 + 27 + 5 = R72, **Ø144** (was Ø154). That shrink is what lets the only human/human neighbours, def and goalie, clear each other.

## Line-of-sight check

[`build/ir_line_of_sight_check.py`](build/ir_line_of_sight_check.py) produces the table and both plots.

![distance](build/ir_los_distance.png)
![layout](build/ir_los_layout.png)

| Pos | Rod | Side | Target | Stroke | D min | D max | Footprint r | Clear of rod / sleeve | Margin on target | mV/mm @ far end | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | gk | powered | vertical coupler strip, 64x64 patch (ASSUMED) | 220 | 110 | 330 | 27 | 3 | 5 | 1.7 | PASS |
| 2 | def | powered | vertical coupler strip, 64x64 patch (ASSUMED) | 370 | 110 | 480 | 27 | 3 | 5 | 0.8 | PASS |
| 3 | fwd | human | tail extension disc dia 144 | 240 | 138 | 378 | 27 | 3 | 5 | 1.3 | PASS |
| 4 | mid | powered | vertical coupler strip, 64x64 patch (ASSUMED) | 160 | 110 | 270 | 27 | 3 | 5 | 2.7 | PASS |
| 5 | mid | human | tail extension disc dia 144 | 160 | 138 | 298 | 27 | 3 | 5 | 2.2 | PASS |
| 6 | fwd | powered | vertical coupler strip, 64x64 patch (ASSUMED) | 240 | 110 | 350 | 27 | 3 | 5 | 1.5 | PASS |
| 7 | def | human | tail extension disc dia 144 | 370 | 138 | 508 | 27 | 3 | 5 | 0.7 | PASS |
| 8 | gk | human | tail extension disc dia 144 | 220 | 138 | 358 | 27 | 3 | 5 | 1.5 | PASS |

| Neighbours (149.2 mm apart) | Gap between robot-side envelopes, mm (human disc R72, powered motor R46) | OK |
|---|---|---|
| gkP-defP | 57 | yes |
| defP-fwdH | 31 | yes |
| fwdH-midP | 31 | yes |
| midP-midH | 31 | yes |
| midH-fwdP | 31 | yes |
| fwdP-defH | 31 | yes |
| defH-gkH | 5 | yes |

Distances are in mm. "Clear of rod / sleeve" is the radial gap between the beam footprint and the rod (powered) or the bonded sleeve (human). "Margin on target" is how far inside the target's edge the footprint stays at the far end of travel.

- **Range: all 8 pass.** The closest reading is 110 mm and the farthest 508 mm (human 2-bar). Resolution is lowest at the far end of the 2-bars, about 0.7 mV/mm, or roughly 1.2 mm per count on a 12-bit 3.3 V ADC.
- **Neighbours: all clear.** Only human rods carry a swept disc now. defH–gkH (positions 7–8) is the one disc/disc pair: 149.2 − 2 × 72 = **5 mm**. Every other human disc has a powered neighbour: 149.2 − 72 − 46 (M8325s) = **31 mm**. A 70 mm wide coupler plate would leave 42 mm. Beams clear their neighbours by more than 50 mm.
- **Rotation:** the human disc is axisymmetric. 1° of print or bond tilt gives about ±0.7 mm of ripple at the 40 mm beam radius. The powered coupler doesn't rotate.
- **Cantilever:** the extension sags 0.04 mm at the tip (1.5 arcmin) and its first bending mode is about 82 Hz. See [`build/ext_stiffness.py`](build/ext_stiffness.py).
- The axial-stagger study ([`build/ir_nest_stagger_check.py`](build/ir_nest_stagger_check.py)) was for rev 3's powered discs. Rev 4 doesn't need it.

## Measure before printing (all are assumptions in the check)

1. **Tail stick-out with the rod pulled fully toward the handle**, dome cap off. The sleeve needs ≥ 18 mm of bare rod, and the 132 mm extension assumes 20 mm.
2. **Vertical coupler geometry once it's designed:** the 64 × 64 patch, ≥ 123.5 mm from the wall at full push, and the beam corridor 38 mm under the rod clear of belt and rail.
3. **Stroke of each rod**. The check uses the sim values (gk 220, 2-bar 370, 5-bar 160, 3-bar 240).
4. **Rod pitch**. The check uses 149.2 mm (T-3000). The def/goalie human discs have 5 mm between them, so a pitch under about 149 mm needs a recheck.
5. **Bearing flange / end cap on the outside of the wall** (photo estimate Ø59). The sensor body's top edge is 31.5 mm below a powered rod's axis (33.5 on a human rod), so the flange has to be under about Ø60 or the sensor moves down.
