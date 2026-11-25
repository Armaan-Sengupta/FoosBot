# Table-side 3030 upright bracket

L bracket that holds a 3030 slot-8 frame upright flat against the foosball table's side wall. It clamps under the two existing big hex bolts and replaces their ~26 mm washers. The extrusion sits on the **left** of the big-bolt column, between it and the edge bolts, away from the rod.

One design covers both builds: print it in PETG/PLA for the first assembly, and later have Protocase CNC it in 6061. It's 2.5D only, with min wall 5 mm, an R3 inside corner and no undercuts. Modelled as 6061.

Built in SolidWorks 2026 SP5.2 on the G15 through the foosbot-cad bridge, as a new-part job.

| File | What |
|---|---|
| `table_side_3030_bracket.SLDPRT` | Native part (SW 2026, won't open in 2025) |
| `table_side_3030_bracket.step` | STEP for Protocase / other CAD |
| `table_side_3030_bracket.STL` | STL for printing |
| `build/table_side_3030_bracket.png` | Isometric render, aluminium grey, transparent background |
| `build/table_side_3030_bracket_context.png`, `_context_front.png` | Bracket with envelopes for a 3030 stub, big bolt heads, edge bolt and rod + bumper. The envelopes aren't in the part, and their positions are photo estimates |
| `build/table_side_3030_bracket_{front,top,right}.png` | Standard views |
| `build/SK_L_profile_fully_defined.png`, `build/SK_bolt_slot_webs_fully_defined.png` | Fully defined sketch screenshots |
| `build/table_side_3030_bracket_job.py` | Bridge job that regenerates the part (checks volume vs hand calc) |

## Frame
Origin is the centre of the lower big bolt on the wall surface. +X points toward the rod (right), +Y up, and +Z out of the wall.

## Geometry
- 30 x 122 x 30 mm overall. Volume 34,416 mm³, matching the hand calc. 92.9 g in 6061, about 40 g in PETG at typical infill.
- Base plate: 6 mm thick, sits under the bolt heads. Runs from 13 mm right of the bolt centres to the flange.
- 2x bolt slots: 10.5 mm wide with 3 mm vertical travel, at 90 mm c-c, so they fit 87–93 mm c-c. Sized for the table's 3/8"-16 ASTM A307 bolts: Armaan measured about 9.5 mm, and the heads are marked "307A SBY". 10.5 mm sits between the 10.3 mm close-fit and 10.7 mm normal-fit clearance. The slot wall to the right edge is 7.75 mm.
- Flange: 5 mm thick and 30 mm deep, so it's flush with the extrusion's front face. Inner face is 12 mm left of the bolt centres. The R3 fillet ends 9 mm from the bolt centre, so it clears a 9/16" head corner (8.25 mm).
- Extrusion: flat on the wall from X = -17 to -47 mm.
- 2x M6 slots through the flange: 6.6 wide, 10 mm travel, centred at Y = 30 and 60 mm and 15 mm off the wall (on the 3030 side T-slot). They sit between the big bolt heads, so the M6 screw heads don't hit them.

## Clearances (photo estimates)
- Extrusion to the edge-bolt washer: about 4 mm. That washer's edge is about 51 mm left of the big-bolt centre, measured in Armaan's p6 photo with the ruler in the same plane.
- Extrusion to the rod bumper: about 80 mm. Rod centre is about 92–120 mm right of the bolt column and about 150 mm above the upper big bolt, and the bumper is about 59 mm across.
- Extrusion to the top fastener cluster (bolt + insert about 11–15 mm right of the column): about 18 mm.
- Right side was rejected because a right-hand upright would run over that top fastener cluster and end up closer to the rod.

## Dimensions that are photo estimates (caliper before CNC)
Big bolt c-c 90 mm. Old washer about 26 mm across. (Bolt size is now confirmed: 3/8" A307.) Edge-bolt gap. Rod position and bumper size. The slots absorb ±1.5 mm on bolt c-c only. If the edge-bolt gap measures under about 48 mm from the big-bolt centre, the extrusion won't clear it.

## Hardware
- Existing 3/8"-16 A307 big bolts, **about 4 mm more grip needed**: the 6 mm bracket replaces a ~2–3 mm washer. If thread engagement gets short, 3/8"-16 A307 hex bolts are stock items at any hardware store, so go 1/4" (6 mm) to 1/2" longer.
- **Printed part:** put a 3/8" SAE flat washer (20.6 mm OD) under each bolt head to spread the clamp load. Its edge just touches the R3 fillet (about 0.3 mm), which is fine. Don't use the old 1" USS washers, because they hit the flange. The 6061 part needs no washer.
- 2x M6x12 SHCS + 2x M6 slot-8 T-nuts + washers. Don't use the BOM's M6x16 here: through a 5 mm flange it can bottom out in the slot.

## Print
PETG, wall face down (base flat on the bed, flange standing up). 5 walls, at least 40% infill. Bolt slots print as vertical holes; the M6 slots bridge.

## Sketches (all fully defined, no fallback)
`SK_L_profile`, `SK_bolt_slot_ends_low`, `SK_bolt_slot_ends_high`, `SK_bolt_slot_webs`, `SK_M6_slot_ends_low`, `SK_M6_slot_ends_high`, `SK_M6_slot_webs`. Each slot is two end-circle cuts plus a rectangle web cut, because sketchkit has no slot primitive.
