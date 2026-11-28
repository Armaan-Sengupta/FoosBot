# M8325s → foosball rod coupler (3D printed)

Couples a rotational-axis **ODrive M8325s** (direct drive, 1:1) to a 5/8" foosball rod. It drives through the motor's rotor face and grabs the rod with one cross bolt through the rod's existing handle hole. Print in PETG.

Built in SolidWorks 2026 SP5.2 on the G15 through the foosbot-cad bridge, as a new-part job. Document units are MMGS (mm).

| File | What |
|---|---|
| `m8325s_rod_coupler.SLDPRT` | Native part (SW 2026, won't open in 2025). Stored in Git LFS |
| `m8325s_rod_coupler.step` | STEP |
| `m8325s_rod_coupler.STL` | STL for printing |
| `build/m8325s_rod_coupler.png` | Isometric render (grey, transparent background) |
| `build/m8325s_rod_coupler_context.png` | Coupler on an M8325s envelope (Ø92 × 46.5) with a 5/8" rod and #10 cross bolt. The context bodies aren't in the part |
| `build/m8325s_rod_coupler_{front,top,bottom}.png` | Standard views |
| `build/SK_*_fully_defined.png` | Fully defined sketch screenshots |
| `build/m8325s_rod_coupler_job.py` | Bridge job that regenerates the part and checks volume against a hand calc |

## Inputs and where they came from
- **Rod OD 15.875 mm (0.625")**: Armaan's caliper reading was 15.85 mm, and he said to use 5/8" (Discord #rod-coupling, Nov 25 2026).
- **Handle hole**: threaded all the way through the rod, centre "roughly 4 cm" from the rod end (Armaan). The bolts that go in it measure about 4.77 mm, so they're **#10** class.
- **M8325s face**: M3 holes on a Ø31 mm circle, plus a Ø3 × 6 mm locating pin that's only for centring. Torque goes through the face screws, not the pin (ODrive shop page, shop.odriverobotics.com/products/m8325s).

## Assumptions to check
1. **4 M3 holes.** ODrive's page gives "M3 on Ø31 mm" but not the count; 4 comes from our motor-selection note. Count them on Solomon's prototype motors, which are older and may differ.
2. **Handle hole at 40.0 mm from the rod end** (`HOLE_FROM_END`). If the caliper reading differs, change that one value and rerun the job.
3. **Cross-bolt pitch unknown** (#10-24 vs #10-32). The coupler only has a clearance hole, so it doesn't matter for the part, but check before buying longer bolts.

## Geometry
Origin is the motor axis on the motor face. +Y runs along the rod, away from the motor.
- **Flange**: Ø46 × 8 mm. 4× Ø3.4 M3 clearance holes on Ø31, with Ø6.5 × 3.5 deep counterbores so M3 SHCS heads sit flush. A Ø3.3 × 7 deep pocket takes the locating pin.
- **Hub**: Ø24, up to Y = 60 mm, with an R0.5 root fillet and 0.8 mm lead-in chamfers. The hub is kept inside the counterbores (r 12.25 mm) so the M3 heads drop straight in and a hex key reaches them.
- **Rod bore**: Ø16.125, which is the rod plus **0.25 mm diametral print clearance** for a PETG slip fit. It's 50 mm deep, and the rod end bottoms out on a 2 mm floor at Y = 10.
- **Cross-bolt hole**: Ø5.3 through both hub walls at Y = 50, which is 40 mm from the rod end. That's #10 normal-fit clearance (0.201") plus print allowance. Change `CROSS_D` if a different bolt is used.
- Hub wall is 3.94 mm. Overall size is 46 × 46 × 60 mm.
- Volume is 25,709 mm³, matching the hand calc. That's about 33 g in PETG at 100% infill.

## Hardware
- 4× M3 SHCS into the rotor face. M3×10 gives about 5.5 mm of thread engagement; check the rotor's tapped depth.
- 1× #10 bolt, 1-1/4" long, plus a washer and nyloc nut. It passes through the coupler wall, threads through both walls of the rod's handle hole, then through the far coupler wall. Match the rod's thread (#10-24 or #10-32).

## Torque (rough)
- Weakest link is the #10 bolt bearing on the two PETG hub walls: T ≈ 2 · σ · d · t · r_m = 2 · 20 MPa · 4.77 · 3.94 · 10.0 mm ≈ **7.5 Nm**. That uses 20 MPa allowable bearing stress for printed PETG.
- For comparison: M8325s peak ≈ 6.6 Nm (rated; the prototypes may be about 120KV, so less), and our design need is about 1 Nm at the rod. That's roughly 7× margin at the design load, and it's still above motor peak.
- The 4× M3 face screws bearing in the 8 mm flange are good for about 16 Nm.

## Print
PETG, flange down on the bed so the bore prints vertically and the Ø5.3 cross hole bridges. At least 6 walls (about 2.4 mm) and 40%+ infill, or 100% for max torque. Ream or drill the cross hole to 5.3 if it prints tight.

## Sketches (all fully defined, no fallback)
`SK_flange`, `SK_hub`, `SK_rod_bore`, `SK_pin_pocket`, `SK_M3_clearance`, `SK_M3_counterbore`, `SK_cross_bolt`.
