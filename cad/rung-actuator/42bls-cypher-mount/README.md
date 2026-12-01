# 42BLS linear axis: Studica Cypher MAX encoder + ODrive S1 (onboard encoder) mount (3D printed)

The 42BLS rear shaft now carries **both** encoders (Armaan, Dec 1: "for 42BLS we want both the magnet and the encoder"):
- **Studica Cypher MAX (75051)** through-bore encoder on a printed 3/8" hex adapter (ABI, 2048 counts/rev).
- **ODrive S1** (on an ACC-HS04 heat spreader) behind the Cypher, its onboard MA702 reading an ODrive Ø6 × 5 diametric magnet pressed into the tip of the same adapter.

One printed part (the adapter) turns both: it runs through the Cypher hub, out through the cap plate, and ends in the magnet pocket. The cap plate is 70 × 70 (the HS04 footprint), so the HS04 + S1 bolt onto it the same way they bolt onto ACC-MP01 on the M8325s, which keeps the S1-on-HS04 stack identical on both axes.

Built in SolidWorks 2026 SP5.2 on the G15 through the foosbot-cad bridge (MMGS). Every sketch is fully defined (audited by the job), and each part's volume matches a hand calc.

| File | What |
|---|---|
| `bls42_cypher_hex_adapter.SLDPRT` / `.step` / `.STL` | Printed adapter: Ø5 round shaft → 3/8" hex (Cypher hub) → Ø9 stem with the Ø6 magnet pocket |
| `bls42_cypher_bracket.SLDPRT` / `.step` / `.STL` | Printed slip-on rear cap: holds the Cypher MAX and carries the ACC-HS04 + S1 on a 70 × 70 plate |
| `bls42_cypher_full_assembly.SLDASM` | Motor + adapter + Cypher MAX + cap + magnet + ACC-HS04 + S1 (components fixed at the computed positions) |
| `studica_cypher_max.SLDPRT` | Vendor STEP imported to SolidWorks (source STEP in `cad/purchased-parts/studica-cypher-max/`) |
| `bls42_motor_approx.SLDPRT` | 42BLS04 envelope from the datasheet (42 × 42 × 100.3, Ø5 shafts) |
| `build/bls42_cypher_full_assembly_{iso,front,right}.png` | Full-assembly renders (colour, transparent background) |
| `build/bls42_cypher_full_assembly_exploded{,_right}.png` | Exploded renders (render only; the saved assembly is assembled) |
| `build/bls42_cypher_{hex_adapter,bracket}.png` | Part renders |
| `build/bls42_cypher_parts_job.py`, `bls42_asm_job.py`, `asm_common.py` | Bridge jobs that regenerate the parts and the assembly |

The S1, HS04 approximation and magnet SLDPRTs are the same ones used by the M8325s assembly (`cad/purchased-parts/odrive-s1/`, `cad/rung-actuator/m8325s-magnet-holder/`).

## Frame
Origin = centre of the rear-shaft end face, +Y = rearward (away from the motor). The motor rear face is at Y = −6.5.

## Cypher MAX interface (from Studica's `75051-Base.STEP`)
- Hex bore 9.63 A/F (3/8" hex + clearance), hub 12.0 long, housing 13.0 thick × 22.0 wide.
- The axis is 11.1 mm from one end and 31.4 mm from the connector end.
- Ø3.2 through holes on a 16 × 16 square centred on the axis, plus 2 more 24 mm below it.

## Stack (Y, mm)
| Y | What |
|---|---|
| −6.5 | motor rear face (assumed) |
| −6.0 … −3.0 | adapter Ø9 collar (0.5 above the motor face) |
| −3.5 … 9.5 | Cypher MAX housing (3 mm under it for M3 nuts); hex hub −3.0 … 9.0 |
| 9.0 … 14.2 | adapter Ø9 stem, through the Ø12 plate hole and the HS04 centre cut-out |
| 9.5 … 13.5 | cap plate (4 thick, 70 × 70) |
| 11.2 … 16.2 | magnet (3 in the pocket, 2 proud) |
| 13.5 … 16.9 | ACC-HS04 (approx) |
| 17.7 | MA702 face → **air gap 1.5** (ODrive guide 0.5–3) |
| 18.7 | S1 PCB bottom (= HS04 bottom + 5.20, from the S1 drawing, same as on the M8325s) |
| 17.41 | lowest S1 underside part → 0.51 above the HS04 top |

The MA702 is centred on the axis (S1 CAD: IC at (0, −0.17) in the S1 frame, offset applied). Nearest steel to the magnet: the shaft end (11.2 below the magnet) and the M3 screws (≥ 11 mm radial), both beyond ODrive's 2 mm keep-out.

## Parts
- **Adapter (v2):** 9.45 A/F hex × 12 (full hub length, 0.09 mm/side clearance in the 9.63 bore), Ø9 × 3 collar underneath, Ø9 stem to Y 14.2 with a Ø6.1 × 3 magnet pocket (press/glue; magnet sits 2.0 proud). Ø5.1 × 6 blind bore glues onto the shaft; Ø1.5 vent from the pocket floor to the bore. Volume 1219.68 mm³ (matches hand calc).
- **Rear cap (v2):** 47.4 square skirt (2.5 walls, 42.4 pocket, 15 mm grip on the body) + 4 mm top plate, 70 × 70, at Y 9.5–13.5. Plate holes: 4 × Ø3.4 on the Cypher's 16 × 16 with Ø6.5 × 2 counterbores from the top (M3 button heads sit below the plate so the HS04 lies flat), Ø12 centre, 4 × Ø2.5 pilots at 60 × 44 for the S1's M3 screws (S1 → HS04 → plate, thread-forming into the print). 24 × 16 window for the Cypher's 31.4 mm tail/connector and the motor leads. Volume 31689.97 mm³ (matches hand calc).
- **Fasteners:** Cypher: M3 × 18 button head from the plate top, nuts under the Cypher. S1: 4 × M3 thread-forming (or heat-set inserts if the plate is printed thicker), length = S1 + HS04 + ~4.
- Every sketch is fully defined (job audit).

## Assumptions to check
1. **Rear shaft Ø5, sticking out ≥ 6.5 mm.** Neither 42BLS drawing shows a rear shaft. If there isn't one, the Cypher goes on the idler or pulley shaft instead.
2. **No usable tapped holes on the 42BLS rear face** (none documented), so the cap slips over the body and needs a set screw or a drop of glue. Corner chamfers on the real body aren't modelled.
3. **The motor body is a datasheet envelope**: 42BLS04, L = 100.3 (Altek table). The front pilot isn't modelled.
4. **Printed hex adapter on a round shaft is glue-only.** The Cypher's bundled 5 mm hex insert doesn't fit a Ø5 round shaft.
5. Leads exit through the window. Check their actual exit position on the delivered motors.
6. **One rear shaft drives both encoders.** Everything hangs off one glued printed adapter on a Ø5 shaft that we haven't confirmed exists. Any wobble or runout shows up in both readings, and the magnet has to stay within ODrive's ±0.5 mm of the IC axis. If there's no rear shaft (or it's too short), neither encoder fits as drawn.
7. **ACC-HS04 is approximated** (70 × 70, 3.4 thick, Ø16 centre cut-out, S1 PCB 5.20 above its bottom) from the S1 drawing; ODrive's CAD needs an Onshape login. The 1.5 gap depends on that 5.20, so measure the real HS04 stack and adjust the adapter tip (Y 14.2) if it differs.
8. **Cypher MAX sensing near the S1:** if the Cypher uses a magnet in its hub, it sits ~8 mm below the MA702. Check the S1 encoder reading and the Cypher reading with both running (ODrive's guide: no other magnetic material near the IC).
9. A heat spreader on a printed plate: fine for the 42BLS current; the plate isn't a heatsink like ACC-MP01.
