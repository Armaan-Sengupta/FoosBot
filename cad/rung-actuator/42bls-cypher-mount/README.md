# 42BLS linear axis: Studica Cypher MAX encoder mount (3D printed)

Replaces the earlier 42BLS magnet holder. The linear axis now reads position with a **Studica Cypher MAX (75051)** through-bore encoder on the 42BLS rear shaft: halls for commutation, Cypher MAX ABI (2048 counts/rev) as the load encoder, per Solomon's advice (`use_load_encoder_for_commutation_vel`). The S1 onboard MA702 isn't used on this axis, so there's no magnet and no S1 alignment bracket.

Built in SolidWorks 2026 SP5.2 on the G15 through the foosbot-cad bridge (MMGS). Every sketch is fully defined (audited by the job), and each part's volume matches a hand calc.

| File | What |
|---|---|
| `bls42_cypher_hex_adapter.SLDPRT` / `.step` / `.STL` | Printed 3/8" hex adapter: Ø5 round shaft → Cypher MAX 3/8" hex hub |
| `bls42_cypher_bracket.SLDPRT` / `.step` / `.STL` | Printed slip-on rear cap that holds the Cypher MAX over the shaft |
| `bls42_cypher_full_assembly.SLDASM` | Motor + adapter + Cypher MAX + cap (components fixed at the computed positions) |
| `studica_cypher_max.SLDPRT` | Vendor STEP imported to SolidWorks (reference for the assembly; source STEP in `cad/purchased-parts/studica-cypher-max/`) |
| `bls42_motor_approx.SLDPRT` | 42BLS04 envelope from the datasheet (42 × 42 × 100.3, Ø5 shafts) |
| `build/bls42_cypher_full_assembly_{iso,front,right}.png` | Full-assembly renders (colour, transparent background) |
| `build/bls42_cypher_full_assembly_exploded{,_right}.png` | Exploded renders (render only; the saved assembly is assembled) |
| `build/bls42_cypher_{hex_adapter,bracket}.png` | Part renders |
| `build/bls42_cypher_parts_job.py`, `bls42_asm_job.py`, `asm_common.py` | Bridge jobs that regenerate the parts and the assembly |

## Frame
Origin = centre of the rear-shaft end face, +Y = rearward (away from the motor). The motor rear face is at Y = −6.5.

## Cypher MAX interface (from Studica's `75051-Base.STEP`)
- Hex bore 9.63 A/F (3/8" hex + clearance), hub 12.0 long, housing 13.0 thick × 22.0 wide.
- The axis is 11.1 mm from one end and 31.4 mm from the connector end.
- Ø3.2 through holes on a 16 × 16 square centred on the axis, plus 2 more 24 mm below it.

## Parts
- **Hex adapter:** 9.45 A/F hex × 12 (full hub length, 0.09 mm/side clearance) plus a Ø9 × 3 collar underneath. It has a Ø5.1 × 6 blind bore that glues onto the shaft (1 mm floor above the shaft end) and a Ø1.5 vent. The collar runs from Y −6.0 to −3.0, the hex from −3.0 to 9.0, and the volume is 980.44 mm³.
- **Rear cap:** 47.4 square with 2.5 walls over a 42.4 pocket that grips 15 mm of the motor body, plus a 3 mm top plate at Y 9.5–12.5. The plate has 4 × Ø3.4 holes on the Cypher's 16 × 16 pattern and a Ø10 centre hole. A 24 × 16 window lets out the Cypher's 31.4 mm tail and connector (and the motor leads). Volume is 19354.71 mm³.
- **Stack:** the Cypher housing sits at Y −3.5 to 9.5, which leaves 3 mm above the motor face for the M3 nuts. Fasteners are M3 × 20 from the top through the plate and the Cypher, with nuts underneath.
- **Check:** SolidWorks `check_interference` on the assembly finds no interferences, so the hex orientation matches the hub.

## Assumptions to check
1. **Rear shaft Ø5, sticking out ≥ 6.5 mm.** Neither 42BLS drawing shows a rear shaft. If there isn't one, the Cypher goes on the idler or pulley shaft instead.
2. **No usable tapped holes on the 42BLS rear face** (none documented), so the cap slips over the body and needs a set screw or a drop of glue. Corner chamfers on the real body aren't modelled.
3. **The motor body is a datasheet envelope**: 42BLS04, L = 100.3 (Altek table). The front pilot isn't modelled.
4. **Printed hex adapter on a round shaft is glue-only.** The Cypher's bundled 5 mm hex insert doesn't fit a Ø5 round shaft.
5. Leads exit through the window. Check their actual exit position on the delivered motors.
