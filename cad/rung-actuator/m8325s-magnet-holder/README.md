# M8325s rear-shaft encoder-magnet holder (3D printed)

Holds one ODrive encoder magnet (MAG-DIA-N45SH-D6H5: Ø6 × 5 mm, diametric, N45SH) on the rear shaft of the donated M8325 prototypes, so the S1's onboard MA702 encoder reads the rotor directly. It's built for the stock ODrive stack Armaan picked: **M8325 rear → ACC-MP01 motor plate (4 mm) → ACC-HS04 heat spreader → S1**. Solomon said these prototypes have no magnet holder. Print in PETG or ASA. Both are non-ferromagnetic, which the ODrive guide wants.

Built in SolidWorks 2026 SP5.2 on the G15 through the foosbot-cad bridge, as a new-part job in MMGS (mm).

| File | What |
|---|---|
| `m8325s_magnet_holder.SLDPRT` | Native part (SW 2026). Stored in Git LFS |
| `m8325s_magnet_holder.step` / `.STL` | STEP, and STL for printing |
| `build/m8325s_magnet_holder.png` | Isometric render (colour, transparent background) |
| `build/m8325s_magnet_holder_context.png`, `_context_front.png` | Holder in the stack: shaft end, ACC-MP01 plate, magnet, MA702 package and S1 PCB. The context bodies aren't in the part. The heat spreader is left out (see assumption 2) |
| `build/m8325s_magnet_holder_{front,top,bottom}.png` | Standard views |
| `build/SK_profile_fully_defined.png` | The one sketch, fully defined |
| `build/m8325s_magnet_holder_job.py` | Bridge job that regenerates the part and checks the volume against a hand calc |

## Geometry
The origin is the centre of the shaft-end face, and +Y points rearward toward the S1. The part is a single revolve of one fully defined sketch (`SK_profile`, no fallback).
- **Stub:** Ø8.2 × 6 deep, with a 0.5 lead-in chamfer. It glues into the shaft's Ø8.5 centre bore (0.3 mm diametral clearance).
- **Collar:** Ø14 × 2.8. It seats flat on the shaft-end face, with at least 0.5 mm radial clearance to the plate bore (Ø16 in the STEP, Ø15 on the drawing).
- **Neck:** Ø8, ending 4.0 mm behind the shaft end. That's the same envelope as ODrive's production holder, so it clears whatever the stock heat spreader has there.
- **Magnet pocket:** Ø6.1 × 3 deep, which leaves 2.0 mm of magnet stickout and 1.0 mm of plastic between the magnet and the steel shaft.
- **Vent:** Ø1.5 through the whole part, for glue and air escape and as a push-out hole.
- **Air gap:** the magnet face sits at Y = 6.0 and the MA702 face at Y = 7.5, so the nominal gap is **1.5 mm**. ODrive's guide allows 0.5–3 mm.
- **Centring:** the stub locates in the bore. Expect under 0.2 mm runout against the ±0.5 mm budget.
- **Size and volume:** 14 × 14 × 10 mm overall. Volume is 705.07 mm³, which matches the Pappus hand calc exactly, so it's about 0.9 g in PETG.

## Where the numbers come from (all ODrive CAD/docs)
- **ODrive M8325s STEP** (`cad/purchased-parts/m8325/M8325.step`, body "Saite 8325 120kv"). The rear shaft end is 0.7 mm proud of the mounting plane and flat out to r 7.0. The centre bore is Ø8.5 × 15.1 deep, which is M10 tap-drill size. ODrive's own "Magnet Holder 8325 6mm" in that STEP screws in with a Ø10 stub and puts the magnet face 7.7 mm behind the mounting plane.
- **ACC-MP01 STEP** (`cad/purchased-parts/s1-mounting-plate`) and the shop drawing give a plate thickness of 4.0 mm.
- **ODrive S1 CAD** (`cad/purchased-parts/odrive-s1`) has the MA702 as a 3.1 × 3.1 × 0.95 package on the PCB underside, centred on the 60 × 44 M3 pattern. Its face is 1.0 mm below the PCB bottom.
- **S1 shop drawing** (S1 on ACC-HS04) gives 19.75 mm from the heat-spreader bottom to the capacitor tops. The caps are 14.55 mm above the PCB bottom in the S1 CAD, so the PCB bottom is 5.20 mm above the plate.
- **Result:** the MA702 face is 4.0 + 5.2 − 1.0 = 8.2 mm behind the mounting plane. Checking ODrive's own holder against that, its magnet sits only about 0.5 mm from the IC. I pulled ours back to 1.5 mm, which is mid-range and leaves margin for print error.
- **[Magnetic-encoder guide](https://docs.odriverobotics.com/v/latest/articles/magnetic-encoders.html):** 0.5–3 mm gap, ±0.5 mm alignment, faces parallel, glue or press-fit, and no ferromagnetic material within 2 mm.

## Assumptions to check
1. **Prototype rear shaft = ODrive's M8325s STEP**, meaning a Ø8.5 bore at least 6 deep with a flat end face 0.7 proud. Solomon says the prototypes predate the holder, so measure one with calipers when they arrive. The stub diameter (`STUB_D`) and length (`STUB_L`) are one-line changes.
2. **Heat-spreader stack height is 5.20 mm**, from the S1 drawing and the S1 CAD. I couldn't open the ACC-HS04 Onshape CAD without a login. Its centre cutout isn't modelled either, but the holder stays inside ODrive's own holder envelope.
3. **Glue only, no thread.** The bore is probably M10 tapped, but a printed thread wouldn't centre well. Use CA or epoxy, and keep glue off the collar face so the holder sits square.
4. **Validate the field strength**: `odrv0.axis0... onboard_encoder0.get_field_strength()` should read at least 0.045. If it reads low, reprint with a shallower pocket (`POCKET`) to close the gap.

## Assembly
1. Bolt the ACC-MP01 to the motor rear (4× M4 flat-head on Ø40). This doesn't affect the holder.
2. Glue the magnet into the pocket, flush to the bottom. Wipe off any glue that squeezes out the vent.
3. Glue the stub into the shaft bore and press the collar flat on the shaft end. Spin the motor by hand and check the runout, eyeballing against the plate bore.
4. Mount the HS04 and S1, then calibrate (a new magnet invalidates any old calibration).

## Full assembly (`m8325s_full_assembly.SLDASM`)
This assembly has the M8325s, ACC-MP01, ACC-HS04, the ODrive S1, this holder and the magnet. It uses the M8325s frame: z = 0 is the rear mounting face, and rear is −z. Components are fixed at the stack positions computed above. The referenced files sit beside the assembly so SolidWorks finds them.
- `m8325s_motor_body.SLDASM`: ODrive's M8325.step (same import as the repo's purchased part). ODrive's own magnet holder and magnet are suppressed, and so are the leads and connector, which run straight back through the plate in the STEP.
- `Enclosures Master Model - Pancake Motor Plate.SLDPRT` (ACC-MP01) and `odrive_s1_ref.SLDPRT` (ODrive S1) are byte-identical copies of the purchased parts. LFS dedupes them.
- **`acc_hs04_approx.SLDPRT` is an approximation** taken from the S1 drawing, because the ODrive Onshape CAD needs a login. It's a 70 × 70 outline with ear notches, Ø4.3 holes on 60 × 60 and Ø3.4 holes on the S1 60 × 44 pattern. The **3.4 mm thickness is a pixel estimate** and the **Ø16 centre cutout is assumed**. The 1.8 mm between the HS top and the S1 PCB (thermal pad / standoffs) isn't modelled.
- `odrive_magnet_d6x5.SLDPRT`: Ø6 × 5, seated on the 1.0 floor, so the magnet face is at z −6.7 and the MA702 face at −8.2 (1.5 mm gap).
- **Checks:** every component's bounding box was checked against the stack math. The MA702-side parts of the S1 clear the HS by 0.5 mm. A full `check_interference` timed out on the 16 MB S1 model (the G15 is low on memory), so it wasn't run.
- **Renders:** `build/m8325s_full_assembly_{iso,right,bottom}.png` and `build/m8325s_full_assembly_exploded{,_right}.png`. The exploded views are render only. The jobs are `build/m8325s_asm_prep_parts_job.py`, `m8325s_asm_job.py` and `asm_common.py`.
