# 42BLS (NEMA17) shaft encoder-magnet holder (3D printed)

Holds one ODrive encoder magnet (MAG-DIA-N45SH-D6H5: Ø6 × 5 mm, diametric) on a Ø5 shaft end of the linear-axis 42BLS motors (42BLS04 and others in the series), so an S1's onboard MA702 can read the motor. Print in PETG or ASA.

Built in SolidWorks 2026 SP5.2 on the G15 through the foosbot-cad bridge, as a new-part job in MMGS (mm).

| File | What |
|---|---|
| `bls42_magnet_holder.SLDPRT` | Native part (SW 2026). Stored in Git LFS |
| `bls42_magnet_holder.step` / `.STL` | STEP, and STL for printing |
| `build/bls42_magnet_holder.png` | Isometric render (colour, transparent background) |
| `build/bls42_magnet_holder_context.png`, `_context_front.png` | Holder on a Ø5 shaft above a 42 mm motor block, with the magnet and the MA702 at the target gap. The context bodies aren't in the part |
| `build/bls42_magnet_holder_{front,top,bottom}.png` | Standard views |
| `build/SK_profile_fully_defined.png` | The one sketch, fully defined |
| `build/bls42_magnet_holder_job.py` | Bridge job that regenerates the part and checks the volume against a hand calc |

## Geometry
The origin is the centre of the shaft-end face, and +Y points away from the motor. The part is a single revolve of one fully defined sketch (`SK_profile`, no fallback).
- **Body:** Ø11 × 10.
- **Shaft bore:** Ø5.1 × 6 deep (0.1 diametral clearance for glue), with a 0.4 lead-in.
- **Floor:** 1.0 mm of plastic between the steel shaft end and the magnet.
- **Magnet pocket:** Ø6.1 × 3 deep, giving 2.0 mm of stickout.
- **Vent:** Ø1.5.
- **Magnet face:** Y = 6.0. The **S1's MA702 face should sit at Y = 7.5** (1.5 mm gap; ODrive guide 0.5–3 mm), whichever bracket holds the S1.
- **Volume:** 736.97 mm³, which matches the hand calc exactly.

## Sources
- **Shaft Ø5 (−0.012):** JKongmotor JK42BLS04 outline and the Altek 42BLS datasheet (also in `mte481/motor-calcs`).
- **Magnet:** ODrive shop (Ø6 × 5 ±0.05, N45SH, 120 °C).
- **Gap, alignment and materials:** ODrive's [magnetic-encoder guide](https://docs.odriverobotics.com/v/latest/articles/magnetic-encoders.html).

## Assumptions to check
1. **There is a rear shaft, Ø5, sticking out at least 6.5 mm.** Neither datasheet shows one: both drawings are single-shaft. Solomon said "I think" they have one, and that we may need a front-shaft magnet depending on which motors he sends. If there's no rear shaft, this part has to go on the front shaft, and the GT2 pulley moves.
2. **The rear shaft can't hold both this magnet and the 600 PPR optical encoder** from Solomon's plan (halls for commutation plus the encoder as the load encoder). Pick one. With the S1 MA702 on the motor shaft, the optical encoder and its flex coupler can probably be dropped. Confirm with Solomon when we send him the design.
3. **There's no S1 bracket for the 42BLS yet.** ACC-MP01 doesn't fit NEMA17: its patterns are M3 on Ø25/Ø30 and M4 on Ø40/Ø65, while the 42BLS has 4× M4 on Ø36 on the front face and nothing documented on the rear. A printed or machined bracket has to centre the S1 within ±0.5 mm of the shaft and put the IC face 7.5 mm past the shaft end. That's the next part.
4. **Glue only.** The shaft flat isn't shown on the datasheets. Use CA or epoxy, then check `onboard_encoder0.get_field_strength()` reads at least 0.045.
