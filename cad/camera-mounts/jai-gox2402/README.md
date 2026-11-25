# JAI GOX-2402M-USB camera mount (3030 extrusion)

Holds the loaned JAI GOX-2402M-USB with its JCH-C118-0620C 6 mm lens pointing straight down at the playfield. It bolts to any face of a standard 3030 slot-8 extrusion (Nov 22 frame BOM: M6 T-nuts, M6x16 SHCS).

Built in SolidWorks 2025 SP4 (Student) on Armaan's G15 through the foosbot-cad bridge.

| File | What |
|---|---|
| `jai_gox2402_3030_mount.SLDPRT` | Native part (SW 2025, won't open in older releases) |
| `jai_gox2402_3030_mount.step` | STEP for other CAD / slicers |
| `jai_gox2402_3030_mount.png` | Isometric render of the part |
| `jai_gox2402_3030_mount_context.png` | Render on a 3030 beam stub with camera and lens envelopes (envelopes not part of the file) |

## Geometry
- L-bracket having two end gussets. Total 36 x 63.5 x 60 mm (across beam x drop x along beam).
- Flange: 8 mm thick, rests on the beam face. 2x 6.6 mm (M6 normal-fit) holes on the beam centreline, 30 mm apart along the beam.
- Hanging plate: 5.5 mm thick. The camera's lower face bolts to its outer face, so the lens aims down and the USB cable leaves the top of the camera alongside the beam, not into it.
- Camera openings: 3x 3.4 mm (M3 clearance) to match the camera's bottom M3 pattern: a pair 20 mm apart at 12.5 mm from the lens-mount face, as well as one on the centreline at 36.2 mm.
- The camera's lens-mount face rests flush with the underside of the plate, so the Ø27 x 27.5 mm lens hangs clear.
- Volume 37,318 mm³, matching the hand calculation. Around 47 g in PETG.

## Hardware
- 2x M6x16 SHCS + 2x M6 T-nuts (already on the frame BOM).
- 3x **M3x8** SHCS into the camera. That yields about 2.5 mm of thread in a 3 mm deep hole. **Do not use longer screws.** JAI cautions that screws that are too long can harm the internal boards.

## Material
PETG (SolidWorks has no PETG entry, so the part is labelled PET). Print with the flange flat on the bed, 4 walls and no less than 40% infill.

## Orientation
With the beam extending along the table length, the camera's bottom surface is vertical, so the sensor's 1920 px axis extends along the beam/table length. This fits the plan from Nov 22.

## Sources
- JAI GOX-2402M-USB product site: 29 x 29 x 51.5 mm, 65 g. https://www.jai.com/products/gox-2402m-usb/
- Go-X USB handbook v1.3: lower 3x M3, 3 mm deep, 20 mm pitch (lens side). https://ritcam.com/DOWNLOADS/JAI/MAN/Manual_Go-X-Series-USB.pdf
- GOX-2402 dimension diagram (Machine Vision Direct, reference only): 12.5 mm and 23.7 mm hole offsets. https://files.machinevisiondirect.com/JAI/GOX-2402C-USB/GOX-2402C-USB_Dimension.pdf
- JCH-C118-0620C lens Ø27 x 27.5 mm (JAI lens handbook, Oct 2025).

## Assumptions / check before printing
- Hole offsets come from a reseller drawing of the colour GOX-2402C. The mono M version uses the same housing per the JAI manual. Check them against the real camera with calipers.
- This assumes standard 3030 slot-8 extrusion. On Studica 3030 V-rail, use M3 hammer-head T-nuts with M3 screws and washers through the 6.6 mm holes.
- The bracket only holds the camera; it doesn't set the height. Set the ~1.15 m lens height above the playfield with whichever beam/crossbar it bolts to.
- There is no tilt adjustment. The camera points straight down. Fine position comes from sliding the T-nuts.
