# GP2Y0A21 generic tape mount (×8)

![render](build/gp2y0a21_ir_tape_mount.png)
![context](build/gp2y0a21_ir_tape_mount_context.png)

One mount for every rod. It has a flat base with no fasteners: stick it to any flat spot on the table with double-sided VHB tape or glue. The sensor's beam points straight out of the base, so a base on the cabinet wall aims the beam along the rod.

- **Base:** 70 × 40 × 5, R4 corners, about 2,790 mm² of bond face. The sensor plus mount weigh under 25 g.
- **Sensor side:** two Ø9 × 14 bosses at the datasheet's 37.0 mm hole spacing, each with an M3 heat-set insert (Ø4.0 × 6). The 14 mm standoff leaves room behind the tabs for the PCB and JST connector. The lens face is 32.5 mm off the base.
- **Beam position:** the emitter is 10.25 mm off the plate centre along the hole line (detector at +9.75). The beam footprint (r up to 27 mm, Sharp app note) is centred on the emitter.
- **Powered rods:** on the cabinet wall, emitter 38 mm below the rod axis, reading the table-facing side of the vertical beam coupler. The context render shows a 70 mm wide strip 150 mm out.
- **Human rods:** on the cabinet wall, emitter 40 mm below the rod axis, reading the tail-extension disc.
- **CAD:** volume 15,562 mm³, matching the hand calculation. Bounding box 70 × 40 × 19. check_model reports it healthy. All sketches are fully defined, with no fallback.
