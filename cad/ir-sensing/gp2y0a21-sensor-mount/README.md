# GP2Y0A21 IR sensor mount (×8)

![render](build/gp2y0a21_ir_sensor_mount.png)
![context](build/gp2y0a21_ir_sensor_mount_context.png)

This is a flat standoff plate for the Studica IR Range Sensor (Sharp GP2Y0A21YK0F). The beam points straight away from the mounting surface.

- **Sensor side:** two Ø9 × 14 bosses at the datasheet's 37.0 mm hole spacing, each with an M3 heat-set insert (Ø4.0 × 6). The 14 mm standoff leaves room behind the tabs for the PCB and JST connector, and the cable exits sideways. The lens face ends up 32.5 mm off the mounting surface.
- **Mounting side:** a 80 × 26 × 5 base with 2× Ø6.6 holes at 64 c-c. Use M6 into a 3030 T-slot, or #12 wood screws into the cabinet wall.
- **Powered rods:** mount on the cabinet wall with the emitter (the lens 10.25 mm off the plate centre) 53 mm below the rod centre and the long side horizontal. On the human rods, mount it the same way: emitter 25 mm below the rod axis, long side horizontal. That keeps the plate's top edge 12 mm below the rod axis.
- **Human rods:** mount on the robot-side 3030 frame, centred on the rod axis and facing the table.
- **Beam position:** the emitter is at X = -10.25 and the detector at +9.75 from the plate centre. The check treats the footprint as a stadium centred between the two.
- **Mass and size:** volume matches the hand calculation, and check_model reports it healthy. All sketches are fully defined, with no fallback.
