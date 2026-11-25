# IR target for the POWERED rods: a dia-170 target disc + 90 mm torque tube that bolts between the
# ODrive M8325s shell face and the PR #15 rod coupler (same M3 / dia-31 + centre-pin interface on both ends).
# A GP2Y0A21 on the robot-side cabinet wall, 53 mm off the rod axis (emitter axis), looks out along the rod at the disc's
# table-facing face. The tube pushes the disc 100 mm beyond the rod end, so the disc is >= 117.5 mm from the
# sensor lens even at full push (as long as the coupler itself clears the wall, i.e. rod end >= 50 mm out).
# The disc rotates with the rod; it is axisymmetric, so the reading does not depend on rotation.
# Model frame: origin = motor axis on the M8325s shell face; +Y along the rod toward the table wall.
# M8325s (ODrive shop page): torque through the shell face, M3 on dia 31, dia 3 x 6 locating pin; 92 OD.
import os, math
import sketchkit as sk

name = "m8325s_ir_target_spacer"
DISC_D, DISC_T = 170.0, 2.5    # target disc (thin to limit rod inertia; ribs not needed in PETG at this size)
TUBE_D, TUBE_L = 46.0, 90.0    # = coupler flange dia
BC_R = 15.5                    # M3 on dia 31
M3_D, CH_D, FLOOR = 3.4, 7.0, 6.0   # clearance, counterbore channel (driver access), floor under the heads
INS_D, INS_DEPTH = 4.0, 6.0    # M3 heat-set inserts for the coupler's bolts (at 45 deg to the motor bolts)
PIN_D, PIN_DEPTH = 3.3, 7.0    # pocket for the motor's 3 x 6 pin
DOWEL_D, DOWEL_DEPTH = 2.95, 8.0   # press a 3 x 14 dowel; 6 mm sticks out into the coupler's pin pocket
FIL_R, CH = 2.0, 0.8
Y_TOP = DISC_T + TUBE_L        # 92.5 (coupler flange sits here)
A45 = BC_R / math.sqrt(2)

d = os.path.join(OUT, name); os.makedirs(os.path.join(d, "build"), exist_ok=True)
T.new_part()
print("UNITS", com_doc(lambda m: (m.Extension.SetUserPreferenceInteger(263, 0, 5), m.Extension.GetUserPreferenceInteger(263, 0))))

sk.start(plane="top")
sk.hole_pattern([(0.0, 0.0)], DISC_D, sk.O)
sk.finish("SK_target_disc")
T.extrude(depth_mm=DISC_T)

FACE_DISC = [70.0, DISC_T, 0.0]
sk.start(face=FACE_DISC)
sk.hole_pattern([sk.m2s([0, DISC_T, 0])], TUBE_D, sk.O)
sk.finish("SK_tube")
T.extrude(depth_mm=TUBE_L)

T.fillet(radius_mm=FIL_R, edge_points=[[TUBE_D / 2, DISC_T, 0]])

# motor-side pin pocket
sk.holes([70.0, 0.0, 0.0], [[0, 0, 0]], PIN_D, through_all=False, depth=PIN_DEPTH, name="SK_pin_pocket")

FACE_TOP = [6.0, Y_TOP, 0.0]
MOTOR_C = [[BC_R, Y_TOP, 0], [0, Y_TOP, BC_R], [-BC_R, Y_TOP, 0], [0, Y_TOP, -BC_R]]
sk.holes(FACE_TOP, MOTOR_C, M3_D, name="SK_motor_M3_clearance")
sk.holes(FACE_TOP, MOTOR_C, CH_D, through_all=False, depth=Y_TOP - FLOOR, name="SK_motor_M3_channels")
INS_C = [[A45, Y_TOP, A45], [-A45, Y_TOP, A45], [-A45, Y_TOP, -A45], [A45, Y_TOP, -A45]]
sk.holes(FACE_TOP, INS_C, INS_D, through_all=False, depth=INS_DEPTH, name="SK_coupler_M3_inserts")
sk.holes(FACE_TOP, [[0, Y_TOP, 0]], DOWEL_D, through_all=False, depth=DOWEL_DEPTH, name="SK_dowel")

T.chamfer(distance_mm=CH, edge_points=[[0, Y_TOP, TUBE_D / 2]])

audit = sk.assert_all_defined()
print("AUDIT", audit, "FALLBACK", sk.REPORT["fallback"])
try:
    print(swx.set_color("#A9ADB2"))
except Exception as e:
    print("color failed:", e)

pi = math.pi
ro = TUBE_D / 2
k = (10 - 3 * pi) / (3 * (4 - pi))
fil = 2 * pi * (ro + FIL_R * k) * (1 - pi / 4) * FIL_R ** 2
ch_out = 2 * pi * (ro - CH / 3) * CH * CH / 2
expected = (pi * (DISC_D / 2) ** 2 * DISC_T + pi * ro ** 2 * TUBE_L + fil - ch_out
            - pi * (PIN_D / 2) ** 2 * PIN_DEPTH
            - 4 * (pi * (CH_D / 2) ** 2 * (Y_TOP - FLOOR) + pi * (M3_D / 2) ** 2 * FLOOR)
            - 4 * pi * (INS_D / 2) ** 2 * INS_DEPTH - pi * (DOWEL_D / 2) ** 2 * DOWEL_DEPTH)
mp = info(); print(mp)
vol = mp["mass"]["volume_mm3"]
print("EXPECTED_VOL", round(expected, 1), "ACTUAL", round(vol, 1))
assert abs(vol - expected) < 2.0, "volume mismatch vs hand calc"
print("BBOX", T.get_bounding_box())
try:
    print("CHECK", T.check_model())
except Exception as e:
    print("check_model failed:", e)

T.save_document(path=os.path.join(d, f"{name}.SLDPRT"), overwrite=True)
T.export_document(formats=["step", "stl"], directory=d)
b = os.path.join(d, "build")
png(os.path.join(b, f"{name}.png"))
png_views(b, name, views=("front", "top", "bottom"))
for skn in ("SK_target_disc", "SK_coupler_M3_inserts", "SK_motor_M3_channels"):
    T.edit_sketch(name=skn)
    png(os.path.join(b, f"{skn}_fully_defined.png"), view="current")
    T.end_sketch()
try:
    section_png(os.path.join(b, f"{name}_section.png"))
except Exception as e:
    print("section failed:", e)
print(T.get_feature_tree())

# Context render (NOT saved): M8325s, PR #15 coupler envelope, rod, cabinet wall at full push with the
# rod end 60 mm out (pessimistic), the wall-mounted sensor 54 mm off axis, and its beam footprint cone.
REND = 60.0
Y_RE = Y_TOP + 10.0            # rod end (coupler floor)
WALL_Y = Y_RE + REND
YS = WALL_Y - 32.5             # sensor lens face
RB = 53.0
def names(bl): return [x.get("name") if isinstance(x, dict) else x for x in bl]
def newest(fn, *args, **kw):
    before = names(swx.list_bodies()); fn(*args, **kw); after = names(swx.list_bodies())
    new = [n for n in after if n not in before]; return new[-1] if new else None
def box_front(x0, x1, y0, y1, zlen):
    T.select_plane(plane="Front"); T.start_sketch()
    T.sketch_rectangle(width_mm=x1 - x0, height_mm=y1 - y0, center_x_mm=(x0 + x1) / 2, center_y_mm=(y0 + y1) / 2)
    T.end_sketch(); T.extrude(depth_mm=zlen, end_condition="midplane", merge=False)
def cyl_top(dia, depth, reverse=False, cx=0.0, cz=0.0, draft=0.0):
    T.select_plane(plane="Top"); T.start_sketch()
    T.sketch_circle(diameter_mm=dia, center_x_mm=cx, center_y_mm=-cz)
    T.end_sketch(); T.extrude(depth_mm=depth, reverse=reverse, draft_angle_deg=draft, merge=False)
try:
    nb = newest(cyl_top, 92.0, 46.5, True)                       # M8325s
    if nb: swx.set_color("#3A3F46", body_name=nb)
    nb = newest(cyl_top, 45.8, Y_TOP + 8.0)                      # coupler flange (shows above the tube)
    if nb: swx.set_color("#D5D8DC", body_name=nb)
    nb = newest(cyl_top, 24.0, Y_TOP + 60.0)                     # coupler hub
    if nb: swx.set_color("#D5D8DC", body_name=nb)
    nb = newest(cyl_top, 15.875, WALL_Y + 80.0)                  # rod
    if nb: swx.set_color("#C8CCD2", body_name=nb)
    nb = newest(box_front, -120, 150, WALL_Y, WALL_Y + 40, 200)  # cabinet wall
    if nb: swx.set_color("#6B4F3A", transparency=0.6, body_name=nb)
    nb = newest(box_front, RB - 6.5, RB + 6.5, YS, YS + 13.5, 29.5)   # sensor envelope
    if nb: swx.set_color("#2B2F36", body_name=nb)
    nb = newest(box_front, RB - 13, RB + 13, WALL_Y - 5, WALL_Y, 80)  # mount plate
    if nb: swx.set_color("#A9ADB2", body_name=nb)
    dist = YS - DISC_T
    r0 = 3 + 0.12 * dist
    T.select_plane(plane="Top"); T.start_sketch()
    T.sketch_circle(diameter_mm=2 * r0, center_x_mm=RB, center_y_mm=0)
    T.end_sketch()
    before = names(swx.list_bodies())
    T.extrude(depth_mm=YS, draft_angle_deg=math.degrees(math.atan(0.12)), merge=False)
    nb = [n for n in names(swx.list_bodies()) if n not in before]
    if nb: swx.set_color("#E0403A", transparency=0.55, body_name=nb[-1])
    png(os.path.join(b, f"{name}_context.png"))
    png(os.path.join(b, f"{name}_context_side.png"), view="front")
except Exception as e:
    print("context failed:", e)
T.close_document(discard_changes=True)
