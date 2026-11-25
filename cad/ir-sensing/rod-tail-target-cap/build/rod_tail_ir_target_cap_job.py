# IR target cap for the NON-POWERED (human) rods, worn on the rod TAIL that sticks out on the robot side.
# Replaces the rod's dome end cap. Its outer face is a flat dia-114 disc perpendicular to the rod, read
# by a GP2Y0A21 whose emitter axis is parallel to the rod but 25 mm OFF it (NOT coaxial), on the
# robot-side 3030 frame facing the table; the beam lands on an annulus of the face. The face is axisymmetric, so the reading does not depend on rod rotation.
# Why the tail and not "after the handle": the rod end comes within a few cm of the wall at full push
# (Tornado rod lengths vs a 30" cabinet), so a wall-mounted sensor can never get the 10 cm minimum on
# the handle side, and a sensor looking back at the handle would be in the player's hand. See README.
# Model frame: origin = centre of the target face; +Y along the rod toward the table wall.
# Rod: 5/8" (15.875; Armaan measured 15.85). Clamp: 2x M3 set screws in heat-set inserts, 90 deg apart.
import os, math
import sketchkit as sk

name = "rod_tail_ir_target_cap"
RB = 25.0                      # emitter axis offset from the rod axis (sensor plate top 12 mm off-axis, clears the 5/8" rod line)
DISC_D, DISC_T = 2 * (RB + 27.0 + 5.0), 4.0   # 114: offset + Sharp spot r27 + 5 mm (mount tol + runout); the rod end bottoms on its back (4 mm floor)
HUB_D, HUB_L = 30.0, 22.0
BORE_D = 16.1                  # 15.875 rod + 0.225 print clearance (PETG, slip fit)
SS_D, SS_Y = 4.0, 15.0         # M3 heat-set insert hole for the set screws, centre height
FIL_R, CH = 2.0, 0.8
Y_TOP = DISC_T + HUB_L         # 26

d = os.path.join(OUT, name); os.makedirs(os.path.join(d, "build"), exist_ok=True)
T.new_part()
print("UNITS", com_doc(lambda m: (m.Extension.SetUserPreferenceInteger(263, 0, 5), m.Extension.GetUserPreferenceInteger(263, 0))))

# 1. Target disc on the Top plane (extrudes +Y)
sk.start(plane="top")
sk.hole_pattern([(0.0, 0.0)], DISC_D, sk.O)
sk.finish("SK_target_disc")
T.extrude(depth_mm=DISC_T)

# 2. Clamp hub on the disc's back face
FACE_BACK = [40.0, DISC_T, 0.0]
sk.start(face=FACE_BACK)
sk.hole_pattern([sk.m2s([0, DISC_T, 0])], HUB_D, sk.O)
sk.finish("SK_hub")
T.extrude(depth_mm=HUB_L)

# 3. Root fillet hub/disc
T.fillet(radius_mm=FIL_R, edge_points=[[HUB_D / 2, DISC_T, 0]])

# 4. Blind rod bore from the hub end down to the disc (4 mm floor = target face stays solid)
sk.holes([0, Y_TOP, (BORE_D / 2 + HUB_D / 2) / 2], [[0, Y_TOP, 0]], BORE_D, through_all=False,
         depth=HUB_L, name="SK_rod_bore")

# 5. Two radial set-screw insert holes (+X and +Z), one wall each
sk.start(plane="right")
sk.hole_pattern([sk.m2s([0, SS_Y, 0])], SS_D, sk.O)
sk.finish("SK_set_screw_X")
T.cut_extrude(depth_mm=HUB_D)
sk.start(plane="front")
sk.hole_pattern([sk.m2s([0, SS_Y, 0])], SS_D, sk.O)
sk.finish("SK_set_screw_Z")
T.cut_extrude(depth_mm=HUB_D)

# 6. Lead-in chamfers on the hub end
T.chamfer(distance_mm=CH, edge_points=[[BORE_D / 2, Y_TOP, 0]])
T.chamfer(distance_mm=CH, edge_points=[[0, Y_TOP, HUB_D / 2]])

audit = sk.assert_all_defined()
print("AUDIT", audit, "FALLBACK", sk.REPORT["fallback"])
try:
    print(swx.set_color("#A9ADB2"))
except Exception as e:
    print("color failed:", e)

pi = math.pi
ri, ro, a = BORE_D / 2, HUB_D / 2, SS_D / 2
def wall_len(z):
    return math.sqrt(ro * ro - z * z) - math.sqrt(max(ri * ri - z * z, 0.0))
N = 20000; ss = 0.0
for i in range(N):
    z = -a + (i + 0.5) * 2 * a / N
    ss += 2 * math.sqrt(a * a - z * z) * wall_len(z) * (2 * a / N)   # one wall per hole
k = (10 - 3 * pi) / (3 * (4 - pi))
fil = 2 * pi * (ro + FIL_R * k) * (1 - pi / 4) * FIL_R ** 2
ch_in = 2 * pi * (ri + CH / 3) * CH * CH / 2
ch_out = 2 * pi * (ro - CH / 3) * CH * CH / 2
expected = (pi * (DISC_D / 2) ** 2 * DISC_T + pi * ro ** 2 * HUB_L + fil - pi * ri ** 2 * HUB_L
            - 2 * ss - ch_in - ch_out)
mp = info(); print(mp)
vol = mp["mass"]["volume_mm3"]
print("EXPECTED_VOL", round(expected, 1), "ACTUAL", round(vol, 1), "SS", round(ss, 2))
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
for skn in ("SK_target_disc", "SK_rod_bore", "SK_set_screw_X"):
    T.edit_sketch(name=skn)
    png(os.path.join(b, f"{skn}_fully_defined.png"), view="current")
    T.end_sketch()
print(T.get_feature_tree())

# Context render (NOT saved): rod tail, cabinet wall, GP2Y0A21 + its standoff mount on a 3030 stub,
# on the rod axis at the closest design distance (D = 120 mm, rod pushed fully in from the human side),
# and the beam footprint cone (Sharp app-note detectable area, ~ r = 3 + 0.12*z mm).
D_SET = 120.0
WALL_Y = 4.0 + 60.0     # illustrative: 60 mm of tail between the cap and the wall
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
    nb = newest(cyl_top, 15.875, WALL_Y + 80)                         # rod tail
    if nb: swx.set_color("#C8CCD2", body_name=nb)
    nb = newest(box_front, -110, 110, WALL_Y, WALL_Y + 40, 160)       # cabinet wall (40 mm, T-3000)
    if nb: swx.set_color("#6B4F3A", transparency=0.35, body_name=nb)
    ys = -D_SET                                                        # sensor lens face
    nb = newest(box_front, -RB - 6.5, -RB + 6.5, ys - 13.5, ys, 29.5)  # GP2Y0A21 envelope, emitter 25 mm off the rod axis
    if nb: swx.set_color("#2B2F36", body_name=nb)
    nb = newest(box_front, -RB - 13, -RB + 13, ys - 32.5, ys - 27.5, 80)  # mount base plate (top edge 12 mm off the rod axis)
    if nb: swx.set_color("#A9ADB2", body_name=nb)
    nb = newest(box_front, -RB - 15, -RB + 15, ys - 62.5, ys - 32.5, 120)  # 3030 stub
    if nb: swx.set_color("#8E949B", body_name=nb)
    r0 = 3 + 0.12 * D_SET
    nb = newest(cyl_top, 2 * r0, D_SET, True, -RB, 0.0, math.degrees(math.atan(0.12)))  # beam footprint (Sharp app note)
    if nb: swx.set_color("#E0403A", transparency=0.3, body_name=nb)
    png(os.path.join(b, f"{name}_context.png"))
    png(os.path.join(b, f"{name}_context_side.png"), view="front")
except Exception as e:
    print("context failed:", e)
T.close_document(discard_changes=True)
