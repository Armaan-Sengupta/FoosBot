# IR target for the NON-POWERED (human) rods, rev 3 (Armaan, Discord Nov 25: sensor on the TABLE wall, not an
# outside frame; "extend the 3D print to push the disk further out past the shaft to be in range").
# Clamps on the rod TAIL (robot side) and carries a dia-154 target disc 132 mm past the rod end. The disc's
# table-facing side is read by a GP2Y0A21 on the robot-side cabinet wall, emitter axis parallel to the rod and
# 45 mm off it (beside the hub/tube, never coaxial). Axisymmetric, so the reading ignores rod rotation.
# Sizing (Sharp GP2Y0A app note, detectable-area figure: spot r = 27 mm at 20-80 cm):
#   emitter offset RB = hub R15 + spot 27 + 3 clearance = 45;  disc R = RB + 27 + 5 margin = 77 -> dia 154.
#   extension: tail sticks out >= 20 mm at full pull (ASSUMPTION), lens 32.5 off the wall ->
#   D_min = 20 + 132 - 32.5 = 119.5 mm (>= 110 design minimum, sensor is non-monotonic below 100).
# Model frame: origin = centre of the disc's OUTBOARD face; +Y along the rod toward the table wall.
import os, math
import sketchkit as sk

name = "rod_tail_ir_target_extension"
DISC_D, DISC_T = 154.0, 2.5     # target disc; its +Y face is the target
TUBE_D = 20.0                   # extension tube (solid; print 3 perimeters + 25% infill)
EXT = 132.0                     # target face -> rod end (bore floor)
FLOOR = 4.0
HUB_D, ENG = 30.0, 18.0         # clamp hub over the rod tail, 18 mm engagement
BORE_D = 16.1                   # 15.875 rod + 0.225 print clearance
SS_D = 4.0                      # M3 heat-set insert holes for 2 set screws, 90 deg apart
FIL_R, CH = 2.0, 0.8
Y_TUBE_END = DISC_T + EXT - FLOOR          # 130.5: tube ends, hub (with floor) starts
Y_FLOOR = DISC_T + EXT                     # 134.5: rod end bottoms here
Y_TOP = Y_FLOOR + ENG                      # 152.5: hub end (faces the wall)
SS_Y = Y_FLOOR + ENG / 2                   # 143.5

d = os.path.join(OUT, name); os.makedirs(os.path.join(d, "build"), exist_ok=True)
T.new_part()
print("UNITS", com_doc(lambda m: (m.Extension.SetUserPreferenceInteger(263, 0, 5), m.Extension.GetUserPreferenceInteger(263, 0))))

# 1. Target disc on the Top plane (extrudes +Y)
sk.start(plane="top")
sk.hole_pattern([(0.0, 0.0)], DISC_D, sk.O)
sk.finish("SK_target_disc")
T.extrude(depth_mm=DISC_T)

# 2. Extension tube from the target face
sk.start(face=[50.0, DISC_T, 0.0])
sk.hole_pattern([sk.m2s([0, DISC_T, 0])], TUBE_D, sk.O)
sk.finish("SK_tube")
T.extrude(depth_mm=Y_TUBE_END - DISC_T)

# 3. Clamp hub on the tube end
sk.start(face=[0.0, Y_TUBE_END, 0.0])
sk.hole_pattern([sk.m2s([0, Y_TUBE_END, 0])], HUB_D, sk.O)
sk.finish("SK_hub")
T.extrude(depth_mm=Y_TOP - Y_TUBE_END)

# 4. Root fillet tube/disc
T.fillet(radius_mm=FIL_R, edge_points=[[TUBE_D / 2, DISC_T, 0]])

# 5. Blind rod bore from the hub end (4 mm floor)
sk.holes([0, Y_TOP, (BORE_D / 2 + HUB_D / 2) / 2], [[0, Y_TOP, 0]], BORE_D, through_all=False,
         depth=ENG, name="SK_rod_bore")

# 6. Two radial set-screw insert holes (+X and +Z), one wall each
sk.start(plane="right")
sk.hole_pattern([sk.m2s([0, SS_Y, 0])], SS_D, sk.O)
sk.finish("SK_set_screw_X")
T.cut_extrude(depth_mm=HUB_D)
sk.start(plane="front")
sk.hole_pattern([sk.m2s([0, SS_Y, 0])], SS_D, sk.O)
sk.finish("SK_set_screw_Z")
T.cut_extrude(depth_mm=HUB_D)

# 7. Lead-in chamfers on the hub end
T.chamfer(distance_mm=CH, edge_points=[[BORE_D / 2, Y_TOP, 0]])
T.chamfer(distance_mm=CH, edge_points=[[0, Y_TOP, HUB_D / 2]])

audit = sk.assert_all_defined()
print("AUDIT", audit, "FALLBACK", sk.REPORT["fallback"])
try:
    print(swx.set_color("#A9ADB2"))
except Exception as e:
    print("color failed:", e)

pi = math.pi
ri, ro, a, rt = BORE_D / 2, HUB_D / 2, SS_D / 2, TUBE_D / 2
def wall_len(z):
    return math.sqrt(ro * ro - z * z) - math.sqrt(max(ri * ri - z * z, 0.0))
N = 20000; ss = 0.0
for i in range(N):
    z = -a + (i + 0.5) * 2 * a / N
    ss += 2 * math.sqrt(a * a - z * z) * wall_len(z) * (2 * a / N)
k = (10 - 3 * pi) / (3 * (4 - pi))
fil = 2 * pi * (rt + FIL_R * k) * (1 - pi / 4) * FIL_R ** 2
ch_in = 2 * pi * (ri + CH / 3) * CH * CH / 2
ch_out = 2 * pi * (ro - CH / 3) * CH * CH / 2
expected = (pi * (DISC_D / 2) ** 2 * DISC_T + pi * rt ** 2 * (Y_TUBE_END - DISC_T) + pi * ro ** 2 * (Y_TOP - Y_TUBE_END)
            + fil - pi * ri ** 2 * ENG - 2 * ss - ch_in - ch_out)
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
for skn in ("SK_target_disc", "SK_tube", "SK_rod_bore", "SK_set_screw_X"):
    T.edit_sketch(name=skn)
    png(os.path.join(b, f"{skn}_fully_defined.png"), view="current")
    T.end_sketch()
print(T.get_feature_tree())

# Context render (NOT saved): rod tail at FULL PULL (20 mm out of the wall), robot-side cabinet wall, GP2Y0A21 +
# mount on the wall, emitter 45 mm off the rod axis, beam footprint up to the disc (D = 119.5 mm, closest case).
RB = 45.0
WALL_IN = Y_FLOOR + 20.0                # wall's outer face
D_SET = WALL_IN - 32.5 - DISC_T         # lens face -> target face
def names(bl): return [x.get("name") if isinstance(x, dict) else x for x in bl]
def newest(fn, *args, **kw):
    before = names(swx.list_bodies()); fn(*args, **kw); after = names(swx.list_bodies())
    new = [n for n in after if n not in before]; return new[-1] if new else None
def box_front(x0, x1, y0, y1, zlen):
    T.select_plane(plane="Front"); T.start_sketch()
    T.sketch_rectangle(width_mm=x1 - x0, height_mm=y1 - y0, center_x_mm=(x0 + x1) / 2, center_y_mm=(y0 + y1) / 2)
    T.end_sketch(); T.extrude(depth_mm=zlen, end_condition="midplane", merge=False)
def cyl_top(dia, depth, reverse=False, cx=0.0, cz=0.0, draft=0.0, offset=0.0):
    T.select_plane(plane="Top"); T.start_sketch()
    T.sketch_circle(diameter_mm=dia, center_x_mm=cx, center_y_mm=-cz)
    T.end_sketch(); T.extrude(depth_mm=depth, reverse=reverse, draft_angle_deg=draft, merge=False)
try:
    nb = newest(cyl_top, 15.875, WALL_IN + 120)                               # rod (inside the hub and through the wall)
    if nb: swx.set_color("#C8CCD2", body_name=nb)
    nb = newest(box_front, -120, 120, WALL_IN, WALL_IN + 40, 200)          # cabinet wall (40 mm)
    if nb: swx.set_color("#6B4F3A", transparency=0.35, body_name=nb)
    yl = WALL_IN - 32.5                                                     # sensor lens plane
    nb = newest(box_front, -RB - 6.5, -RB + 6.5, yl, yl + 13.5, 29.5)       # GP2Y0A21 envelope
    if nb: swx.set_color("#2B2F36", body_name=nb)
    nb = newest(box_front, -RB - 13, -RB + 13, WALL_IN - 5, WALL_IN, 80)     # mount base plate on the wall
    if nb: swx.set_color("#A9ADB2", body_name=nb)
    nb = newest(box_front, -RB - 4.5, -RB + 4.5, yl + 13.5, WALL_IN - 5, 46)   # the two standoff bosses (37 c-c along Z), shown as one block
    if nb: swx.set_color("#A9ADB2", body_name=nb)
    # beam: from the target face (y = DISC_T) back to the lens, footprint r = 3 + 0.12 z
    rf = min(27.0, 3 + 0.12 * D_SET)
    nb = newest(cyl_top, 2 * rf, D_SET + DISC_T, False, -RB, 0.0, math.degrees(math.atan(0.12)))
    if nb: swx.set_color("#E0403A", transparency=0.3, body_name=nb)
    print("BODIES", swx.list_bodies())
    png(os.path.join(b, f"{name}_context.png"))
    png(os.path.join(b, f"{name}_context_side.png"), view="front")
except Exception as e:
    print("context failed:", e)
T.close_document(discard_changes=True)
