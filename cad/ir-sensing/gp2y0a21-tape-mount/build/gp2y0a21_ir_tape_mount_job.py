# Generic tape/glue mount for the Studica IR Range Sensor (Sharp GP2Y0A21YK0F, 10-80 cm), all 8 rods.
# Flat 70 x 40 base, no fasteners: double-sided VHB tape or glue onto any flat table surface. The beam points
# straight away from the base, so a base on the wall (perpendicular to the rod) aims along the rod axis:
# powered rods -> at the vertical beam coupler strip; human rods -> at the tail-extension disc.
# Model frame: Front plane = mounting surface (XY), +Z away from it. Origin = sensor body centre.
# Sensor numbers (Sharp datasheet sheet E4-A00201EN, outline drawing): 2x dia 3.2 holes at 37.0 c-c on
# R3.75 tabs, body 29.5 x 13 x 13.5 deep, emitter lens centre 4.5 mm in from the body edge, detector
# 20.0 +/-0.1 mm further along, both lenses on the hole centre line.
# -> emitter at X = -10.25, detector at X = +9.75, lens face at Z = BASE_T + BOSS_H + 13.5 = 32.5.
import os, math
import sketchkit as sk

name = "gp2y0a21_ir_tape_mount"
PL_W, PL_H, BASE_T = 70.0, 40.0, 5.0   # base plate = bond face (~2790 mm2)
R_CORNER = 4.0
HOLE_CC = 37.0                          # sensor tab holes c-c (datasheet)
BOSS_D, BOSS_H = 9.0, 14.0              # standoffs: leave room behind the tabs for the PWB + JST connector (3.3 ref)
INSERT_D, INSERT_DEPTH = 4.0, 6.0       # M3 heat-set insert (e.g. M3 x 5.7)
SENSOR_DEPTH = 13.5
Z_TOP = BASE_T + BOSS_H                 # 19: sensor tab plane
Z_LENS = Z_TOP + SENSOR_DEPTH           # 32.5: lens face above the mounting surface

d = os.path.join(OUT, name); os.makedirs(os.path.join(d, "build"), exist_ok=True)
T.new_part()
print("UNITS", com_doc(lambda m: (m.Extension.SetUserPreferenceInteger(263, 0, 5), m.Extension.GetUserPreferenceInteger(263, 0))))

# 1. Base plate, centred on the origin
sk.start(plane="front")
sk.rect(-PL_W / 2, -PL_H / 2, PL_W / 2, PL_H / 2, centered=True)
sk.finish("SK_base_plate")
T.extrude(depth_mm=BASE_T)

# 2. Corner fillets (vertical edges)
T.fillet(radius_mm=R_CORNER, edge_points=[[sx * PL_W / 2, sy * PL_H / 2, BASE_T / 2] for sx in (1, -1) for sy in (1, -1)])

# 3. Two standoff bosses at the sensor's 37 mm hole spacing
FACE_TOP = [0.0, 15.0, BASE_T]
sk.start(face=FACE_TOP)
sk.hole_pattern([sk.m2s([-HOLE_CC / 2, 0, BASE_T]), sk.m2s([HOLE_CC / 2, 0, BASE_T])], BOSS_D, sk.O)
sk.finish("SK_bosses")
T.extrude(depth_mm=BOSS_H)

# 4. M3 heat-set insert holes in the boss tops
sk.holes([HOLE_CC / 2 + 3.0, 0, Z_TOP], [[-HOLE_CC / 2, 0, Z_TOP], [HOLE_CC / 2, 0, Z_TOP]], INSERT_D,
         through_all=False, depth=INSERT_DEPTH, name="SK_M3_inserts")

audit = sk.assert_all_defined()
print("AUDIT", audit, "FALLBACK", sk.REPORT["fallback"])
try:
    print(swx.set_color("#A9ADB2"))
except Exception as e:
    print("color failed:", e)

pi = math.pi
expected = (PL_W * PL_H * BASE_T - 4 * (1 - pi / 4) * R_CORNER ** 2 * BASE_T
            + 2 * pi * (BOSS_D / 2) ** 2 * BOSS_H - 2 * pi * (INSERT_D / 2) ** 2 * INSERT_DEPTH)
mp = info(); print(mp)
vol = mp["mass"]["volume_mm3"]
print("EXPECTED_VOL", round(expected, 1), "ACTUAL", round(vol, 1))
assert abs(vol - expected) < 1.0, "volume mismatch vs hand calc"
bb = T.get_bounding_box(); print("BBOX", bb)
try:
    print("CHECK", T.check_model())
except Exception as e:
    print("check_model failed:", e)

T.save_document(path=os.path.join(d, f"{name}.SLDPRT"), overwrite=True)
T.export_document(formats=["step", "stl"], directory=d)
b = os.path.join(d, "build")
png(os.path.join(b, f"{name}.png"))
png_views(b, name, views=("front", "top", "right"))
for skn in ("SK_base_plate", "SK_bosses"):
    T.edit_sketch(name=skn)
    png(os.path.join(b, f"{skn}_fully_defined.png"), view="current")
    T.end_sketch()
print(T.get_feature_tree())

D_SHOW = 150.0
# Context (NOT saved): the GP2Y0A21 body on the bosses + its beam (emitter axis), for the render.
def newest_body(before):
    after = swx.list_bodies()
    names = [x if isinstance(x, str) else x.get("name") for x in (after if isinstance(after, list) else after.get("bodies", []))]
    old = [x if isinstance(x, str) else x.get("name") for x in (before if isinstance(before, list) else before.get("bodies", []))]
    new = [n for n in names if n not in old]
    return new[-1] if new else None
try:
    print("BODIES", swx.list_bodies())
    bl = swx.list_bodies()
    T.select_plane(plane="Front"); T.start_sketch()
    T.sketch_rectangle(width_mm=29.5, height_mm=13.0, center_x_mm=0, center_y_mm=0)
    T.end_sketch(); T.extrude(depth_mm=Z_LENS, merge=False)        # body envelope (drawn down to the plate for simplicity)
    nb = newest_body(bl); print("sensor body", nb)
    if nb: print(swx.set_color("#2B2F36", body_name=nb))
    bl = swx.list_bodies()
    sk.start(face=[8.0, 3.0, Z_LENS])                                 # lens face of the sensor envelope
    c = sk.m2s([-10.25, 0, Z_LENS])
    T.sketch_circle(diameter_mm=6.0, center_x_mm=c[0], center_y_mm=c[1])
    T.end_sketch(); T.extrude(depth_mm=D_SHOW, draft_angle_deg=math.degrees(math.atan(0.12)), draft_outward=True, merge=False)  # beam, r = 3 + 0.12 z (app note)
    nb = newest_body(bl); print("beam body", nb)
    if nb: print(swx.set_color("#E0403A", transparency=0.55, body_name=nb))
    # powered-rod use: a 70 mm wide vertical coupler strip 150 mm in front of the lens (ASSUMED strip, illustrative)
    bl = swx.list_bodies()
    sk.start(face=[-10.25, 0.0, Z_LENS + D_SHOW])
    c0 = sk.m2s([-10.25 - 35, -60, 0]); c1 = sk.m2s([-10.25 + 35, 60, 0])
    T.sketch_rectangle(width_mm=abs(c1[0] - c0[0]), height_mm=abs(c1[1] - c0[1]), center_x_mm=(c0[0] + c1[0]) / 2, center_y_mm=(c0[1] + c1[1]) / 2)
    T.end_sketch(); T.extrude(depth_mm=5, merge=False)
    nb = newest_body(bl); print("strip body", nb)
    if nb: print(swx.set_color("#5C6B7A", transparency=0.2, body_name=nb))
    png(os.path.join(b, f"{name}_context.png"))
except Exception as e:
    print("context failed:", e)
T.close_document(discard_changes=True)
