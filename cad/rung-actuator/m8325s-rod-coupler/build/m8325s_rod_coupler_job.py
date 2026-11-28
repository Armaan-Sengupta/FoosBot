# M8325s -> foosball rod coupler (3D printed, PETG).
# Face-drives the rod from the ODrive M8325s rotor face (M3 on a 31 mm circle + 3 mm locating pin)
# and grabs the 5/8" rod with a cross bolt through the rod's existing through-threaded handle hole.
# Model frame: origin = motor axis on the motor's top face; +Y along the rod (away from the motor);
# the coupler's flange sits on the motor face (Y = 0).
# Inputs:
#   ROD_OD 15.875 (0.625") - Armaan, Discord #rod-coupling, Nov 25 2026 ("15.85mm or 0.625 inches ... I'd use that")
#   handle hole: threaded all the way through, centre ~40 mm from the rod end (Armaan, same thread)
#   M8325s face: M3 on dia 31 mm circle, dia 3 x 6 mm locating pin (ODrive shop page); hole COUNT = 4 is
#   unverified (from our motor-selection note) - check on Solomon's prototype motors.
#   Handle-hole bolt: ~4.77 mm dia (Armaan, Nov 25) -> #10 class (pitch 24 vs 32 unknown; irrelevant for clearance).
import os, math
import sketchkit as sk

name = "m8325s_rod_coupler"
ROD_OD = 15.875
BORE_CLR = 0.25            # diametral print clearance on the rod bore (PETG, slip fit)
BORE_D = ROD_OD + BORE_CLR # 16.125
HUB_D = 24.0               # kept inside the M3 counterbores (r 12.25) so heads drop in from above
FL_D, FL_T = 46.0, 8.0     # flange on the motor face
FLOOR = 2.0                # material between flange top and the rod end
INSERT = 50.0              # rod insertion depth (rod end -> hub top)
HOLE_FROM_END = 40.0       # handle-hole centre from the rod end (Armaan: "roughly 4cm")
CROSS_D = 5.3              # #10 bolt (Armaan measured ~4.77 mm): 0.201" normal-fit clearance + print allowance
BC_D, M3_D, CB_D, CB_DEPTH = 31.0, 3.4, 6.5, 3.5
PIN_D, PIN_DEPTH = 3.3, 7.0  # pocket for the 3 x 6 mm locating pin
FIL_R, CH = 0.5, 0.8

Y_FLOOR = FL_T + FLOOR                 # 10: rod end sits here
Y_TOP = Y_FLOOR + INSERT               # 60
Y_CROSS = Y_FLOOR + HOLE_FROM_END      # 50
R_BC = BC_D / 2

d = os.path.join(OUT, name); os.makedirs(os.path.join(d, "build"), exist_ok=True)
T.new_part()
print("UNITS", com_doc(lambda m: (m.Extension.SetUserPreferenceInteger(263, 0, 5), m.Extension.GetUserPreferenceInteger(263, 0))))

# 1. Flange on the Top plane (extrudes +Y)
sk.start(plane="top")
sk.hole_pattern([(0.0, 0.0)], FL_D, sk.O)
sk.finish("SK_flange")
T.extrude(depth_mm=FL_T)

# 2. Hub on the flange top
FACE_FL = [14.0, FL_T, 14.0]
sk.start(face=FACE_FL)
sk.hole_pattern([sk.m2s([0, FL_T, 0])], HUB_D, sk.O)
sk.finish("SK_hub")
T.extrude(depth_mm=Y_TOP - FL_T)

# 3. Root fillet hub/flange (small: keeps the counterbore drop-in path clear)
T.fillet(radius_mm=FIL_R, edge_points=[[HUB_D / 2, FL_T, 0]])

# 4. Rod bore from the hub top, down to the floor
sk.holes([0, Y_TOP, (BORE_D / 2 + HUB_D / 2) / 2], [[0, Y_TOP, 0]], BORE_D, through_all=False,
         depth=Y_TOP - Y_FLOOR, name="SK_rod_bore")

# 5. Locating-pin pocket in the motor face
sk.holes([20.0, 0, 0], [[0, 0, 0]], PIN_D, through_all=False, depth=PIN_DEPTH, name="SK_pin_pocket")

# 6. 4x M3 clearance + counterbores on the 31 mm circle
C4 = [[R_BC, FL_T, 0], [0, FL_T, R_BC], [-R_BC, FL_T, 0], [0, FL_T, -R_BC]]
sk.holes(FACE_FL, C4, M3_D, name="SK_M3_clearance")
sk.holes(FACE_FL, C4, CB_D, through_all=False, depth=CB_DEPTH, name="SK_M3_counterbore")

# 7. Cross-bolt hole (along X) at the handle-hole height, through both hub walls
sk.start(plane="right")
sk.hole_pattern([sk.m2s([0, Y_CROSS, 0])], CROSS_D, sk.O)
sk.finish("SK_cross_bolt")
T.cut_extrude(depth_mm=HUB_D, depth2_mm=HUB_D)

# 8. Lead-in chamfers on the hub top
T.chamfer(distance_mm=CH, edge_points=[[BORE_D / 2, Y_TOP, 0]])
T.chamfer(distance_mm=CH, edge_points=[[HUB_D / 2, Y_TOP, 0]])

audit = sk.assert_all_defined()
print("AUDIT", audit, "FALLBACK", sk.REPORT["fallback"])

try:
    print(swx.set_color("#A0A4A8"))   # grey
except Exception as e:
    print("color failed:", e)

# Hand calc
pi = math.pi
ri, ro, a = BORE_D / 2, HUB_D / 2, CROSS_D / 2
def wall_len(z):  # chord length through the annulus wall on one side at height offset z
    zi = math.sqrt(max(ri * ri - z * z, 0.0)); zo = math.sqrt(ro * ro - z * z)
    return zo - zi
N = 20000; cross = 0.0
for i in range(N):
    z = -a + (i + 0.5) * 2 * a / N
    cross += 2 * math.sqrt(a * a - z * z) * 2 * wall_len(z) * (2 * a / N)
k = (10 - 3 * pi) / (3 * (4 - pi))
fil = 2 * pi * (ro + FIL_R * k) * (1 - pi / 4) * FIL_R ** 2
ch_in = 2 * pi * (ri + CH / 3) * CH * CH / 2
ch_out = 2 * pi * (ro - CH / 3) * CH * CH / 2
m3 = 4 * (pi * (CB_D / 2) ** 2 * CB_DEPTH + pi * (M3_D / 2) ** 2 * (FL_T - CB_DEPTH))
expected = (pi * (FL_D / 2) ** 2 * FL_T + pi * ro ** 2 * (Y_TOP - FL_T) + fil
            - pi * ri ** 2 * (Y_TOP - Y_FLOOR) - pi * (PIN_D / 2) ** 2 * PIN_DEPTH - m3 - cross - ch_in - ch_out)
mp = info(); print(mp)
vol = mp["mass"]["volume_mm3"]
print("EXPECTED_VOL", round(expected, 1), "ACTUAL", round(vol, 1), "CROSS", round(cross, 1))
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
for skn in ("SK_flange", "SK_hub", "SK_rod_bore", "SK_M3_clearance", "SK_cross_bolt"):
    T.edit_sketch(name=skn)
    png(os.path.join(b, f"{skn}_fully_defined.png"), view="current")
    T.end_sketch()
print(T.get_feature_tree())

# Context render (NOT saved in the part): M8325s envelope below, 5/8" rod in the bore, cross bolt.
def ctx_circ_top(dia, depth, reverse=False):
    T.select_plane(plane="Top"); T.start_sketch()
    T.sketch_circle(diameter_mm=dia, center_x_mm=0, center_y_mm=0)
    T.end_sketch(); return T.extrude(depth_mm=depth, reverse=reverse, merge=False)
try:
    ctx_circ_top(92.0, 46.5, reverse=True)                  # M8325s body (dia 92, 46.5 tall)
    T.select_plane(plane="Top"); T.start_sketch()
    T.sketch_circle(diameter_mm=ROD_OD, center_x_mm=0, center_y_mm=0)
    T.end_sketch(); T.extrude(depth_mm=Y_TOP + 120, depth2_mm=0, merge=False)  # rod (starts at Y=0 here; context only)
    T.select_plane(plane="Right"); T.start_sketch()
    sp = sk.m2s([0, Y_CROSS, 0])
    T.sketch_circle(diameter_mm=4.8, center_x_mm=sp[0], center_y_mm=sp[1])
    T.end_sketch(); T.extrude(depth_mm=17, depth2_mm=17, merge=False)          # cross bolt
    png(os.path.join(b, f"{name}_context.png"))
except Exception as e:
    print("context failed:", e)
T.close_document(discard_changes=True)
