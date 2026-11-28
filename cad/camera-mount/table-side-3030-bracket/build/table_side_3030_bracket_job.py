# Table-side L bracket: holds a 3030 slot-8 upright flat against the foosball table's side wall,
# clamped under the two existing big hex bolts (replaces their ~26 mm washers). Extrusion sits on
# the LEFT of the bolt column (between the big bolts and the edge bolts), away from the rod.
# Model frame: wall plane = Front plane (XY), +Z out of the wall, +X toward the rod (right),
# +Y up. Origin = centre of the LOWER big bolt on the wall surface.
# Dimensions marked (photo) are estimated from Armaan's ruler photos (Nov 25), not calipered.
# One design for both a PETG/PLA first print and a 6061 CNC part (Protocase): 2.5D, min wall 5 mm,
# inside radius 3 mm, no undercuts.
import os
import sketchkit as sk

name = "table_side_3030_bracket"
BOLT_CC = 90.0        # (photo) c-c of the two big bolts, vertical
SLOT_TRAVEL = 3.0     # bolt slots: +/-1.5 mm on each hole -> fits 87..93 c-c
BOLT_D = 10.5         # 3/8"-16 ASTM A307 (head "307A SBY", ~9.5 mm measured): between close 10.3 / normal 10.7 fit
T_BASE = 6.0          # base plate under the bolt heads
X_RIGHT = 13.0        # bolt centre -> right edge (7.5 mm wall past the slot)
X_FL_IN = -12.0       # bolt centre -> flange inner face (9/16" head corner r8.25 clears the R3 fillet end at -9)
T_FL = 5.0            # flange thickness
EXT = 30.0            # 3030
Y_BOT, Y_TOP = -16.0, BOLT_CC + 16.0
H = Y_TOP - Y_BOT     # 122
M6_D, M6_TRAVEL = 6.6, 10.0
M6_Y = (30.0, 60.0)   # M6 slot centres (between the big bolt heads)
R_IN = 3.0
X_FL_OUT = X_FL_IN - T_FL   # -17 (extrusion's right face)

d = os.path.join(OUT, name); os.makedirs(os.path.join(d, "build"), exist_ok=True)
T.new_part()
# SW 2026 default template is IPS; force MMGS (swUnitSystem=263, swUnitSystem_MMGS=5) so dims read in mm.
print("UNITS", com_doc(lambda m: (m.Extension.SetUserPreferenceInteger(263, 0, 5), m.Extension.GetUserPreferenceInteger(263, 0))))

# 1. L profile on the Top plane (sketch x = model X, sketch y = -model Z), extruded along Y.
sk.start(plane="top")
A, B, C = (X_FL_OUT, 0), (X_RIGHT, 0), (X_RIGHT, -T_BASE)
D, E, F = (X_FL_IN, -T_BASE), (X_FL_IN, -EXT), (X_FL_OUT, -EXT)
sk.poly([A, B, C, D, E, F])
sk.on(sk.O, sk.seg(0, 0))                                         # origin on the wall face
sk.hdim(sk.O, sk.pt(*B), X_RIGHT, text=(6, 6))                    # bolt -> right edge
sk.dist(sk.seg(-5, 0), X_RIGHT - X_FL_OUT, text=(-5, 10))         # 30 overall width
sk.dist(sk.seg(X_RIGHT, -T_BASE / 2), T_BASE, text=(X_RIGHT + 8, -3))
sk.dist(sk.seg(X_FL_OUT, -EXT / 2), EXT, text=(X_FL_OUT - 10, -15))   # flange depth = 3030
sk.dist(sk.seg(X_FL_OUT + T_FL / 2, -EXT), T_FL, text=(X_FL_OUT + 2, -EXT - 8))
sk.finish("SK_L_profile")
T.extrude(depth_mm=Y_TOP, depth2_mm=-Y_BOT)

# 2. Inside corner fillet R3 (CNC end-mill friendly, also stiffens the print).
T.fillet(radius_mm=R_IN, edge_points=[[X_FL_IN, 45.0, T_BASE]])

# 3. Big-bolt slots (vertical, 11 wide, 3 travel): end circles in two sketches + web rectangles.
FACE_BASE = [5.0, 45.0, T_BASE]
h = SLOT_TRAVEL / 2
sk.holes(FACE_BASE, [[0, -h, T_BASE], [0, BOLT_CC - h, T_BASE]], BOLT_D, name="SK_bolt_slot_ends_low")
sk.holes(FACE_BASE, [[0, h, T_BASE], [0, BOLT_CC + h, T_BASE]], BOLT_D, name="SK_bolt_slot_ends_high")
sk.start(face=FACE_BASE)
for yc in (0.0, BOLT_CC):
    p0 = sk.m2s([-BOLT_D / 2, yc - h, T_BASE]); p1 = sk.m2s([BOLT_D / 2, yc + h, T_BASE])
    sk.rect(p0[0], p0[1], p1[0], p1[1], anchor=sk.O, corner="ll")
sk.finish("SK_bolt_slot_webs")
T.cut_extrude(through_all=True)

# 4. M6 slots through the flange for T-nuts in the extrusion's side slot (slot centre 15 mm off the wall).
FACE_FL = [X_FL_IN, 45.0, 22.0]
m = M6_TRAVEL / 2
ZC = EXT / 2
sk.holes(FACE_FL, [[X_FL_IN, M6_Y[0] - m, ZC], [X_FL_IN, M6_Y[1] - m, ZC]], M6_D, name="SK_M6_slot_ends_low")
sk.holes(FACE_FL, [[X_FL_IN, M6_Y[0] + m, ZC], [X_FL_IN, M6_Y[1] + m, ZC]], M6_D, name="SK_M6_slot_ends_high")
sk.start(face=FACE_FL)
for yc in M6_Y:
    p0 = sk.m2s([X_FL_IN, yc - m, ZC - M6_D / 2]); p1 = sk.m2s([X_FL_IN, yc + m, ZC + M6_D / 2])
    sk.rect(p0[0], p0[1], p1[0], p1[1], anchor=sk.O, corner="ll")
sk.finish("SK_M6_slot_webs")
T.cut_extrude(through_all=True)

audit = sk.assert_all_defined()
print("AUDIT", audit, "FALLBACK", sk.REPORT["fallback"])
T.set_material(name="6061 Alloy")
try:
    print(swx.set_color("#A9ADB2"))  # plain aluminium grey (Armaan: "just grey")
except Exception as e:
    print("color failed:", e)

import math
gross = (X_RIGHT - X_FL_OUT) * H * T_BASE + T_FL * H * (EXT - T_BASE)
bolt = 2 * (math.pi * (BOLT_D / 2) ** 2 + BOLT_D * SLOT_TRAVEL) * T_BASE
m6 = 2 * (math.pi * (M6_D / 2) ** 2 + M6_D * M6_TRAVEL) * T_FL
fil = (1 - math.pi / 4) * R_IN ** 2 * H
expected = gross - bolt - m6 + fil
mp = info(); print(mp)
vol = mp["mass"]["volume_mm3"]
print("EXPECTED_VOL", round(expected, 1), "ACTUAL", round(vol, 1))
assert abs(vol - expected) < 1.0, "volume mismatch vs hand calc"
print("BBOX", T.get_bounding_box())
try:
    print("CHECK", T.check_model())
except Exception as e:
    print("check_model failed:", e)

T.save_document(path=os.path.join(d, f"{name}.SLDPRT"), overwrite=True)
T.export_document(formats=["step", "stl"], directory=d)
b = os.path.join(d, "build")
png(os.path.join(b, f"{name}.png"))
png_views(b, name, views=("front", "top", "right"))
for skn in ("SK_L_profile", "SK_bolt_slot_webs"):
    T.edit_sketch(name=skn)
    png(os.path.join(b, f"{skn}_fully_defined.png"), view="current")
    T.end_sketch()
print(T.get_feature_tree())

# Context render (NOT saved in the part): 3030 stub, bolt heads, edge bolt washer, rod bumper + rod.
# Envelope positions are photo estimates.
def ctx_rect(w, hh, cx, cy, depth):
    T.select_plane(plane="Front"); T.start_sketch()
    T.sketch_rectangle(width_mm=w, height_mm=hh, center_x_mm=cx, center_y_mm=cy)
    T.end_sketch(); return T.extrude(depth_mm=depth, merge=False)
def ctx_circ(dia, cx, cy, depth):
    T.select_plane(plane="Front"); T.start_sketch()
    T.sketch_circle(diameter_mm=dia, center_x_mm=cx, center_y_mm=cy)
    T.end_sketch(); return T.extrude(depth_mm=depth, merge=False)
try:
    ctx_rect(EXT, 300, X_FL_OUT - EXT / 2, 110, EXT)        # 3030 upright stub (left of flange)
    ctx_circ(16.5, 0, 0, T_BASE + 6.5)                     # big bolt heads (9/16" hex across corners)
    ctx_circ(16.5, 0, BOLT_CC, T_BASE + 6.5)
    ctx_circ(20.0, -58.0, BOLT_CC + 5, 8)                  # edge bolt + washer (photo)
    ctx_circ(59.0, 92.0, BOLT_CC + 150, 10)                # rod bumper (photo, nearest estimate)
    ctx_circ(16.0, 92.0, BOLT_CC + 150, 120)               # rod
    png(os.path.join(b, f"{name}_context.png"))
    png(os.path.join(b, f"{name}_context_front.png"), view="front")
except Exception as e:
    print("context failed:", e)
T.close_document(discard_changes=True)
