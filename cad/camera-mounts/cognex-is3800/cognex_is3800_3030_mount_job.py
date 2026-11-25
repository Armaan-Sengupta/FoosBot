# Cognex In-Sight 3801M (IS3800 series) downward-looking mount for 3030 slot-8 extrusion.
# Plate top face (Y=8) sits on the beam underside; the camera's bottom plate (4x M3, 38.5 x 58.5)
# bolts to the underside through four 2 mm standoff bosses, lens pointing down. Plus-shaped so the
# beam can run along X or Z. Model frame: Y up; Top-plane sketch x = model X, sketch y = model -Z.
# Every sketch is fully defined with design-intent dimensions (sketchkit); the job fails otherwise.
import os
import sketchkit as sk

name = "cognex_is3800_3030_mount"
PL_T = 8.0                       # plate thickness
ARM_X = (110.0, 76.0)            # plate arm along X: length (X) x width (Z)
ARM_Z = (30.0, 110.0)            # plate arm along Z: width (X) x length (Z)
CAM_PX, CAM_PZ = 38.5, 58.5      # IS3800 bottom M3 pattern (X x Z), centred on the origin
BOSS_D, BOSS_H = 8.0, 2.0
M6_R = 47.0                      # M6 slot holes 47 mm from centre on each arm
M6_D, M3_D = 6.6, 3.4
CB_D, CB_DEPTH = 6.5, 3.3        # M3 socket-head counterbore

d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
T.new_part()


def pattern4(centers_model, dia):
    """4 circles on a rectangular pattern centred on the origin, in the open sketch:
    one diameter dim + equal; one hole placed from the origin by half-pitches, then the
    pitches along X and Z, with alignment relations for the rest."""
    cs = [sk.m2s(c) for c in centers_model]
    for c in cs:
        sk.circle(c[0], c[1], dia)
    r = dia / 2
    first = sk.seg(cs[0][0] + r, cs[0][1])
    sk.dist(first, dia)
    for c in cs[1:]:
        sk.rel("equal", first, sk.seg(c[0] + r, c[1]))
    p = [sk.pt(*c) for c in cs]
    (x0, _, z0), (x1, _, _), (_, _, z2), _ = centers_model
    sk.along(sk.O, p[0], "x", abs(x0))
    sk.along(sk.O, p[0], "z", abs(z0))
    sk.same(p[0], p[1], "z"); sk.along(p[0], p[1], "x", abs(x1 - x0))
    sk.same(p[0], p[2], "x"); sk.along(p[0], p[2], "z", abs(z2 - z0))
    sk.same(p[1], p[3], "x"); sk.same(p[2], p[3], "z")


# 1. Plus-shaped plate: two rectangles centred on the origin, 8 mm up (+Y) from the Top plane.
for nm, (w, h) in (("SK_plate_arm_X", ARM_X), ("SK_plate_arm_Z", ARM_Z)):
    sk.start(plane="top")
    sk.rect(-w / 2, -h / 2, w / 2, h / 2, centered=True)
    sk.finish(nm)
    T.extrude(depth_mm=PL_T)

# 2. Four Ø8 x 2 standoff bosses on the camera pattern, downward (-Y).
cam = [[-CAM_PX / 2, 0, -CAM_PZ / 2], [CAM_PX / 2, 0, -CAM_PZ / 2],
       [-CAM_PX / 2, 0, CAM_PZ / 2], [CAM_PX / 2, 0, CAM_PZ / 2]]
sk.start(plane="top")
pattern4(cam, BOSS_D)
sk.finish("SK_camera_bosses")
T.extrude(depth_mm=BOSS_H, reverse=True)

TOP = [40.0, PL_T, 0.0]          # a point on the plate top face, clear of every hole

# 3. 4x M6 clearance (6.6) on the arm centrelines, 47 mm from the centre.
sk.start(face=TOP)
m6 = [[M6_R, PL_T, 0], [-M6_R, PL_T, 0], [0, PL_T, M6_R], [0, PL_T, -M6_R]]
cs = [sk.m2s(c) for c in m6]
for c in cs:
    sk.circle(c[0], c[1], M6_D)
first = sk.seg(cs[0][0] + M6_D / 2, cs[0][1])
sk.dist(first, M6_D)
for c in cs[1:]:
    sk.rel("equal", first, sk.seg(c[0] + M6_D / 2, c[1]))
p = [sk.pt(*c) for c in cs]
for q, ax_on, ax_off in ((p[0], "z", "x"), (p[1], "z", "x"), (p[2], "x", "z"), (p[3], "x", "z")):
    sk.same(sk.O, q, ax_on)
    sk.along(sk.O, q, ax_off, M6_R)
sk.finish("SK_M6_holes")
T.cut_extrude(through_all=True)

# 4. 4x M3 counterbore (Ø6.5 x 3.3 from the top face) + Ø3.4 through, on the camera pattern.
top_cam = [[c[0], PL_T, c[2]] for c in cam]
sk.start(face=TOP)
pattern4(top_cam, CB_D)
sk.finish("SK_M3_counterbores")
T.cut_extrude(depth_mm=CB_DEPTH)

sk.start(face=TOP)
pattern4(top_cam, M3_D)
sk.finish("SK_M3_holes")
T.cut_extrude(through_all=True)

audit = sk.assert_all_defined()
T.set_material(name="6061 Alloy")
mp = info()
print(mp)
assert abs(mp["mass"]["volume_mm3"] - 73666.0) < 0.5, "volume changed vs the original design"
T.save_document(path=os.path.join(d, f"{name}.SLDPRT"), overwrite=True)
T.export_document(formats=["step"], directory=d)
png(os.path.join(d, f"{name}.png"))
print(T.get_bounding_box()); print(T.get_feature_tree())
print("AUDIT", audit, "FALLBACK", sk.REPORT["fallback"])
T.close_document()
