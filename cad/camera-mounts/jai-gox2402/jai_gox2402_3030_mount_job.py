# JAI GOX-2402M-USB (+ JCH-C118-0620C 6 mm lens) downward-looking mount for 3030 slot-8 extrusion.
# Model frame: Y up, beam underside at Y=0, beam axis along Z. Camera bolts to the +X face of the
# hanging plate (X=21) with the lens pointing down (-Y). Camera front (lens flange) face at Y=-63.5.
# Every sketch is fully defined with design-intent dimensions (sketchkit); the job fails otherwise.
import os
import sketchkit as sk

name = "jai_gox2402_3030_mount"
BEAM_HALF = 15.0          # 3030 beam: flange starts at the beam's far edge
FL_W, FL_T = 36.0, 8.0    # flange width across beam (30 beam + 6 overhang), thickness
PT = 5.5                  # hanging plate thickness
DROP = 63.5               # beam face -> camera front (lens-mount) face
W = 60.0                  # along beam
FL_X0, FL_X1 = -BEAM_HALF, -BEAM_HALF + FL_W   # -15, 21
PX0 = FL_X1 - PT                                # 15.5
YF = -DROP
G = 22.0                  # gusset legs
GT = 5.0                  # gusset thickness (each end)
M6_PITCH = 30.0
CAM_PAIR_FROM_FRONT, CAM_PAIR_PITCH, CAM_THIRD_OFFSET = 12.5, 20.0, 23.7   # JAI bottom M3 pattern

d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
T.new_part()

# 1. L profile (Front plane): origin on the flange top edge, 15 mm from the beam-side end.
sk.start(plane="front")
sk.poly([(FL_X0, 0), (FL_X1, 0), (FL_X1, YF), (PX0, YF), (PX0, -FL_T), (FL_X0, -FL_T)])
sk.on(sk.O, sk.seg(0, 0))
sk.hdim(sk.O, sk.pt(FL_X0, 0), BEAM_HALF, text=(-8, 6))
sk.dist(sk.seg(10, 0), FL_W, text=(3, 10))
sk.dist(sk.seg(FL_X0, -FL_T / 2), FL_T, text=(FL_X0 - 8, -4))
sk.dist(sk.seg(FL_X1, -30), DROP, text=(FL_X1 + 10, -30))
sk.dist(sk.seg((PX0 + FL_X1) / 2, YF), PT, text=(18, YF - 8))
sk.finish("SK_L_profile")
T.extrude(depth_mm=W, end_condition="midplane")

# 2. Gusset web (Front plane), then relief cut leaving two 5 mm end gussets.
sk.start(plane="front")
sk.poly([(PX0, -FL_T), (PX0 - G, -FL_T), (PX0, -FL_T - G)])
sk.dist(sk.seg(PX0 - G / 2, -FL_T), G, text=(PX0 - G / 2, -FL_T + 5))
sk.dist(sk.seg(PX0, -FL_T - G / 2), G, text=(PX0 + 6, -FL_T - G / 2))
sk.hdim(sk.O, sk.pt(PX0, -FL_T), PX0, text=(8, 8))
sk.vdim(sk.O, sk.pt(PX0, -FL_T), FL_T, text=(25, -4))
sk.finish("SK_gusset")
T.extrude(depth_mm=W, end_condition="midplane")

sk.start(plane="front")
sk.rect(PX0 - 26, -FL_T - 26, PX0, -FL_T, corner="ur")
sk.finish("SK_gusset_relief")
T.cut_extrude(depth_mm=W / 2 - GT, depth2_mm=W / 2 - GT)

# 3. 2x M6 clearance (6.6) on the beam centreline, 30 mm apart, symmetric about the origin.
sk.holes([0, 0, M6_PITCH / 2], [[0, 0, M6_PITCH / 2], [0, 0, -M6_PITCH / 2]], 6.6, name="SK_M6_holes")

# 4. Camera M3 clearance (3.4): pair 20 mm apart at 12.5 mm from the lens face (= plate bottom edge),
#    third hole 23.7 mm further up on the centreline (36.2 mm from the lens face).
c0 = [PX0, YF + CAM_PAIR_FROM_FRONT, CAM_PAIR_PITCH / 2]
c1 = [PX0, YF + CAM_PAIR_FROM_FRONT, -CAM_PAIR_PITCH / 2]
c2 = [PX0, YF + CAM_PAIR_FROM_FRONT + CAM_THIRD_OFFSET, 0]
def place(cs):
    (x0, y0), (x1, y1), (x2, y2) = cs
    r = 1.7
    sk.dist(sk.seg(x0 + r, y0), 3.4)
    sk.rel("equal", sk.seg(x0 + r, y0), sk.seg(x1 + r, y1))
    sk.rel("equal", sk.seg(x0 + r, y0), sk.seg(x2 + r, y2))
    p0, p1, p2 = sk.pt(x0, y0), sk.pt(x1, y1), sk.pt(x2, y2)
    sk.dist(sk.edge(PX0, YF, 0), p0, CAM_PAIR_FROM_FRONT)       # from the lens-face edge
    sk.along(sk.O, p0, "z", CAM_PAIR_PITCH / 2)                 # pair symmetric about the origin plane
    sk.same(p0, p1, "y")
    sk.along(p0, p1, "z", CAM_PAIR_PITCH)
    sk.same(sk.O, p2, "z")                                      # third hole on the centreline
    sk.along(p1, p2, "y", CAM_THIRD_OFFSET)
sk.holes(c0, [c0, c1, c2], 3.4, name="SK_camera_M3_holes", place=place)

audit = sk.assert_all_defined()
for m in ("PETG", "PET", "ABS"):
    try:
        T.set_material(name=m); break
    except Exception as e:
        print("material", m, "failed:", e)
mp = info()
print(mp)
assert abs(mp["mass"]["volume_mm3"] - 37317.8) < 0.5, "volume changed vs the original design"
T.save_document(path=os.path.join(d, f"{name}.SLDPRT"), overwrite=True)
T.export_document(formats=["step"], directory=d)
png(os.path.join(d, f"{name}.png"))
print(T.get_feature_tree())
print("AUDIT", audit, "FALLBACK", sk.REPORT["fallback"])
T.close_document()
