# ODrive M8325s (prototype / 120KV Saite body) rear-shaft encoder-magnet holder, 3D printed (PETG/ASA).
# Holds one ODrive MAG-DIA-N45SH-D6H5 magnet (dia 6 x 5, diametric) on the motor's rear shaft so the S1's
# onboard MA702 reads it through the ACC-MP01 motor plate + ACC-HS04 heat spreader stack.
# Model frame: origin = centre of the rear shaft-end face; +Y = rearward (toward the S1); revolved about Y.
# Sources (all ODrive):
#   * ODrive M8325s STEP (Onshape publication, in repo cad/purchased-parts/m8325/M8325.step), body "Saite 8325 120kv":
#     rear shaft end face at z=-0.7 (0.7 proud of the mounting plane), flat to r=7.0 then R0.5;
#     centre bore dia 8.5 x 15.1 deep (= M10 tap-drill size; ODrive's own holder screws in with a dia-10 stub).
#     ODrive's production "Magnet Holder 8325 6mm": collar dia 14.5 (12 A/F flats) z -0.7..-3.5, neck dia 8 to z -4.7,
#     magnet pocket dia 6.1, magnet face at z -7.7.
#   * ACC-MP01 plate STEP (repo) + shop drawing: 4.0 thick, centre bore dia 16 in STEP (drawing says 15.000).
#   * ODrive S1 CAD (repo cad/purchased-parts/odrive-s1): MA702 package 3.1 x 3.1 x 0.95 on the PCB underside,
#     centred on the 60 x 44 M3 pattern; package face 1.0 below the PCB bottom.
#   * S1 shop drawing (S1 on ACC-HS04): 19.75 heat-spreader-bottom -> capacitor top; caps top is 14.55 above the
#     PCB bottom in the S1 CAD -> PCB bottom 5.20 above the heat-spreader bottom (= plate rear face).
#   => IC face at z = -(4.0 + 5.20 - 1.0) = -8.2, i.e. Y = 7.5 in this frame.
#   * ODrive magnetic-encoder guide: 0.5-3 mm magnet-to-IC gap, +/-0.5 mm alignment, non-ferromagnetic holder OK.
import os, math
import sketchkit as sk

name = "m8325s_magnet_holder"
STUB_D, STUB_L, STUB_CH = 8.2, 6.0, 0.5   # into the dia-8.5 shaft bore (glued); 0.3 diametral clearance
COLLAR_D, COLLAR_T = 14.0, 2.8            # seats on the shaft-end face; plate bore is 15/16 -> >=0.5 radial clearance
NECK_D, Y_TOP = 8.0, 4.0                  # same envelope as ODrive's holder (neck ends 4.7 behind mounting plane)
MAG_D, MAG_L = 6.1, 5.0                   # pocket for the dia-6.00 +/-0.05 magnet (0.1 glue clearance)
POCKET = 3.0                              # pocket depth -> 2.0 stickout
VENT_D = 1.5                              # through vent: air/glue escape, push-out hole
Y_IC = 7.5                                # S1 MA702 face (see header)
Y_MAG = Y_TOP - POCKET + MAG_L            # 6.0  magnet face
GAP = Y_IC - Y_MAG                        # 1.5  (guide: 0.5-3)
assert 0.5 <= GAP <= 3.0

PROFILE = [(VENT_D/2, -STUB_L), (STUB_D/2 - STUB_CH, -STUB_L), (STUB_D/2, -STUB_L + STUB_CH), (STUB_D/2, 0.0),
           (COLLAR_D/2, 0.0), (COLLAR_D/2, COLLAR_T), (NECK_D/2, COLLAR_T), (NECK_D/2, Y_TOP),
           (MAG_D/2, Y_TOP), (MAG_D/2, Y_TOP - POCKET), (VENT_D/2, Y_TOP - POCKET)]
P = [sk.pt(*p) for p in PROFILE]

def dims():
    sk.along(sk.O, P[0], "x", VENT_D/2)
    sk.along(sk.O, P[3], "x", STUB_D/2)
    sk.along(P[1], P[2], "x", STUB_CH); sk.along(P[1], P[2], "y", STUB_CH)
    sk.along(sk.O, P[4], "x", COLLAR_D/2)
    sk.along(sk.O, P[6], "x", NECK_D/2)
    sk.along(sk.O, P[8], "x", MAG_D/2)
    sk.same(sk.O, P[3], "y")
    sk.along(sk.O, P[1], "y", STUB_L)
    sk.along(P[4], P[5], "y", COLLAR_T)
    sk.along(sk.O, P[7], "y", Y_TOP)
    sk.along(P[9], P[8], "y", POCKET)

CTX = dict(mag=(MAG_D - 0.1, Y_TOP - POCKET, Y_MAG), ic=(3.1, Y_IC, Y_IC + 0.95),
           plate=(100.0, 70.0, 16.0, -0.7, 3.3), pcb=(66.0, 50.0, Y_IC + 1.0, Y_IC + 1.0 + 2.05),
           shaft=(15.0, 8.5, -8.0, 0.0))
COLOR = "#E8711A"

# ---------------------------------------------------------------- common build (both holders)
Y_MIN = min(p[1] for p in PROFILE); Y_MAX = max(p[1] for p in PROFILE)
d = os.path.join(OUT, name); b = os.path.join(d, "build"); os.makedirs(b, exist_ok=True)
T.new_part()
print("UNITS", com_doc(lambda m: (m.Extension.SetUserPreferenceInteger(263, 0, 5), m.Extension.GetUserPreferenceInteger(263, 0))))

sk.start(plane="front")                       # sketch x = model X (radius), sketch y = model Y (axis)
sk.poly(PROFILE)
sk.line(0.0, Y_MIN, 0.0, Y_MAX, construction=True)   # revolve axis = model Y
sk.on(sk.O, sk.seg(0.0, (Y_MIN + Y_MAX) / 2 + 0.37))
sk.same(sk.pt(0.0, Y_MIN), sk.pt(*[p for p in PROFILE if p[1] == Y_MIN][0]), "y")
sk.same(sk.pt(0.0, Y_MAX), sk.pt(*[p for p in PROFILE if p[1] == Y_MAX][0]), "y")
dims()
sk.finish("SK_profile")
print(T.revolve(angle_deg=360))

audit = sk.assert_all_defined()
print("AUDIT", audit, "FALLBACK", sk.REPORT["fallback"])
try:
    print(swx.set_color(COLOR))
except Exception as e:
    print("color failed:", e)

# Hand calc (Pappus): V = 2*pi * integral(x dA) over the closed profile
pts = PROFILE + [PROFILE[0]]
mx = 0.0
for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
    mx += (x1 * x1 + x1 * x2 + x2 * x2) * (y2 - y1) / 6.0
expected = 2 * math.pi * abs(mx)
mp = info(); print(mp)
vol = mp["mass"]["volume_mm3"]
print("EXPECTED_VOL", round(expected, 2), "ACTUAL", round(vol, 2))
assert abs(vol - expected) < 0.5, "volume mismatch vs hand calc"
print("BBOX", T.get_bounding_box())
try:
    print("CHECK", T.check_model())
except Exception as e:
    print("check_model failed:", e)

T.save_document(path=os.path.join(d, f"{name}.SLDPRT"), overwrite=True)
T.export_document(formats=["step", "stl"], directory=d)
png(os.path.join(b, f"{name}.png"))
png_views(b, name, views=("front", "top", "bottom"))
T.edit_sketch(name="SK_profile")
png(os.path.join(b, "SK_profile_fully_defined.png"), view="current")
T.end_sketch()
print(T.get_feature_tree())

# ---------------------------------------------------------------- context (NOT saved in the part)
def disc(dia, y0, y1, inner=0.0, rect=None):
    if abs(y0) > 1e-9:
        import re
        pl = re.search(r"'([^']+)'", T.create_plane(offset_mm=abs(y0), reference="top", flip=(y0 < 0))).group(1)
    else:
        pl = "Top"
    T.select_plane(plane=pl); T.start_sketch()
    if rect:
        T.sketch_rectangle(width_mm=rect[0], height_mm=rect[1], center_x_mm=0, center_y_mm=0)
    else:
        T.sketch_circle(diameter_mm=dia, center_x_mm=0, center_y_mm=0)
    if inner:
        T.sketch_circle(diameter_mm=inner, center_x_mm=0, center_y_mm=0)
    T.end_sketch()
    return T.extrude(depth_mm=y1 - y0, merge=False)
STYLE = []   # (rgb, transparency) per context body, in creation order
try:
    c = CTX
    disc(c["mag"][0], c["mag"][1], c["mag"][2]); STYLE.append(((0.78, 0.78, 0.82), 0.0))            # magnet
    disc(0, c["ic"][1], c["ic"][2], rect=(c["ic"][0], c["ic"][0])); STYLE.append(((0.05, 0.05, 0.05), 0.0))  # MA702
    s = c["shaft"]; disc(s[0], s[2], s[3], inner=s[1]); STYLE.append(((0.55, 0.55, 0.58), 0.55))     # shaft end
    if c.get("plate"):
        p = c["plate"]; disc(0, p[3], p[4], inner=p[2], rect=(p[0], p[1])); STYLE.append(((0.12, 0.12, 0.14), 0.75))
    if c.get("pcb"):
        p = c["pcb"]; disc(0, p[2], p[3], rect=(p[0], p[1])); STYLE.append(((0.05, 0.35, 0.12), 0.8))
    if c.get("motor"):
        m_ = c["motor"]; disc(0, m_[1], m_[2], rect=(m_[0], m_[0])); STYLE.append(((0.25, 0.25, 0.28), 0.7))
    def hide_planes(m):
        n = 0
        f = call(m, "FirstFeature")
        while f is not None:
            if call(f, "GetTypeName2") == "RefPlane":
                m.ClearSelection2(True); f.Select2(False, 0); m.BlankRefGeom(); n += 1
            f = call(f, "GetNextFeature")
        m.ClearSelection2(True)
        return n
    print("HIDDEN_PLANES", com_doc(hide_planes))
    names = com_doc(lambda m: [str(call(bd, "Name")) for bd in (m.GetBodies2(0, False) or ())])
    print("BODIES", names)
    for bn in names:   # body list order != creation order: map context bodies by their Boss-Extrude<k> name
        if bn.startswith("Boss-Extrude"):
            rgb, tr = STYLE[int(bn[len("Boss-Extrude"):]) - 1]
            print(swx.set_color(list(rgb), transparency=tr, body_name=bn))
        else:
            print(swx.set_color(COLOR, body_name=bn))
    png(os.path.join(b, f"{name}_context.png"))
    png_views(b, f"{name}_context", views=("front",))
except Exception as e:
    print("context failed:", e)
T.close_document(discard_changes=True)
