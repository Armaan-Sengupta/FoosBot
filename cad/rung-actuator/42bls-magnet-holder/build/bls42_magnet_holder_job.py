# NEMA17 42BLS (42BLS04 etc.) rear-shaft encoder-magnet holder, 3D printed (PETG/ASA).
# Holds one ODrive MAG-DIA-N45SH-D6H5 magnet (dia 6 x 5, diametric) on a dia-5 shaft end for an S1 onboard MA702.
# Model frame: origin = centre of the shaft-end face; +Y = away from the motor; revolved about Y.
# Sources: 42BLS shaft dia 5 (-0.012) - JKongmotor JK42BLS04 outline + Altek 42BLS datasheet (front shaft only:
#   neither drawing shows a rear shaft, Solomon thinks they have one; ASSUMED rear shaft = dia 5, >= 6.5 stickout).
#   Magnet: ODrive shop (dia 6 x 5 +/-0.05, N45SH). Gap rule: ODrive magnetic-encoder guide (0.5-3 mm).
#   The S1-to-42BLS bracket is NOT designed yet: it must put the MA702 face 1.5 mm past the magnet (Y = 7.5).
import os, math
import sketchkit as sk

name = "bls42_magnet_holder"
BORE_D, BORE_L, BORE_CH = 5.1, 6.0, 0.4   # slip + glue on the dia-5 shaft (0.1 diametral clearance), lead-in
OD = 11.0
FLOOR = 1.0                               # plastic between the steel shaft end and the magnet
MAG_D, MAG_L, POCKET = 6.1, 5.0, 3.0      # 2.0 stickout
VENT_D = 1.5
Y_TOP = FLOOR + POCKET                    # 4.0
Y_MAG = Y_TOP - POCKET + MAG_L            # 6.0
GAP = 1.5; Y_IC = Y_MAG + GAP             # 7.5 target IC face (bracket to suit)

PROFILE = [(BORE_D/2 + BORE_CH, -BORE_L), (OD/2, -BORE_L), (OD/2, Y_TOP), (MAG_D/2, Y_TOP),
           (MAG_D/2, FLOOR), (VENT_D/2, FLOOR), (VENT_D/2, 0.0), (BORE_D/2, 0.0), (BORE_D/2, -BORE_L + BORE_CH)]
P = [sk.pt(*p) for p in PROFILE]

def dims():
    sk.along(sk.O, P[1], "x", OD/2)
    sk.along(sk.O, P[3], "x", MAG_D/2)
    sk.along(sk.O, P[5], "x", VENT_D/2)
    sk.along(sk.O, P[7], "x", BORE_D/2)
    sk.along(P[8], P[0], "x", BORE_CH); sk.along(P[0], P[8], "y", BORE_CH)
    sk.same(sk.O, P[6], "y")
    sk.along(sk.O, P[1], "y", BORE_L)
    sk.along(sk.O, P[2], "y", Y_TOP)
    sk.along(sk.O, P[4], "y", FLOOR)

CTX = dict(mag=(MAG_D - 0.1, FLOOR, Y_MAG), ic=(3.1, Y_IC, Y_IC + 0.95),
           plate=None, pcb=None, shaft=(5.0, 0.0, -14.0, 0.0), motor=(42.0, -24.0, -6.5))
COLOR = "#2A7FD4"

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
