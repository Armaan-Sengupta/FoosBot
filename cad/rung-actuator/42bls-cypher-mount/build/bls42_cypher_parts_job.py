# 42BLS linear-axis Studica Cypher MAX (75051) mount parts, run on the G15 via run_job.py.
# Frame (all three parts): origin = centre of the 42BLS rear-shaft end face, +Y = rearward (away from motor).
# Sources:
#   Cypher MAX: Studica STEP 75051-Base.STEP (from Armaan): hex bore 9.63 A/F (flats 4.81-4.82 from axis),
#     hub 12.0 long, housing 13.0 thick, 22.0 wide, axis 11.09 from one end / 31.41 from the connector end,
#     M3 clearance holes dia 3.2 on a 16 x 16 square centred on the axis (+2 more 24 below the axis).
#   42BLS04: JK42BLS04 / Altek datasheet: 42 x 42 body, L = 100.3, front shaft dia 5 x 22.
#   ASSUMED (not on either motor drawing): rear shaft dia 5 sticking out 6.5 from the rear face (Y -6.5),
#     no usable tapped holes on the rear face (so the bracket is a slip-on cap over the 42 x 42 body).
#   v2 (Armaan: also mount the S1 + its magnet): the hex adapter extends through the cap plate and carries the
#     ODrive MAG-DIA-N45SH-D6H5 (dia 6 x 5) at its tip; the cap plate grows to 70 x 70 and carries an ACC-HS04 +
#     S1 exactly like ACC-MP01 does on the M8325s (S1 PCB bottom = HS bottom + 5.20, S1 drawing; HS04 CAD needs login).
#     Air gap magnet -> MA702 face 1.5 (ODrive guide 0.5-3).
import os, re, math
import pythoncom, win32com.client
A = os.path.join(OUT, "asm"); os.makedirs(A, exist_ok=True)
P42 = os.path.join(OUT, "bls42_cypher_mount"); os.makedirs(os.path.join(P42, "build"), exist_ok=True)

def bbox():
    b = T.get_bounding_box(); print("BBOX", b); return b
def plane_y(off):
    if abs(off) < 1e-9: return "top"
    r = T.create_plane(offset_mm=abs(off), reference="top", flip=(off < 0))
    return re.search(r"'([^']+)'", r).group(1)
def plane_z(off):
    r = T.create_plane(offset_mm=abs(off), reference="front", flip=(off < 0))
    return re.search(r"'([^']+)'", r).group(1)
def hide_planes(m):
    f = call(m, "FirstFeature")
    while f is not None:
        if call(f, "GetTypeName2") == "RefPlane":
            m.ClearSelection2(True); f.Select2(False, 0); m.BlankRefGeom()
        f = call(f, "GetNextFeature")
    m.ClearSelection2(True)
def disc(dia, y_mid, depth, name):
    sk.start(plane=plane_y(y_mid)); sk.hole_pattern([(0, 0)], dia); sk.finish(name)
    return T.extrude(depth_mm=depth, end_condition="midplane")
def rect(w, y_mid, depth, name, inner=None):
    sk.start(plane=plane_y(y_mid)); sk.rect(-w/2, -w/2, w/2, w/2, centered=True)
    if inner: sk.rect(-inner/2, -inner/2, inner/2, inner/2, centered=True)
    sk.finish(name)
    return T.extrude(depth_mm=depth, end_condition="midplane")
def check_vol(expected, tol=1.0):
    v = info()["mass"]["volume_mm3"]; print("EXPECTED_VOL", round(expected, 2), "ACTUAL", round(v, 2))
    assert abs(v - expected) < tol, "volume mismatch vs hand calc"
def finish_part(path, color, stem=None, views=("isometric",)):
    print("AUDIT", sk.assert_all_defined())
    com_doc(hide_planes)
    print(swx.set_color(color))
    T.save_document(path=path, overwrite=True)
    if stem:
        d = os.path.dirname(path)
        T.export_document(formats=["step", "stl"], directory=d)
        png(os.path.join(d, "build", stem + ".png"))
    T.close_document()

# ---------------------------------------------------------------- Cypher MAX (vendor STEP -> SLDPRT)
print("CLOSE stale", com_sw(lambda app, _d=None: [app.CloseDoc(n) for n in ("Part45",)]))
REBUILD = not os.path.exists(os.path.join(A, "studica_cypher_max.SLDPRT"))
src = os.path.join(A, "studica_75051_cypher_max.step")
def load(app, _doc=None):
    err = win32com.client.VARIANT(pythoncom.VT_BYREF | pythoncom.VT_I4, 0)
    d = app.LoadFile4(src, "r", app.GetImportFileData(src), err)
    return (d is not None, err.value)
if REBUILD:
    print("IMPORT", com_sw(load))
    od = T.list_open_documents(); print(od)
    assert od["documents"][-1]["type"] == "Part" or any(d["type"] == "Part" and d["visible"] for d in od["documents"]), od
    b = bbox(); assert abs(b["size_mm"][0] - 22.0) < 0.05 and abs(b["size_mm"][2] - 13.0) < 0.05, b
    print(swx.set_color("#202024"))
    T.save_document(path=os.path.join(A, "studica_cypher_max.SLDPRT"), overwrite=True)
    T.close_document()

# ---------------------------------------------------------------- 42BLS04 approximation
L = 100.3; Y_REAR = -6.5
if not os.path.exists(os.path.join(A, "bls42_motor_approx.SLDPRT")):
    T.new_part()
    print(rect(42.0, Y_REAR - L/2, L, "SK_body"))
    print(disc(5.0, Y_REAR/2, -Y_REAR, "SK_rear_shaft_ASSUMED"))
    print(disc(5.0, Y_REAR - L - 11.0, 22.0, "SK_front_shaft"))
    b = bbox(); assert abs(b["min_mm"][1] - (Y_REAR - L - 22)) < 0.01 and abs(b["max_mm"][1]) < 0.01, b
    check_vol(42*42*L + math.pi*2.5**2*(6.5 + 22))
    finish_part(os.path.join(A, "bls42_motor_approx.SLDPRT"), "#3A3A40")

# ---------------------------------------------------------------- hex adapter (printed) + magnet carrier
AF = 9.45; H = AF/2; R = AF/math.sqrt(3)      # 3/8" hex 9.525 nominal; Cypher bore 9.63 -> 0.09/side clearance
Y_HUB0, HUB_L = -3.0, 12.0                    # Cypher housing bottom at Y -3.5 (3 mm for M3 nuts above the motor face)
Y_AD0 = -6.0                                  # 0.5 above the (assumed) motor rear face
BORE = 5.1; VENT = 1.5; RND = 9.0
CY_TOP = Y_HUB0 - 0.5 + 13.0                  # Cypher housing top face, Y 9.5
PT = 4.0; PLATE = 70.0                        # cap plate Y 9.5-13.5, 70 x 70 = ACC-HS04 footprint
HS_BOT = CY_TOP + PT                          # 13.5  ACC-HS04 bottom
PCB_BOT = HS_BOT + 5.20                       # 18.7  S1 PCB bottom (S1 drawing 19.75 - S1 CAD caps 14.55)
IC_FACE = PCB_BOT - 1.0                       # 17.7  MA702 face (S1 CAD: package 1.0 below the PCB bottom)
GAP = 1.5; MAG_L = 5.0; MAG_D = 6.1; POCKET = 3.0
Y_MAG = IC_FACE - GAP                         # 16.2 magnet face
Y_TIP = Y_MAG - MAG_L + POCKET                # 14.2 adapter tip (magnet sticks out 2.0)
EXT_D = 9.0                                   # through the dia 12 plate hole and the HS04 centre cut-out
T.new_part()
print(disc(RND, (Y_AD0 + Y_HUB0)/2, Y_HUB0 - Y_AD0, "SK_collar"))
sk.start(plane=plane_y(Y_HUB0 + HUB_L/2))
pts = [(H, R/2), (0, R), (-H, R/2), (-H, -R/2), (0, -R), (H, -R/2)]
sk.poly(pts); Q = [sk.pt(*p) for p in pts]
sk.same(sk.O, Q[1], "x"); sk.same(sk.O, Q[4], "x")
sk.along(sk.O, Q[0], "x", H); sk.along(sk.O, Q[2], "x", H)
for i, v in ((0, R/2), (1, R), (2, R/2), (3, R/2), (4, R), (5, R/2)):
    sk.along(sk.O, Q[i], "z", v)
sk.finish("SK_hex_3_8")
print(T.extrude(depth_mm=HUB_L, end_condition="midplane"))
Y_HEX1 = Y_HUB0 + HUB_L
print(disc(EXT_D, (Y_HEX1 + Y_TIP)/2, Y_TIP - Y_HEX1, "SK_magnet_stem"))
b = bbox(); assert abs(b["min_mm"][1] - Y_AD0) < 0.01 and abs(b["max_mm"][1] - Y_TIP) < 0.01, b
sk.holes([0, Y_AD0, 3.0], [(0, Y_AD0, 0)], BORE, through_all=False, depth=-Y_AD0, name="SK_shaft_bore")
sk.holes([0, Y_TIP, 3.8], [(0, Y_TIP, 0)], MAG_D, through_all=False, depth=POCKET, name="SK_magnet_pocket")
sk.holes([0, Y_TIP - POCKET, 2.0], [(0, Y_TIP - POCKET, 0)], VENT, through_all=True, name="SK_vent")
hexA = 3*math.sqrt(3)/2*R*R
check_vol(hexA*HUB_L + math.pi*(RND/2)**2*(Y_HUB0 - Y_AD0) + math.pi*(EXT_D/2)**2*(Y_TIP - Y_HEX1)
          - math.pi*(BORE/2)**2*(-Y_AD0) - math.pi*(MAG_D/2)**2*POCKET - math.pi*(VENT/2)**2*(Y_TIP - POCKET))
finish_part(os.path.join(P42, "bls42_cypher_hex_adapter.SLDPRT"), "#2A7FD4", stem="bls42_cypher_hex_adapter")

# ---------------------------------------------------------------- slip-on rear cap + S1/HS04 plate (printed)
WALL = 2.5; IN = 42.4; OUTW = IN + 2*WALL
Y_SKIRT0 = Y_REAR - 15.0                      # 15 mm grip on the motor body
WIN_W, WIN_Y0 = 24.0, Y_REAR                  # window for the Cypher's 31.4 tail + connector (and motor leads)
CB_D, CB_H = 6.5, 2.0                         # M3 button-head counterbores (head 1.65) under the HS04
T.new_part()
print(rect(OUTW, (Y_SKIRT0 + CY_TOP)/2, CY_TOP - Y_SKIRT0, "SK_skirt_outer"))
sk.start(plane="top"); sk.rect(-IN/2, -IN/2, IN/2, IN/2, centered=True); sk.finish("SK_pocket")   # own plane (coincident plane hung SW)
print(T.cut_extrude(depth_mm=-Y_SKIRT0, depth2_mm=-Y_SKIRT0))   # 21.5 both ways; plate added after
print(rect(PLATE, CY_TOP + PT/2, PT, "SK_plate"))
b = bbox(); assert abs(b["min_mm"][1] - Y_SKIRT0) < 0.01 and abs(b["max_mm"][1] - HS_BOT) < 0.01 and abs(b["size_mm"][0] - PLATE) < 0.01, b
yt = HS_BOT; fp = [0, yt, 30]
cy4 = [(8, yt, 8), (-8, yt, 8), (-8, yt, -8), (8, yt, -8)]
sk.holes(fp, cy4, CB_D, through_all=False, depth=CB_H, name="SK_cypher_cbore")
sk.holes(fp, cy4, 3.4, through_all=True, name="SK_cypher_M3")
sk.holes(fp, [(0, yt, 0)], 12.0, name="SK_centre")
sk.holes(fp, [(30, yt, 22), (-30, yt, 22), (-30, yt, -22), (30, yt, -22)], 2.5, name="SK_S1_M3_pilot")
zw = IN/2 + WALL/2
sk.start(plane=plane_z(zw))
sk.rect(-WIN_W/2, WIN_Y0, WIN_W/2, CY_TOP, centered=False, corner="ll")
sk.finish("SK_window")
print(T.cut_extrude(depth_mm=WALL, depth2_mm=WALL))
check_vol((OUTW**2 - IN**2)*(CY_TOP - Y_SKIRT0) + PLATE**2*PT - WIN_W*(CY_TOP - WIN_Y0)*WALL
          - 4*math.pi*1.7**2*PT - 4*math.pi*((CB_D/2)**2 - 1.7**2)*CB_H - math.pi*6**2*PT - 4*math.pi*1.25**2*PT)
finish_part(os.path.join(P42, "bls42_cypher_bracket.SLDPRT"), "#E8711A", stem="bls42_cypher_bracket")
print(T.list_open_documents())
