# Prep parts for the full-assembly renders (run on the G15 via run_job.py).
# 1) M8325s motor body (ODrive M8325.step as imported in the repo SLDASM; leads, connector,
#    ODrive magnet holder + magnet dropped) -> m8325s_motor_body.SLDASM
# 2) ACC-HS04 heat spreader APPROXIMATION from the S1 drawing (70 x 70 outline with ear notches,
#    dia 4.3 M4 clearance at 60 x 60, S1 M3 pattern 60 x 44). Thickness 3.4 is a pixel estimate and
#    the centre cut-out (dia 16 here, = ACC-MP01 bore) is ASSUMED: ODrive's Onshape CAD needs a login.
# 3) ODrive magnet MAG-DIA-N45SH-D6H5, dia 6 x 5 (ODrive shop listing).
#    (42BLS part dropped: the linear axis now uses a Studica Cypher MAX, see README).
import os, re, math
import pythoncom, win32com.client
A = os.path.join(OUT, "asm"); os.makedirs(A, exist_ok=True)

def bbox():
    b = T.get_bounding_box(); print("BBOX", b); return b

def plane_y(off):
    """Plane parallel to Top at model Y = off (mm)."""
    if abs(off) < 1e-9:
        return "top"
    r = T.create_plane(offset_mm=abs(off), reference="top", flip=(off < 0))
    return re.search(r"'([^']+)'", r).group(1)

def hide_planes(m):
    f = call(m, "FirstFeature")
    while f is not None:
        if call(f, "GetTypeName2") == "RefPlane":
            m.ClearSelection2(True); f.Select2(False, 0); m.BlankRefGeom()
        f = call(f, "GetNextFeature")
    m.ClearSelection2(True)

# ---------------------------------------------------------------- 1) M8325s motor body
# ODrive's M8325.step (repo cad/purchased-parts/m8325/M8325.SLDASM, SolidWorks import with virtual parts):
# suppress ODrive's own magnet holder + magnet (replaced by our holder) and the leads + connector
# (they run straight back through the plate in the STEP; real leads get dressed sideways).
print(T.open_document(path=os.path.join(A, "M8325_odrive.SLDASM")))
DROP = ("Magnet", "Part 2", "Part 3", "Part 4", "Part 5", "Part 6", "LCC40")
def suppress(m):
    out = []
    for c in (m.GetComponents(False) or ()):
        nm = str(call(c, "Name2")); leaf = nm.split("/")[-1]
        if leaf.startswith(DROP) and nm.count("/") == 1:
            out.append((nm, c.SetSuppression2(0)))
    call(m, "EditRebuild3")
    return out
for r in com_doc(suppress): print("SUPPRESSED", r)
T.save_document(path=os.path.join(A, "m8325s_motor_body.SLDASM"), overwrite=True)
T.close_document()
# ---------------------------------------------------------------- 2) ACC-HS04 approximation
HS_T = 3.4
T.new_part()
sk.start(plane="front")
P = [(-35,-35),(-26,-35),(-26,-25),(26,-25),(26,-35),(35,-35),(35,35),(26,35),(26,25),(-26,25),(-26,35),(-35,35)]
sk.poly(P); Q = [sk.pt(*p) for p in P]
for i, v in ((0,35),(1,26),(4,26),(6,35),(8,26),(10,26)):
    sk.along(sk.O, Q[i], "x", v)
for i, v in ((0,35),(2,25),(5,35),(6,35),(8,25),(11,35)):
    sk.along(sk.O, Q[i], "y", v)
sk.finish("SK_outline")
print(T.extrude(depth_mm=HS_T, reverse=True))
b = bbox(); assert abs(b["min_mm"][2] + HS_T) < 1e-3, b
z_face = -HS_T
sk.holes([10, 10, z_face], [(30,30,z_face),(-30,30,z_face),(-30,-30,z_face),(30,-30,z_face)], 4.3, name="SK_M4_clear")
sk.holes([10, 10, z_face], [(30,22,z_face),(-30,22,z_face),(-30,-22,z_face),(30,-22,z_face)], 3.4, name="SK_S1_M3")
sk.holes([10, 10, z_face], [(0,0,z_face)], 16.0, name="SK_centre_ASSUMED")
print("AUDIT", sk.assert_all_defined())
print(swx.set_color("#B8BCC4"))
print(info()["mass"]); bbox()
T.save_document(path=os.path.join(A, "acc_hs04_approx.SLDPRT"), overwrite=True)
T.close_document()

# ---------------------------------------------------------------- 3) magnet (axis = +Y, y 0..5)
T.new_part()
sk.start(plane="top"); sk.hole_pattern([(0, 0)], 6.0); sk.finish("SK_magnet")
print(T.extrude(depth_mm=5.0))
b = bbox()
print("AUDIT", sk.assert_all_defined())
print(swx.set_color("#C8C8D2"))
T.save_document(path=os.path.join(A, "odrive_magnet_d6x5.SLDPRT"), overwrite=True)
T.close_document()
