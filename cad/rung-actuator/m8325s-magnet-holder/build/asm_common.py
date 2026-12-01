# shared helpers for the full-assembly render jobs (run on the G15 via run_job.py)
import os, re, json
def comp_boxes():
    def f(m):
        out = {}
        for c in (m.GetComponents(True) or ()):
            b = c.GetBox(False, False)
            out[str(call(c, "Name2"))] = [round(v * 1000, 2) for v in b]
        return out
    return com_doc(f)
def tool(n):
    try:
        return getattr(T, n)
    except AttributeError:
        return getattr(swx, n)
def place(path, rx=0.0, ry=0.0, rz=0.0, x=0.0, y=0.0, z=0.0):
    r = T.insert_component(path=path); print(r)
    nm = re.search(r"Component '([^']+)' inserted", str(r)).group(1)
    print(tool("set_component_transform")(nm, x_mm=x, y_mm=y, z_mm=z, rx_deg=rx, ry_deg=ry, rz_deg=rz))
    print(tool("fix_component")(nm, fixed=True))
    return nm
def expect_box(boxes, nm, lo, hi, tol=0.1):
    b = boxes[nm]
    ok = all(abs(b[i] - lo[i]) < tol and abs(b[i + 3] - hi[i]) < tol for i in range(3))
    print("BOX", nm, b, "OK" if ok else f"EXPECTED {lo} {hi}")
    assert ok, f"{nm} placed wrong"
def hide_asm_planes(m):
    f = call(m, "FirstFeature")
    while f is not None:
        if call(f, "GetTypeName2") == "RefPlane":
            m.ClearSelection2(True); f.Select2(False, 0); m.BlankRefGeom()
        f = call(f, "GetNextFeature")
    m.ClearSelection2(True)
