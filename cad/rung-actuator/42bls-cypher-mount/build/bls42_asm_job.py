# 42BLS linear axis + Studica Cypher MAX + ODrive S1 (on ACC-HS04) + magnet full assembly
# frame: origin = rear-shaft end, +Y rearward. Transform tool: rx=+90 maps part +z -> +Y, rx=-90 maps part -z -> +Y.
A = os.path.join(OUT, "asm"); P = os.path.join(OUT, "bls42_cypher_mount"); B = os.path.join(P, "build")
for d_ in T.list_open_documents()["documents"]:
    if d_["title"].startswith("Assem"):
        print(T.close_document(name=d_["title"], discard_changes=True))   # leftover from my failed run
T.new_assembly()
motor = place(os.path.join(A, "bls42_motor_approx.SLDPRT"))
adapter = place(os.path.join(P, "bls42_cypher_hex_adapter.SLDPRT"), ry=90)        # hex flats to match the Cypher bore
cypher = place(os.path.join(A, "studica_cypher_max.SLDPRT"), rx=90, x=-4.25, y=-10.563, z=7.8)
bracket = place(os.path.join(P, "bls42_cypher_bracket.SLDPRT"))
magnet = place(os.path.join(A, "odrive_magnet_d6x5.SLDPRT"), y=11.2)                  # seated in the 3.0 pocket, face Y 16.2
hs = place(os.path.join(A, "acc_hs04_approx.SLDPRT"), rx=-90, y=13.5)               # on the cap plate, Y 13.5-16.9
s1 = place(os.path.join(OUT, "odrive_s1_ref.SLDPRT"), rx=90, y=18.7, z=-0.17)       # PCB bottom Y 18.7, MA702 on axis, face Y 17.7
bx = comp_boxes(); print(json.dumps(bx))
expect_box(bx, cypher, [-11.0, -3.5, -11.09], [11.0, 9.5, 31.41], tol=0.1)
expect_box(bx, adapter, [-5.456, -6.0, -4.725], [5.456, 14.2, 4.725])
expect_box(bx, bracket, [-35, -21.5, -35], [35, 13.5, 35], tol=0.1)
expect_box(bx, magnet, [-3, 11.2, -3], [3, 16.2, 3])
expect_box(bx, hs, [-35, 13.5, -35], [35, 16.9, 35], tol=0.1)
b = bx[s1]; print("S1 BOX", b); assert abs(b[1] - 17.41) < 0.1 and abs(b[4] - 33.25) < 0.2, "S1 placed wrong"
print("AIR_GAP magnet face 16.2 -> MA702 face", round(18.7 - 1.0 - 16.2, 2))
print("S1 underside vs HS top", round(b[1] - 16.9, 2))
# full check_interference stalls on the 15.9 MB S1 model (G15 low on memory): run it with the S1 suppressed
# (motor, adapter, Cypher, bracket, magnet, HS04) and check the S1 by its box (its underside vs HS top / magnet).
def s1_supp(state):
    def f(m):
        for c in (m.GetComponents(True) or ()):
            if str(call(c, "Name2")) == s1: c.SetSuppression2(state)
        call(m, "EditRebuild3")
    com_doc(f)
s1_supp(0)
try:
    print("INTERFERENCE (S1 suppressed)", tool("check_interference")())
except Exception as e:
    print("INTERFERENCE failed:", e)
s1_supp(2)
print(tool("list_components")())
com_doc(hide_asm_planes)
T.save_document(path=os.path.join(P, "bls42_cypher_full_assembly.SLDASM"), overwrite=True)
png(os.path.join(B, "bls42_cypher_full_assembly_iso.png"))
png_views(B, "bls42_cypher_full_assembly", views=("front", "right"))
# exploded copy for the render only (not saved): pull parts apart along +Y
print(tool("fix_component")(adapter, fixed=False)); print(tool("set_component_transform")(adapter, y_mm=20, ry_deg=90))
print(tool("fix_component")(cypher, fixed=False)); print(tool("set_component_transform")(cypher, rx_deg=90, x_mm=-4.25, y_mm=-10.563 + 40, z_mm=7.8))
print(tool("fix_component")(bracket, fixed=False)); print(tool("set_component_transform")(bracket, y_mm=75))
print(tool("fix_component")(magnet, fixed=False)); print(tool("set_component_transform")(magnet, y_mm=11.2 + 80))
print(tool("fix_component")(hs, fixed=False)); print(tool("set_component_transform")(hs, rx_deg=-90, y_mm=13.5 + 90))
print(tool("fix_component")(s1, fixed=False)); print(tool("set_component_transform")(s1, rx_deg=90, y_mm=18.7 + 100, z_mm=-0.17))
png(os.path.join(B, "bls42_cypher_full_assembly_exploded.png"))
png_views(B, "bls42_cypher_full_assembly_exploded", views=("right",))
T.close_document(discard_changes=True)   # assembly created by this job; the saved file keeps the assembled state
print(T.list_open_documents())
