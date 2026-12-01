# 42BLS linear axis + Studica Cypher MAX full assembly (frame: origin = rear-shaft end, +Y rearward)
A = os.path.join(OUT, "asm"); P = os.path.join(OUT, "bls42_cypher_mount"); B = os.path.join(P, "build")
for d_ in T.list_open_documents()["documents"]:
    if d_["title"].startswith("Assem"):
        print(T.close_document(name=d_["title"], discard_changes=True))   # leftover from my failed run
T.new_assembly()
motor = place(os.path.join(A, "bls42_motor_approx.SLDPRT"))
adapter = place(os.path.join(P, "bls42_cypher_hex_adapter.SLDPRT"), ry=90)        # hex flats to match the Cypher bore
cypher = place(os.path.join(A, "studica_cypher_max.SLDPRT"), rx=90, x=-4.25, y=-10.563, z=7.8)
bracket = place(os.path.join(P, "bls42_cypher_bracket.SLDPRT"))
bx = comp_boxes(); print(json.dumps(bx))
expect_box(bx, cypher, [-11.0, -3.5, -11.09], [11.0, 9.5, 31.41], tol=0.1)
expect_box(bx, adapter, [-5.456, -6.0, -4.725], [5.456, 9.0, 4.725])
print("INTERFERENCE", tool("check_interference")())
print(tool("list_components")())
com_doc(hide_asm_planes)
T.save_document(path=os.path.join(P, "bls42_cypher_full_assembly.SLDASM"), overwrite=True)
png(os.path.join(B, "bls42_cypher_full_assembly_iso.png"))
png_views(B, "bls42_cypher_full_assembly", views=("front", "right"))
# exploded copy for the render only (not saved): pull parts apart along +Y
print(tool("fix_component")(adapter, fixed=False)); print(tool("set_component_transform")(adapter, y_mm=20, ry_deg=90))
print(tool("fix_component")(cypher, fixed=False)); print(tool("set_component_transform")(cypher, rx_deg=90, x_mm=-4.25, y_mm=-10.563 + 40, z_mm=7.8))
print(tool("fix_component")(bracket, fixed=False)); print(tool("set_component_transform")(bracket, y_mm=75))
png(os.path.join(B, "bls42_cypher_full_assembly_exploded.png"))
png_views(B, "bls42_cypher_full_assembly_exploded", views=("right",))
T.close_document(discard_changes=True)   # assembly created by this job; the saved file keeps the assembled state
print(T.list_open_documents())
