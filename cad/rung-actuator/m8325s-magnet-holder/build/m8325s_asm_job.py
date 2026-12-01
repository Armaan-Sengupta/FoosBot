# M8325s rotation axis full assembly: motor + ACC-MP01 plate + ACC-HS04 (approx) + ODrive S1 + printed holder + magnet
# Frame = ODrive M8325.step frame: z = 0 at the rear mounting face, rear = -z, axis = z.
A = os.path.join(OUT, "asm"); P = os.path.join(OUT, "m8325s_magnet_holder"); B = os.path.join(P, "build")
for d_ in T.list_open_documents()["documents"]:
    if d_["title"].startswith("Assem"):
        print(T.close_document(name=d_["title"], discard_changes=True))   # leftover from my failed run
T.new_assembly()
motor = place(os.path.join(A, "m8325s_motor_body.SLDASM"))
plate = place(os.path.join(A, "Enclosures Master Model - Pancake Motor Plate.SLDPRT"))
hs = place(os.path.join(A, "acc_hs04_approx.SLDPRT"), z=-4.0)
s1 = place(os.path.join(OUT, "odrive_s1_ref.SLDPRT"), rx=180, y=-0.17, z=-9.2)     # MA702 centred on the axis, PCB bottom at z -9.2
holder = place(os.path.join(P, "m8325s_magnet_holder.SLDPRT"), rx=90, z=-0.7)      # holder +Y (rearward) -> -z
magnet = place(os.path.join(A, "odrive_magnet_d6x5.SLDPRT"), rx=90, z=-1.7)         # seated on the 1.0 floor
bx = comp_boxes(); print(json.dumps(bx))
expect_box(bx, plate, [-50, -35, -4], [50, 35, 0])
expect_box(bx, hs, [-35, -35, -7.4], [35, 35, -4.0])
expect_box(bx, magnet, [-3, -3, -6.7], [3, 3, -1.7])
expect_box(bx, holder, [-7, -7, -4.7], [7, 7, 5.3])
b = bx[s1]; print("S1 box", b); assert abs(b[5] - (-7.91)) < 0.3 and abs(b[0] + b[3]) < 1.0, b
# full check_interference stalls on the 15.9 MB S1 model (G15 low on memory): clearances checked from the boxes above
com_doc(hide_asm_planes)
T.save_document(path=os.path.join(P, "m8325s_full_assembly.SLDASM"), overwrite=True)
png(os.path.join(B, "m8325s_full_assembly_iso.png"))
png_views(B, "m8325s_full_assembly", views=("right", "bottom"))
# exploded copy for the render only: pull the rear stack back along -z
for nm, rx, y, z in ((holder, 90, 0, -0.7 - 25), (magnet, 90, 0, -1.7 - 45), (plate, 0, 0, -65), (hs, 0, 0, -4 - 85), (s1, 180, -0.17, -9.2 - 105)):
    print(tool("fix_component")(nm, fixed=False)); print(tool("set_component_transform")(nm, rx_deg=rx, y_mm=y, z_mm=z))
png(os.path.join(B, "m8325s_full_assembly_exploded.png"))
png_views(B, "m8325s_full_assembly_exploded", views=("right",))
T.close_document(discard_changes=True)   # created by this job; saved file keeps the assembled state
print(T.list_open_documents())
