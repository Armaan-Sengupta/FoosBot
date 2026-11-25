# JAI GOX-2402M-USB (+ JCH-C118-0620C 6 mm lens) downward-looking mount for 3030 slot-8 extrusion.
# Model frame: Y up, beam underside at Y=0, beam axis along Z. Camera bolts to the +X face of the
# hanging plate (X=21) with the lens pointing down (-Y). Camera front (lens flange) face at Y=-63.5.
import os
name = "jai_gox2402_3030_mount"
FL_X0, FL_X1, FL_T = -15.0, 21.0, 8.0      # flange across beam (30 mm beam + plate), 8 mm thick
PT = 5.5                                    # hanging plate thickness
PX0 = FL_X1 - PT                            # 15.5
YF = -63.5                                  # camera front face / plate bottom
W = 60.0                                    # along beam
T.new_part()
T.select_plane(plane="Front"); print(T.start_sketch())
pts = [(FL_X0,0),(FL_X1,0),(FL_X1,YF),(PX0,YF),(PX0,-FL_T),(FL_X0,-FL_T),(FL_X0,0)]
for a,b in zip(pts, pts[1:]):
    T.sketch_line(x1_mm=a[0], y1_mm=a[1], x2_mm=b[0], y2_mm=b[1])
T.end_sketch(); print(T.extrude(depth_mm=W, end_condition="midplane"))
# Gusset web (full width) then cut the middle so only two 5 mm gussets remain at the ends
T.select_plane(plane="Front"); T.start_sketch()
g = [(PX0,-FL_T),(PX0-22,-FL_T),(PX0,-FL_T-22),(PX0,-FL_T)]
for a,b in zip(g, g[1:]):
    T.sketch_line(x1_mm=a[0], y1_mm=a[1], x2_mm=b[0], y2_mm=b[1])
T.end_sketch(); print(T.extrude(depth_mm=W, end_condition="midplane"))
T.select_plane(plane="Front"); T.start_sketch()
T.sketch_rectangle(width_mm=26, height_mm=26, center_x_mm=PX0-13, center_y_mm=-FL_T-13)
T.end_sketch(); print(T.cut_extrude(depth_mm=W/2-5, depth2_mm=W/2-5))
# 2x M6 clearance (6.6) into beam T-nuts, 30 mm apart along the beam, on the beam centreline
print(T.hole(centers=[[0,0,15],[0,0,-15]], size="M6", fit="normal", through_all=True))
# Camera bottom M3 pattern (JAI drawing): pair 20 mm apart at 12.5 mm from front face, third on CL at 36.2 mm
print(T.hole(centers=[[PX0,YF+12.5,10],[PX0,YF+12.5,-10],[PX0,YF+36.2,0]], size="M3", fit="normal", through_all=True))
mat = None
for m in ("PETG","PET","ABS"):
    try:
        T.set_material(name=m); mat = m; break
    except Exception as e:
        print("material", m, "failed:", e)
print("material set:", mat)
d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
T.save_document(path=os.path.join(d, f"{name}.SLDPRT"), overwrite=True)
T.export_document(formats=["step"], directory=d)
png(os.path.join(d, f"{name}.png"))
print(info()); print(T.get_bounding_box()); print(T.get_feature_tree())
T.close_document()
