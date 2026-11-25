# Cognex In-Sight 3801M (IS3800 series) downward-looking mount for 3030 slot-8 extrusion.
# Plate top face (Y=8) sits on the beam underside; camera "bottom plate" (4x M3, 38.5 x 58.5) bolts to the
# underside through four 2 mm standoff bosses, lens pointing down. Plus-shaped so the beam can run along X or Z.
import os
name = "cognex_is3800_3030_mount"
T.new_part()
T.select_plane(plane="Top"); print(T.start_sketch())
T.sketch_rectangle(width_mm=110, height_mm=76); T.end_sketch(); print(T.extrude(depth_mm=8))
T.select_plane(plane="Top"); T.start_sketch()
T.sketch_rectangle(width_mm=30, height_mm=110); T.end_sketch(); print(T.extrude(depth_mm=8))
T.select_plane(plane="Top"); T.start_sketch()
for x in (-19.25, 19.25):
    for z in (-29.25, 29.25):
        T.sketch_circle(diameter_mm=8, center_x_mm=x, center_y_mm=z)
T.end_sketch(); print(T.extrude(depth_mm=2, reverse=True))
print(T.hole(centers=[[47,8,0],[-47,8,0],[0,8,47],[0,8,-47]], size="M6", fit="normal", through_all=True))
print(T.hole(centers=[[x,8,z] for x in (-19.25,19.25) for z in (-29.25,29.25)], size="M3", fit="normal",
             style="counterbore", through_all=True))
T.set_material(name="6061 Alloy")
d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
T.save_document(path=os.path.join(d, f"{name}.SLDPRT"), overwrite=True)
T.export_document(formats=["step"], directory=d)
png(os.path.join(d, f"{name}.png"))
print(info()); print(T.get_bounding_box()); print(T.get_feature_tree())
T.close_document()
