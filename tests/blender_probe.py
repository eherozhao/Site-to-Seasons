"""Run inside Blender on a built site.blend; prints one ``S2S_PROBE {json}``
line for tests/test_scene_blender.py.

    blender -b site.blend -P tests/blender_probe.py
"""

import json
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from s2s import plants as plants_mod  # noqa: E402
from s2s import render_task  # noqa: E402

scene = bpy.context.scene
plants = bpy.data.objects["Plants"]
mod = plants.modifiers["S2S Plants"]
names = [c.key for c in plants_mod.load_categories().values()]
category_of = [0] * len(plants.data.vertices)
plants.data.attributes["s2s_category"].data.foreach_get("value", category_of)
vigor = [0.0] * len(plants.data.vertices)
plants.data.attributes["s2s_vigor"].data.foreach_get("value", vigor)


def max_heights(form=None):
    """Tallest instance per category, from the evaluated Geometry Nodes;
    with ``form``, only instances of that form (e.g. "tuft")."""
    dg = bpy.context.evaluated_depsgraph_get()
    out = {}
    i = 0
    for inst in dg.object_instances:
        if not inst.is_instance or inst.parent is None or inst.parent.original != plants:
            continue
        if form is not None and f"_{form}_" not in inst.object.original.name:
            continue
        idx = inst.persistent_id[0]
        h = inst.matrix_world.to_scale().z
        key = names[category_of[idx]]
        out[key] = max(out.get(key, 0.0), h)
        i += 1
    return out


heights = {}
for years in (0, 3, 10):
    render_task._set_gn_input(mod, "growth_years", float(years))
    render_task._set_gn_input(mod, "season", 1)
    plants.update_tag()
    heights[str(years)] = max_heights()

per_season = {}
for i, season in enumerate(plants_mod.SEASONS):
    render_task._set_gn_input(mod, "growth_years", 10.0)
    render_task._set_gn_input(mod, "season", i)
    plants.update_tag()
    per_season[season] = max_heights("tuft")["perennial"]  # grasses; ferns stay evergreen

canopy = [v for v, c in zip(vigor, category_of) if names[c] == "canopy_tree"]
cam = scene.camera
terrain = bpy.data.objects["Terrain"]
origin = cam.location.copy()
hit, loc, *_ = terrain.ray_cast(origin, (0, 0, -1))

mat_faces = {}
for poly in terrain.data.polygons:
    name = terrain.data.materials[poly.material_index].name
    mat_faces[name] = mat_faces.get(name, 0) + 1
vl = scene.view_layers[0]


def layer_objects(view_layer):
    out = set()

    def walk(lc):
        if lc.exclude:
            return
        out.update(o.name for o in lc.collection.objects)
        for child in lc.children:
            walk(child)

    walk(view_layer.layer_collection)
    return sorted(out)

def instance_forms():
    dg = bpy.context.evaluated_depsgraph_get()
    out = {}
    for inst in dg.object_instances:
        if inst.is_instance and inst.parent is not None and inst.parent.original == plants:
            name = inst.object.original.name
            out[name] = out.get(name, 0) + 1
    return out


render_task._set_gn_input(mod, "growth_years", 10.0)
render_task._set_gn_input(mod, "season", 1)
plants.update_tag()
instances_by_form = instance_forms()


world_nodes = sorted({n.bl_idname for n in scene.world.node_tree.nodes})

result = {
    "objects": sorted(o.name for o in bpy.data.objects),
    "scene_camera": cam.name,
    "camera": {
        "type": cam.data.type,
        "lens": cam.data.lens,
        "height_above_ground": (origin.z - loc.z) if hit else None,
    },
    "gn_inputs": [it.name for it in mod.node_group.interface.items_tree if getattr(it, "in_out", "") == "INPUT"],
    "max_height_by_category": heights,
    "canopy_vigor": max(canopy),
    "perennial_height_by_season": per_season,
    "render": {
        "engine": scene.render.engine,
        "freestyle": scene.render.use_freestyle or any(v.use_freestyle for v in scene.view_layers),
        "transparent_max_bounces": scene.cycles.transparent_max_bounces,
        "view_transform": scene.view_settings.view_transform,
        "sun_angle_deg": __import__("math").degrees(bpy.data.objects["Sun"].data.angle),
        "compositor_nodes": sorted({n.bl_idname for n in scene.node_tree.nodes}),
        "foliage_pass_index": bpy.data.materials["S2S Foliage"].pass_index,
        "material_index_pass": scene.view_layers[0].use_pass_material_index,
        "id_mask_indices": [n.index for n in scene.node_tree.nodes if n.bl_idname == "CompositorNodeIDMask"],
        "mist_pass": vl.use_pass_mist,
        "line_thickness_mode": scene.render.line_thickness_mode,
    },
    "terrain_material_faces": mat_faces,
    "tree_meshes": {o.name: (o.data.name, len(o.data.polygons)) for o in bpy.data.collections["S2S Plant Forms"].all_objects
                    if "_tree_" in o.name or "_conifer_" in o.name},
    "forms": sorted(o.name for o in bpy.data.collections["S2S Plant Forms"].all_objects),
    "instances_by_form": instances_by_form,
    "world_nodes": world_nodes,
    "view_layers": {
        v.name: {"freestyle": v.use_freestyle, "samples": v.samples, "objects": layer_objects(v)}
        for v in scene.view_layers
    },
    "materials": {o.name: [m.name for m in o.data.materials] for o in bpy.data.objects if o.type == "MESH"},
}
print("S2S_PROBE " + json.dumps(result), flush=True)
