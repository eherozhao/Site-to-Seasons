"""Run inside Blender on a site.blend built with --buildings; prints
one ``S2S_PROBE {json}`` line for tests/test_scene_blender.py.

    blender -b site.blend -P tests/blender_probe_hood.py
"""

import json
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from s2s import render_task  # noqa: E402

scene = bpy.context.scene
plants = bpy.data.objects["Plants"]
mod = plants.modifiers["S2S Plants"]
n_plan = len(plants.data.vertices) - int(scene["s2s_neighbour_trees"])


def neighbour_heights():
    """Heights of the instances of the neighbours' trees (the last points)."""
    dg = bpy.context.evaluated_depsgraph_get()
    out = {}
    for inst in dg.object_instances:
        if inst.is_instance and inst.parent is not None and inst.parent.original == plants:
            idx = inst.persistent_id[0]
            if idx >= n_plan:
                out[idx] = round(inst.matrix_world.to_scale().z, 4)
    return out


heights = {}
for years in (0, 10):
    render_task._set_gn_input(mod, "growth_years", float(years))
    plants.update_tag()
    heights[str(years)] = neighbour_heights()
b = bpy.data.objects["Buildings"]
ctx = bpy.data.objects["Context"]
terrain = bpy.data.objects["Terrain"]
print(
    "S2S_PROBE "
    + json.dumps(
        {
            "buildings_faces": len(b.data.polygons),
            "buildings_materials": [m.name for m in b.data.materials],
            "buildings_attributes": sorted(a.name for a in b.data.attributes if a.name.startswith("s2s_")),
            "context_materials": sorted(
                {ctx.data.materials[p.material_index].name for p in ctx.data.polygons}
            ),
            "terrain_materials": sorted(
                {terrain.data.materials[p.material_index].name for p in terrain.data.polygons}
            ),
            "neighbour_trees": int(scene["s2s_neighbour_trees"]),
            "heights": heights,
        }
    ),
    flush=True,
)
