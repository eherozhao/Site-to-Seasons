"""Render the baked Sand3D models one by one: python -m s2s.sand3d gallery.

    blender -b --factory-startup -P scripts/sand3d_gallery.py -- --cache DIR --specs gallery.json --out DIR

For every entry of ``--specs`` (s2s.sand3d.gallery_specs): an empty scene
with a neutral grey ground, the same sun and sky, the baked mesh at its
display size (``height_m`` tall, ``width_m`` across), a 1 m scale bar in
black and white 10 cm blocks, and a label in the frame's top left. Two
cameras: eye level (1.6 m, 35 mm, far enough to frame it) and a three-quarter
view 35 degrees from above. Writes ``<out>/<key>_eye.png`` and
``<key>_above.png`` (960 x 640, Cycles, 32 samples).

The leaves, flowers and bark take flat stand-in colours (a mid green, a red
accent, a brown bark; rocks a mid grey), not a style's seasonal colours: the
point is the model's shape and its bake.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2s import sand3d  # noqa: E402
from s2s.blender_cli import run_script, script_args  # noqa: E402

LEAF, ACCENT, BARK, ROCK, GROUND = "#4a6438", "#b0483a", "#6b5848", "#8a877f", "#a7a69f"
RES = (960, 640)
SAMPLES = 32


def _lin(h: str):
    def f(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return tuple(f(int(h[i:i + 2], 16) / 255) for i in (1, 3, 5)) + (1.0,)


def _flat(name: str, color: str, rough: float = 0.7):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = _lin(color)
    b.inputs["Roughness"].default_value = rough
    return m


def _leaf_material():
    """Leaves green, ``s2s_part`` 1 faces the accent colour."""
    m = bpy.data.materials.new("Gallery Leaf")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_type = "GEOMETRY"
    attr.attribute_name = "s2s_part"
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs[6].default_value = _lin(LEAF)
    mix.inputs[7].default_value = _lin(ACCENT)
    nt.links.new(attr.outputs["Fac"], mix.inputs["Factor"])
    nt.links.new(mix.outputs[2], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.6
    return m


def _scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = SAMPLES
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = RES
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "AgX"
    w = bpy.data.worlds.new("Gallery Sky")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = _lin("#dfe6ea")
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.9
    sc.world = w
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy = 3.5
    sun.data.angle = math.radians(2.0)
    sun.rotation_euler = (math.radians(45), 0.0, math.radians(35))
    sc.collection.objects.link(sun)
    return sc


def _mesh_object(sc, name, verts, faces, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    sc.collection.objects.link(o)
    return o


def _box(x0, y0, x1, y1, z1):
    v = [(x, y, z) for z in (0.0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return v, f


def _scale_bar(sc, x, y):
    black, white = _flat("Bar Black", "#151515"), _flat("Bar White", "#f2f2f2")
    for i in range(10):
        v, f = _box(x + 0.1 * i, y, x + 0.1 * (i + 1), y + 0.06, 0.03)
        _mesh_object(sc, f"Bar{i}", v, f, black if i % 2 == 0 else white)


def _label(sc, cam, text: str):
    """White text with a dark plate in the frame's top left, parented to the camera."""
    cu = bpy.data.curves.new("Label", "FONT")
    cu.body = text
    cu.size = 0.022
    cu.align_x = "LEFT"
    o = bpy.data.objects.new("Label", cu)
    em = bpy.data.materials.new("Label Ink")
    em.use_nodes = True
    nt = em.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (1, 1, 1, 1)
    e.inputs["Strength"].default_value = 1.0
    nt.links.new(e.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    cu.materials.append(em)
    sc.collection.objects.link(o)
    o.parent = cam
    half_w = 0.5 * 36.0 / cam.data.lens  # at 1 m in front of the lens
    half_h = half_w * RES[1] / RES[0]
    o.location = (-half_w + 0.02, half_h - 0.045, -1.0)
    plate = _mesh_object(sc, "Plate", [(-half_w, half_h - 0.06, -1.001), (half_w, half_h - 0.06, -1.001),
                                       (half_w, half_h, -1.001), (-half_w, half_h, -1.001)], [(0, 1, 2, 3)],
                         _flat("Plate", "#202020"))
    plate.parent = cam
    for x in (o, plate):
        x.visible_shadow = False


def _camera(sc, eye, target, name):
    cam = bpy.data.objects.new(name, bpy.data.cameras.new(name))
    cam.data.lens = 35.0
    cam.data.sensor_width = 36.0
    cam.data.clip_start = 0.05
    cam.location = eye
    d = [t - e for t, e in zip(target, eye)]
    cam.rotation_euler = (math.atan2(math.hypot(d[0], d[1]), -d[2]), 0.0, math.atan2(d[1], d[0]) - math.pi / 2)
    sc.collection.objects.link(cam)
    sc.camera = cam
    return cam


def render_one(spec: dict, cache: Path, out: Path) -> None:
    key = spec["key"]
    sc = _scene()
    _mesh_object(sc, "Ground", [(-200, -200, 0), (200, -200, 0), (200, 200, 0), (-200, 200, 0)], [(0, 1, 2, 3)],
                 _flat("Ground", GROUND, 0.9))
    path = sand3d.baked_path(cache, key)
    name = f"S2S_s3d_{key}"
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        dst.meshes = [m for m in src.meshes if m == name]
    me = dst.meshes[0]
    if spec["kind"] == "rock":
        me.materials.append(_flat("Gallery Rock", ROCK, 0.85))
    else:
        me.materials.append(_leaf_material())
        me.materials.append(_flat("Gallery Bark", BARK, 0.8))
    obj = bpy.data.objects.new(name, me)
    h, w = float(spec["height_m"]), float(spec["width_m"])
    if spec["kind"] == "rock":
        h = w * float(me.get("s2s_aspect", 0.6))
    obj.scale = (w, w, h)
    sc.collection.objects.link(obj)
    _scale_bar(sc, 0.15, -0.5 * w - 0.3)  # in front of the model, toward both cameras
    size = max(h, w, 0.4)
    fov = 2 * math.atan(0.5 * 36.0 / 35.0 * RES[1] / RES[0])
    d = 1.25 * size / (2 * math.tan(fov / 2)) + 0.5 * w
    views = {
        "eye": ((0.0, -d, min(1.6, max(0.3, 0.6 * h))), (0.0, 0.0, 0.45 * h)),
        "above": ((0.75 * d, -0.75 * d, 0.45 * h + 1.06 * d * math.tan(math.radians(35))), (0.0, 0.0, 0.4 * h)),
    }
    for view, (eye, tgt) in views.items():
        cam = _camera(sc, eye, tgt, f"Cam_{view}")
        _label(sc, cam, spec["label"])
        sc.render.filepath = str(out / f"{key}_{view}.png")
        bpy.ops.render.render(write_still=True)
        for o in [o for o in sc.objects if o.parent == cam] + [cam]:
            bpy.data.objects.remove(o)
    print(f"s2s gallery: {key}", flush=True)


def main(argv=None) -> int:
    argv = sys.argv if argv is None else argv
    ap = argparse.ArgumentParser(prog="sand3d_gallery.py")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--specs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(script_args(argv))
    a.out.mkdir(parents=True, exist_ok=True)
    for spec in json.loads(a.specs.read_text()):
        render_one(spec, a.cache, a.out)
    return 0


if __name__ == "__main__":
    run_script(main)
