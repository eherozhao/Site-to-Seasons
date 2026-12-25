"""Generate the tree models in assets/plants/ with Sapling Tree Gen.

    blender -b --factory-startup -P scripts/make_tree_assets.py -- --sapling-zip add-on-sapling-tree-gen-v0.3.6.zip

Sapling Tree Gen 0.3.6 (GPL-2.0-or-later, extensions.blender.org) is not
installed: the zip is checked against SAPLING_SHA256, unpacked into a
temporary folder and registered for this run only. Each tree in TREES is
grown from one of Sapling's presets with a fixed seed, its branch curves are
turned into a mesh, and the mesh is normalised to what scene.py expects of a
plant form: base at the origin, 1 m across and 1 m tall (the Geometry Nodes
scale it to the plant's spread and height). Faces carry ``s2s_part`` (1 for
the quarter of the leaves that take the accent colour, else 0; the wood is
material index 1) and ``s2s_rand`` (one value per leaf, so the
foliage material drops leaves by season), the same attributes as
s2s.forms. Each tree is saved as assets/plants/<key>.blend holding one mesh
object named ``S2S_tree_<key>``. Run it once; the .blend files are committed
and the scene build never needs Sapling or the network.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import sys
import tempfile
import zipfile
from pathlib import Path

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "assets" / "plants"
SAPLING_SHA256 = "49a1c484cd1cf535901f65f1425f06812bbef6c329a6cb1eb741b35c8ea17c06"
SAPLING_URL = ("https://extensions.blender.org/download/sha256:" + SAPLING_SHA256
               + "/add-on-sapling-tree-gen-v0.3.6.zip")

# key: (Sapling preset, overrides). Seeds and resolution are fixed so a rerun
# gives the same trees; resolutions are lowered to keep each file small.
TREES = {
    # Fuller crowns than the presets, as in reference photos.
    "birch": ("white_birch", {"seed": 4, "bevelRes": 0, "resU": 2, "curveRes": (6, 4, 3, 1),
                              "leaves": 30, "leafScale": 0.26}),
    "maple": ("small_maple", {"seed": 7, "bevelRes": 0, "resU": 2, "curveRes": (6, 4, 3, 1),
                              "leaves": 48, "leafScale": 0.22}),
    "vine_maple": ("japanese_maple", {"seed": 2, "bevelRes": 0, "resU": 2, "curveRes": (8, 4, 2, 1), "leaves": -4}),
    # A dense evergreen backdrop: more and larger needle clusters than the preset.
    "douglas_fir": ("douglas_fir", {"seed": 5, "bevelRes": 0, "resU": 2, "curveRes": (6, 3, 2, 1),
                                    "leaves": 60, "leafScale": 0.4, "branches": (0, 90, 18, 10)}),
    "vine_maple_b": ("japanese_maple", {"seed": 13, "bevelRes": 0, "resU": 2, "curveRes": (8, 4, 2, 1), "leaves": -4,
                                       "baseSplits": 3}),
}
ACCENT_SHARE = 0.25
SKIP = ("limitImport", "presetName", "chooseSet", "overwrite", "leafDupliObj")


def _args(argv):
    ap = argparse.ArgumentParser(prog="make_tree_assets.py")
    ap.add_argument("--sapling-zip", type=Path, required=True, help=f"from {SAPLING_URL}")
    return ap.parse_args(argv[argv.index("--") + 1 :] if "--" in argv else [])


def _sapling(zip_path: Path, into: Path):
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    if digest != SAPLING_SHA256:
        raise SystemExit(f"{zip_path}: sha256 {digest}, expected {SAPLING_SHA256}")
    pkg = into / "sapling_tree_gen"
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(pkg)
    sys.path.insert(0, str(into))
    import sapling_tree_gen

    sapling_tree_gen.register()
    return pkg


def _grow(pkg: Path, preset: str, overrides: dict):
    text = (pkg / "presets" / f"{preset}.py").read_text()
    props = ast.literal_eval(text[text.index("{") :])
    for k in SKIP:
        props.pop(k, None)
    props.update(showLeaves=True, do_update=True, useArm=False, makeMesh=False, bevel=True, **overrides)
    before = set(bpy.data.objects)
    bpy.ops.curve.tree_add(**props)
    new = [o for o in bpy.data.objects if o not in before]
    tree = next(o for o in new if o.type == "CURVE")
    leaves = next(o for o in new if o.type == "MESH")
    return tree, leaves


def _arrays(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    m = obj.evaluated_get(dg).to_mesh()
    verts = np.empty(len(m.vertices) * 3)
    m.vertices.foreach_get("co", verts)
    verts = verts.reshape(-1, 3) @ np.array(obj.matrix_world)[:3, :3].T + np.array(obj.matrix_world)[:3, 3]
    faces = [tuple(p.vertices) for p in m.polygons]
    obj.evaluated_get(dg).to_mesh_clear()
    return verts, faces


def build(key: str, pkg: Path) -> Path:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    preset, overrides = TREES[key]
    tree, leaves = _grow(pkg, preset, overrides)
    wv, wf = _arrays(tree)
    lv, lf = _arrays(leaves)
    verts = np.vstack([wv, lv])
    faces = wf + [tuple(i + len(wv) for i in f) for f in lf]
    wood = np.r_[np.ones(len(wf), bool), np.zeros(len(lf), bool)]
    # Normalise: base centre at the origin, 1 m across the widest axis, 1 m tall.
    base = verts[: len(wv)][np.argmin(verts[: len(wv), 2])]
    verts[:, :2] -= base[:2]
    verts[:, 2] -= verts[:, 2].min()
    verts[:, :2] /= 2 * np.abs(verts[:, :2]).max()
    verts[:, 2] /= verts[:, 2].max()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    name = f"S2S_tree_{key}"
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], [list(f) for f in faces])
    mesh.update()
    mesh.polygons.foreach_set("material_index", wood.astype(np.int32))
    mesh.polygons.foreach_set("use_smooth", wood)
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
    # A quarter of the leaves take the season's accent colour (spring bloom,
    # fall berries); the rest the foliage colour.
    part = np.where(wood, 0.0, (rng.random(len(faces)) < ACCENT_SHARE).astype(float))
    for attr, values in (("s2s_part", part), ("s2s_rand", np.where(wood, 0.0, rng.random(len(faces))))):
        a = mesh.attributes.new(attr, "FLOAT", "FACE")
        a.data.foreach_set("value", values.astype(np.float32))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    mesh["s2s_source"] = f"Sapling Tree Gen 0.3.6, preset {preset}, {overrides}"
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{key}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)
    print(f"s2s tree: {key}: {int(wood.sum())} wood + {int((~wood).sum())} leaf faces, "
          f"{out.stat().st_size / 1e6:.1f} MB -> {out.relative_to(REPO)}", flush=True)
    return out


def main(argv) -> int:
    a = _args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        pkg = _sapling(a.sapling_zip, Path(tmp))
        for key in TREES:
            build(key, pkg)
    for p in sorted(OUT.glob("*.blend1")):
        p.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
