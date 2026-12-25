"""Bake the Sand3D OpenUSD files into plant forms.

    python -m s2s.sand3d bake          # = blender -b --factory-startup -P scripts/bake_sand3d.py -- --cache DIR

Reads ``<cache>/s2s-sand3d/usda/<key>.usda`` (``python -m s2s.sand3d fetch``)
with Blender's own USD importer: the sand3d library itself needs Blender 4.3
or later (it uses ``BMLayerAccessFace.bool``), and this project uses 4.2 LTS. For
each asset of plants/sand3d.yaml it:

1. drops the ground patch and props the vignette stands on (materials soil,
   sand, snow, moss, and the copper, metal and light of lanterns and plaques;
   for a plant also any rock, and the grass when the plant has leaves of its
   own), so only the plant or the stone is left;
2. sorts the faces into the parts scene.py's plant material reads: wood
   (bark; material index 1), foliage (leaf, or grass for a grass) and accent
   (flowers: velvet, plastic, petal, bloom; ``s2s_part`` 1). A plant with no
   flower material gets ACCENT_SHARE of its leaves accent (the Sapling
   trees' quarter reads as a red or gold shrub on these denser models). ``s2s_rand`` is one value per leaf element, so the foliage
   material drops whole leaves by season as it does for every form;
3. brings it under the asset's ``max_triangles``: when there are many leaf
   elements, a random share of them is kept, each grown a little about its
   own centre so the crown stays as full; the wood, and leaves in a few big
   meshes, are decimated (collapse);
4. normalises it as scene.py expects of a form: base centre (the lowest wood,
   else the footprint centre) at the origin, 1 m across the widest axis, 1 m
   tall, and saves ``<cache>/s2s-sand3d/baked/<key>.blend`` holding one mesh
   ``S2S_s3d_<key>``, with ``report.json`` beside it (triangles before and
   after, bytes, what was dropped). Deterministic for a given file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2s import sand3d  # noqa: E402
from s2s.blender_cli import run_script, script_args  # noqa: E402

DROP = ("soil", "sand", "snow", "moss", "copper", "painted_metal", "light", "metal", "water", "glass")
WOOD = ("bark", "wood")
ACCENT = ("velvet", "plastic", "petal", "bloom", "flower")
ACCENT_SHARE = 0.06  # leaves that take the accent (berries, catkins) when the model has no flower material
THIN_MIN_ELEMENTS = 50
THIN_MAX_TRIS = 120  # mean triangles per leaf element at most: small cards and needle fans are thinned, big meshes decimated
WOOD_SHARE = 0.3  # of the budget, at most, for the wood
MAX_GROW = 1.6


def _material(o) -> str:
    m = o.data.materials[0].name if o.data.materials and o.data.materials[0] else "none"
    return re.sub(r"__.*", "", m).lower()


def _arrays(o):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = o.evaluated_get(dg)
    m = ev.to_mesh()
    v = np.empty(len(m.vertices) * 3)
    m.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3) @ np.array(o.matrix_world)[:3, :3].T + np.array(o.matrix_world)[:3, 3]
    n = np.empty(len(m.polygons), np.int64)
    m.polygons.foreach_get("loop_total", n)
    idx = np.empty(len(m.loops), np.int64)
    m.loops.foreach_get("vertex_index", idx)
    ev.to_mesh_clear()
    return v, idx, n


def classify(asset: sand3d.Asset, objects) -> dict:
    """Object -> 'wood', 'leaf', 'accent', 'rock' or None (dropped)."""
    mats = {o.name: _material(o) for o in objects}
    has_leaf = any(m.startswith("leaf") for m in mats.values())
    out = {}
    for o in objects:
        m = mats[o.name]
        if any(m.startswith(d) for d in DROP):
            out[o.name] = None
        elif asset.kind == "rock":
            out[o.name] = "rock" if m.startswith("rock") or m.startswith("stone") else None
        elif m.startswith("rock") or m.startswith("stone"):
            out[o.name] = None
        elif any(m.startswith(w) for w in WOOD):
            out[o.name] = "wood"
        elif any(m.startswith(a) for a in ACCENT):
            out[o.name] = "accent"
        elif m.startswith("grass"):
            out[o.name] = None if has_leaf else "leaf"
        else:
            out[o.name] = "leaf"
    return out


def _decimate(o, ratio: float):
    if ratio >= 0.999:
        return
    mod = o.modifiers.new("s2s_decimate", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = max(0.004, ratio)


def bake(key: str, cache: Path, lib: sand3d.Library) -> dict:
    asset = lib.assets[key]
    src = sand3d.usda_path(cache, key)
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    if digest != asset.usda_sha256:
        raise SystemExit(f"{src}: sha256 {digest}, expected {asset.usda_sha256}; run python -m s2s.sand3d fetch")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(filepath=str(src))
    objects = sorted((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: o.name)
    parts = classify(asset, objects)
    rng = np.random.default_rng(int(asset.usda_sha256[:8], 16))
    tris = {o.name: sum(len(p.vertices) - 2 for p in o.data.polygons) for o in objects}
    kept = [o for o in objects if parts[o.name]]
    if not kept:
        raise SystemExit(f"{key}: nothing is left after dropping {sorted({_material(o) for o in objects})}")
    dropped = sorted({_material(o) for o in objects if not parts[o.name]})
    budget = asset.max_triangles
    wood = [o for o in kept if parts[o.name] == "wood"]
    leaves = [o for o in kept if parts[o.name] in ("leaf", "accent", "rock")]
    w_tris = sum(tris[o.name] for o in wood)
    l_tris = sum(tris[o.name] for o in leaves)
    w_budget = min(w_tris, int(WOOD_SHARE * budget)) if leaves else budget
    for o in wood:
        _decimate(o, w_budget / max(1, w_tris))
    grow = {}
    l_budget = max(budget - w_budget, int(0.5 * budget))
    if l_tris > l_budget:
        p = l_budget / l_tris
        foliage = [o for o in leaves if parts[o.name] == "leaf"]
        small = foliage and sum(tris[o.name] for o in foliage) / len(foliage) <= THIN_MAX_TRIS
        if asset.kind == "plant" and len(foliage) >= THIN_MIN_ELEMENTS and small:
            # thin the leaf cards; flowers are kept (decimated), the crown is grown to stay as full
            fl_tris = sum(tris[o.name] for o in foliage)
            rest = [o for o in leaves if parts[o.name] != "leaf"]
            r_tris = l_tris - fl_tris
            r_budget = min(r_tris, l_budget // 3)
            for o in rest:
                _decimate(o, r_budget / max(1, r_tris))
            p = max(1e-3, (l_budget - r_budget) / fl_tris)
            keep = rng.random(len(foliage)) < p
            if not keep.any():
                keep[0] = True
            g = min(MAX_GROW, 1 / np.sqrt(max(p, 1e-3)))
            grow = {o.name: g for o, k in zip(foliage, keep) if k}
            leaves = [o for o, k in zip(foliage, keep) if k] + rest
        else:
            for o in leaves:
                _decimate(o, p)
    verts, faces, part, rand, wood_face = [], [], [], [], []
    n = 0
    accents = any(parts[o.name] == "accent" for o in leaves)
    for o in wood + leaves:
        v, idx, counts = _arrays(o)
        if o.name in grow:
            c = v.mean(0)
            v = c + (v - c) * grow[o.name]
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        r = float(rng.random())
        kind = parts[o.name]
        acc = 1.0 if kind == "accent" else (float(rng.random() < ACCENT_SHARE) if kind == "leaf" and not accents else 0.0)
        for s, c in zip(starts, counts):
            faces.append(tuple(int(i) + n for i in idx[s:s + c]))
        k = len(counts)
        part += [0.0 if kind in ("wood", "rock") else acc] * k
        rand += [0.0 if kind == "wood" else r] * k
        wood_face += [kind == "wood"] * k
        verts.append(v)
        n += len(v)
    verts = np.vstack(verts)
    wood_face = np.array(wood_face, bool)
    # Normalise: base centre at the origin, 1 m across the widest axis, 1 m tall.
    if wood_face.any():
        wv = np.unique(np.concatenate([np.array(f) for f, w in zip(faces, wood_face) if w]))
        low = verts[wv][verts[wv][:, 2] <= verts[wv][:, 2].min() + 0.02 * np.ptp(verts[:, 2])]
        base_xy = low[:, :2].mean(0)
    else:
        base_xy = (verts[:, :2].min(0) + verts[:, :2].max(0)) / 2
    verts[:, :2] -= base_xy
    verts[:, 2] -= verts[:, 2].min()
    aspect = float(verts[:, 2].max() / (2 * np.abs(verts[:, :2]).max()))  # height / width, for the rocks
    verts[:, :2] /= 2 * np.abs(verts[:, :2]).max()
    verts[:, 2] /= verts[:, 2].max()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    name = f"S2S_s3d_{key}"
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], [list(f) for f in faces])
    mesh.update()
    if len(mesh.polygons) != len(faces):
        raise SystemExit(f"{key}: {len(faces)} faces in, {len(mesh.polygons)} in the mesh")
    mesh.polygons.foreach_set("material_index", wood_face.astype(np.int32))
    mesh.polygons.foreach_set("use_smooth", wood_face)
    for attr, values in (("s2s_part", part), ("s2s_rand", rand)):
        a = mesh.attributes.new(attr, "FLOAT", "FACE")
        a.data.foreach_set("value", np.asarray(values, np.float32))
    mesh["s2s_aspect"] = aspect
    mesh["s2s_source"] = f"Sand3D {asset.asset_id} ({asset.subject}, {asset.style}), {lib.dataset}@{lib.revision}, CC BY 4.0"
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    out = sand3d.baked_path(cache, key)
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)
    for p in out.parent.glob("*.blend1"):
        p.unlink()
    tri_out = int(sum(len(f) - 2 for f in faces))
    rep = {"asset_id": asset.asset_id, "kind": asset.kind, "triangles_in": int(sum(tris.values())),
           "triangles": tri_out, "max_triangles": budget, "bytes": out.stat().st_size, "dropped": dropped,
           "leaf_elements_kept": len(leaves), "aspect": round(aspect, 3), "grow": round(max(grow.values()), 3) if grow else 1.0}
    print(f"s2s bake: {key}: {rep['triangles_in']} -> {tri_out} triangles, {rep['bytes'] / 1e6:.2f} MB, "
          f"dropped {dropped}", flush=True)
    return rep


def main(argv=None) -> int:
    argv = sys.argv if argv is None else argv
    ap = argparse.ArgumentParser(prog="bake_sand3d.py")
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--mapping", type=Path, default=None, help="default plants/sand3d.yaml (tests pass their own)")
    a = ap.parse_args(script_args(argv) if "--" in argv else [])
    cache = a.cache or sand3d.cache_dir()
    lib = sand3d.load(a.mapping) if a.mapping else sand3d.load()
    report_path = sand3d.baked_path(cache, "x").parent / "report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {}
    for key in a.only or sorted(lib.assets):
        report[key] = bake(key, cache, lib)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    run_script(main)
