"""Export a site.blend for the viewer's real-time 3D tab.

    blender -b site.blend -P s2s/export3d_blender.py -- --out-dir DIR --settings settings.json

Run by ``python -m s2s.export3d``, which writes ``settings.json`` (the
form budgets, the ground decimation and the material colours) and turns
what this script writes into the staged files. Writes into DIR:

* ``scene.glb``: everything but the plants and the parcel's own ground, in
  the viewer's frame (``enu_frame``: metres east, north and up, the CRS grid
  turned to true north and lowered by ``z0``; ``export_yup`` is off): the ground beyond the DEM (``Context``, planar
  decimated, its ground classes kept as materials), the footprint buildings
  as their extruded boxes, the LiDAR blobs no footprint explains, the
  hardscape and the rocks. Every material becomes a flat Principled colour.
* ``forms/<mesh>_<piece>.glb``: one small mesh per plant form and piece, at
  unit size like the forms in the blend: ``wood`` (decimated), ``leaf0`` to
  ``leaf3`` (leaf cards split by their ``s2s_rand`` quarter, so the viewer
  drops whole leaves as the season's leaf cover falls) and ``accent``
  (flowers and berries). Leaves are thinned to the form's budget and each
  kept card is scaled up about its centre to keep the crown's cover.
  Every piece is white; the viewer colours each instance.
* ``plants.npz``: the plant points and the attributes the Geometry Nodes
  tree reads, so the viewer's sizes and colours follow the same formula
  (``s2s.export3d.plant_stage``) without baking anything.
* ``terrain.npz``: the DEM terrain grid (the parcel's ground, on which the
  viewer drapes the sun-hours raster).
* ``export.json``: the scene metadata and per-file counts.

bpy is imported in ``main`` only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

if __package__ in (None, ""):  # run by Blender as a script: make `s2s` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from s2s.blender_cli import run_script, script_args  # noqa: E402

FORMS_COLLECTION = "S2S Plant Forms"
PLANTS_OBJECT = "Plants"
TERRAIN_OBJECT = "Terrain"
STATIC_SKIP = {"Plants", "Terrain"}  # drawn by the viewer itself
PIECES = ("wood", "leaf0", "leaf1", "leaf2", "leaf3", "accent")
FOLIAGE, WOOD = 0, 1  # material slots of every form (scene._form_meshes)
POINT_ATTRS = ("s2s_form", "s2s_rot", "s2s_vigor", "s2s_tint", "s2s_hs", "s2s_ss", "s2s_h_mature",
               "s2s_s_mature", "s2s_f0", "s2s_T", "s2s_k")
SEASON_ATTRS = ("s2s_col_{}", "s2s_acc_{}", "s2s_fol_{}", "s2s_hf_{}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="export3d_blender.py")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--settings", type=Path, required=True)
    return ap.parse_args(script_args(argv))


def safe_name(name: str) -> str:
    """A mesh name as a file name: letters, digits, ``_`` and ``-`` only."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)


def thin_faces(rand: np.ndarray, budget: int) -> tuple[np.ndarray, float]:
    """Which leaf cards to keep (a boolean mask) and the scale that keeps
    their total area: every card when there are ``budget`` or fewer, else
    the ``budget`` with the lowest hash of their index, an even sample
    across the crown that does not depend on ``s2s_rand`` (which picks the
    season's leaf drop)."""
    n = len(rand)
    if n <= budget:
        return np.ones(n, bool), 1.0
    h = (np.arange(n, dtype=np.uint64) * np.uint64(2654435761)) % np.uint64(2**32)
    keep = np.zeros(n, bool)
    keep[np.argsort(h, kind="stable")[:budget]] = True
    return keep, float(np.sqrt(n / budget))


def as_quads(lv: np.ndarray, start: np.ndarray, total: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quads of loop vertex indices (Q, 4) and the face each came from (Q,).
    A quad is kept; a triangle repeats its last corner; an n-gon is fanned
    from its first corner into such triangles (the baked Sand3D
    forms are triangles, the Sapling and procedural ones quads)."""
    if len(total) and (total == 4).all():
        return lv.reshape(-1, 4), np.arange(len(total))
    quads, faces = [], []
    for f, (s0, n) in enumerate(zip(start.tolist(), total.tolist())):
        v = lv[s0:s0 + n]
        if n == 4:
            quads.append(v)
            faces.append(f)
            continue
        for k in range(1, n - 1):
            quads.append(np.array([v[0], v[k], v[k + 1], v[k + 1]], lv.dtype))
            faces.append(f)
    return np.array(quads, lv.dtype).reshape(-1, 4), np.array(faces, np.int64)


def _quads(mesh):
    """Vertex coordinates of every face as quads ((F, 4, 3), see as_quads)
    and the face attributes."""
    nf = len(mesh.polygons)
    co = np.zeros(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    total = np.zeros(nf, np.int32)
    mesh.polygons.foreach_get("loop_total", total)
    start = np.zeros(nf, np.int32)
    mesh.polygons.foreach_get("loop_start", start)
    lv = np.zeros(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", lv)
    mat = np.zeros(nf, np.int32)
    mesh.polygons.foreach_get("material_index", mat)

    def face(name):
        out = np.zeros(nf, np.float32)
        if name in mesh.attributes and mesh.attributes[name].domain == "FACE":
            mesh.attributes[name].data.foreach_get("value", out)
        return out

    q, f = as_quads(lv, start, total)
    return co[q], mat[f], face("s2s_part")[f], face("s2s_rand")[f]


def _new_mesh_object(bpy, name: str, quads: np.ndarray, collection, material):
    mesh = bpy.data.meshes.new(name)
    n = len(quads)
    mesh.from_pydata(quads.reshape(-1, 3).tolist(), [], np.arange(n * 4).reshape(n, 4).tolist())
    mesh.validate()
    mesh.update()
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def _faces(obj) -> int:
    return len(obj.data.polygons)


def _decimated(bpy, obj, ratio: float):
    """A new mesh object: ``obj`` with a collapse decimate applied."""
    if ratio >= 1.0:
        return obj
    mod = obj.modifiers.new("decimate", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = max(ratio, 0.001)
    dg = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(dg))
    obj.modifiers.remove(mod)
    old = obj.data
    obj.data = mesh
    bpy.data.meshes.remove(old)
    return obj


def form_pieces(bpy, mesh, budget: dict, collection, white) -> dict:
    """The pieces of one form mesh as new objects, {piece: object}."""
    quads, mat, part, rand = _quads(mesh)
    out = {}
    wood = quads[mat == WOOD]
    if len(wood):
        obj = _new_mesh_object(bpy, f"{mesh.name}_wood", wood, collection, white)
        out["wood"] = _decimated(bpy, obj, budget["wood"] / max(1, _faces(obj)))
    leaf = (mat == FOLIAGE) & (part < 0.5)
    accent = (mat == FOLIAGE) & (part >= 0.5)
    for name, sel, n in (("leaf", leaf, budget["leaf"]), ("accent", accent, budget["accent"])):
        q, r = quads[sel], rand[sel]
        if not len(q):
            continue
        keep, grow = thin_faces(r, n)
        q, r = q[keep], r[keep]
        centre = q.mean(axis=1, keepdims=True)
        q = centre + (q - centre) * grow
        if name == "accent":
            out["accent"] = _new_mesh_object(bpy, f"{mesh.name}_accent", q, collection, white)
            continue
        bucket = np.minimum((r * 4).astype(int), 3)
        for b in range(4):
            if (bucket == b).any():
                out[f"leaf{b}"] = _new_mesh_object(bpy, f"{mesh.name}_leaf{b}", q[bucket == b], collection, white)
    return out


def _flat_material(bpy, name: str, rgb, roughness: float = 0.9, double_sided: bool = False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = 0.0
    mat.use_backface_culling = not double_sided
    return mat


def _export(bpy, path: Path, objects) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(path), export_format="GLB", use_selection=True, export_yup=False, export_apply=True,
        export_texcoords=False, export_normals=True, export_materials="EXPORT", export_cameras=False,
        export_lights=False, export_animations=False, export_extras=False, export_vertex_color="NONE",
    )


def _point_attrs(plants) -> dict:
    mesh = plants.data
    n = len(mesh.vertices)
    co = np.zeros(n * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    out = {"position": co.reshape(n, 3)}
    for name in POINT_ATTRS:
        a = mesh.attributes[name]
        v = np.zeros(n, np.int32 if a.data_type == "INT" else np.float32)
        a.data.foreach_get("value", v)
        out[name] = v
    for i in range(4):
        for pattern in SEASON_ATTRS:
            name = pattern.format(i)
            a = mesh.attributes[name]
            if a.data_type == "FLOAT_COLOR":
                v = np.zeros(n * 4, np.float32)
                a.data.foreach_get("color", v)
                out[name] = v.reshape(n, 4)[:, :3]
            else:
                v = np.zeros(n, np.float32)
                a.data.foreach_get("value", v)
                out[name] = v
    return out


def _terrain_grid(obj) -> dict:
    mesh = obj.data
    co = np.zeros(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    xs, ys = np.unique(co[:, 0].round(3)), np.unique(co[:, 1].round(3))
    if len(xs) * len(ys) != len(co):
        raise RuntimeError(f"Terrain is not a full grid: {len(co)} vertices, {len(xs)} x {len(ys)}")
    z = np.full((len(ys), len(xs)), np.nan, np.float32)
    z[np.searchsorted(ys, co[:, 1].round(3)), np.searchsorted(xs, co[:, 0].round(3))] = co[:, 2]
    return {"x": xs.astype(np.float32), "y": ys.astype(np.float32), "z": z}


def enu_frame(meta: dict, terrain: dict) -> dict:
    """The viewer's frame: the scene turned so +Y is true north (the CRS grid
    is off by the meridian convergence) and lowered so the ground at the
    origin is at 0. Points go ``rotate(rotation_deg)`` then ``z - z0``."""
    from s2s import geo

    crs = meta.get("s2s_crs", "EPSG:2926")
    conv = geo.convergence_deg(meta["s2s_origin_x"], meta["s2s_origin_y"], crs)
    z = terrain["z"]
    cy, cx = z.shape[0] // 2, z.shape[1] // 2
    z0 = float(np.nanmedian(z[cy - 2:cy + 3, cx - 2:cx + 3]))
    # A grid azimuth A is the true azimuth A - conv: turn counterclockwise by conv.
    return {"rotation_deg": float(conv), "z0": round(z0, 3)}


def _apply_frame(obj, frame: dict) -> None:
    import mathutils

    m = mathutils.Matrix.Translation((0.0, 0.0, -frame["z0"])) @ mathutils.Matrix.Rotation(
        np.radians(frame["rotation_deg"]), 4, "Z")
    obj.matrix_world = m @ obj.matrix_world


def main(argv: list[str] | None = None) -> int:
    import bpy

    a = parse_args(sys.argv if argv is None else argv)
    settings = json.loads(Path(a.settings).read_text())
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    meta = {k: scene[k] for k in scene.keys() if k.startswith("s2s_")}
    work = bpy.data.collections.new("S2S Export")
    scene.collection.children.link(work)
    bpy.context.view_layer.layer_collection.children[work.name].exclude = False

    t = _terrain_grid(bpy.data.objects[TERRAIN_OBJECT])
    np.savez_compressed(out / "terrain.npz", **t)
    frame = enu_frame(meta, t)

    # -- plants: the points, and one set of pieces per distinct form mesh
    plants = bpy.data.objects[PLANTS_OBJECT]
    attrs = _point_attrs(plants)
    forms = sorted(bpy.data.collections[FORMS_COLLECTION].objects, key=lambda o: o.name)  # form_slot order
    used = set(int(v) for v in np.unique(attrs["s2s_form"]))
    white = _flat_material(bpy, "S2S Export White", (1.0, 1.0, 1.0), 0.95, double_sided=True)
    slots, files = [], {}
    for slot, obj in enumerate(forms):
        kind = obj.name.split("_", 1)[1].rsplit("_", 1)[0]  # Form03_mound_0 -> mound
        entry = {"slot": slot, "object": obj.name, "form": kind, "mesh": obj.data.name, "pieces": {}}
        slots.append(entry)
        if slot not in used:
            continue
        key = obj.data.name
        if key not in files:
            budget = settings["budgets"].get(kind) or settings["budgets"]["default"]
            files[key] = {}
            for piece, pobj in form_pieces(bpy, obj.data, budget, work, white).items():
                rel = f"forms/{safe_name(key)}_{piece}.glb"
                _export(bpy, out / rel, [pobj])
                files[key][piece] = {"file": rel, "faces": _faces(pobj)}
        entry["pieces"] = files[key]
    np.savez_compressed(out / "plants.npz", **attrs)

    # -- the static scene, flat colours
    from s2s.export3d import FALLBACK_COLOUR, decimate_for, material_colours

    colours = material_colours(meta.get("s2s_style") or "pnw_woodland")
    fallback = FALLBACK_COLOUR
    mats, missing = {}, set()
    static = []
    for obj in list(bpy.data.objects):
        if obj.type != "MESH" or obj.name in STATIC_SKIP or obj.users_collection[0].name in (FORMS_COLLECTION, work.name):
            continue
        print(f"s2s export3d: static {obj.name} ({len(obj.data.polygons)} faces)", flush=True)
        copy = obj.copy()
        copy.data = obj.data.copy()
        work.objects.link(copy)
        name = obj.name
        obj.name = f"{name} (source)"
        copy.name = name  # the glb's node keeps the scene's name
        dec = decimate_for(name, settings["decimate"])
        if dec and dec.get("angle_deg"):
            mod = copy.modifiers.new("planar", "DECIMATE")
            mod.decimate_type = "DISSOLVE"
            mod.angle_limit = np.radians(dec["angle_deg"])
            mod.delimit = {"MATERIAL"}
            dg = bpy.context.evaluated_depsgraph_get()
            mesh = bpy.data.meshes.new_from_object(copy.evaluated_get(dg))
            copy.modifiers.remove(mod)
            copy.data = mesh
        if dec and dec.get("ratio"):
            tri = copy.modifiers.new("tri", "TRIANGULATE")
            dg = bpy.context.evaluated_depsgraph_get()
            mesh = bpy.data.meshes.new_from_object(copy.evaluated_get(dg))
            copy.modifiers.remove(tri)
            copy.data = mesh
            _decimated(bpy, copy, dec["ratio"])
        for i, m in enumerate(copy.data.materials):
            name = m.name if m else ""
            if name not in mats:
                rgb = colours.get(name)
                if rgb is None:
                    missing.add(name)
                    rgb = fallback
                mats[name] = _flat_material(bpy, f"S2S Export {name}", rgb)
            copy.data.materials[i] = mats[name]
        if not copy.data.materials:
            copy.data.materials.append(_flat_material(bpy, f"S2S Export {obj.name}", fallback))
            missing.add(f"(none on {obj.name})")
        _apply_frame(copy, frame)
        static.append(copy)
    _export(bpy, out / "scene.glb", static)

    summary = {
        "meta": meta,
        "frame": frame,
        "plants": int(len(attrs["position"])),
        "slots": slots,
        "static": {o.name: _faces(o) for o in static},
        "missingColours": sorted(missing),
        "terrain": {"nx": int(len(t["x"])), "ny": int(len(t["y"]))},
    }
    (out / "export.json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"s2s export3d: {summary['plants']} plants, {sum(len(f) for f in files.values())} form pieces, "
          f"{len(static)} static objects -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        import bpy  # noqa: F401
    except ImportError:
        raise SystemExit("run inside Blender: blender -b site.blend -P s2s/export3d_blender.py -- --out-dir DIR ...")
    run_script(main)
