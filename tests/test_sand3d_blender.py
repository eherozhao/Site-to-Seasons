"""The Sand3D step inside Blender: scripts/bake_sand3d.py reads an OpenUSD file with
Blender 4.2's importer and bakes a plant form, and scene.py instances the
baked models and the limestone rocks. A synthetic OpenUSD file in the
dataset's layout stands in for a Sand3D asset, so nothing is downloaded.

    S2S_BLENDER=blender python -m pytest tests/test_sand3d_blender.py
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from s2s import plants, sand3d

BLENDER = os.environ.get("S2S_BLENDER")
pytestmark = pytest.mark.skipif(not BLENDER, reason="set S2S_BLENDER to a Blender 4.2 binary")
REPO = Path(__file__).resolve().parents[1]
FIX = REPO / "tests" / "fixtures"


def _blender(*args, timeout=300, env=None):
    proc = subprocess.run([BLENDER, "-b", "--factory-startup", *args], cwd=REPO, capture_output=True, text=True,
                          timeout=timeout, env={**os.environ, **(env or {})})
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return proc.stdout


def _mesh(name, material, verts, tris):
    pts = ", ".join(f"({x}, {y}, {z})" for x, y, z in verts)
    idx = ", ".join(str(i) for t in tris for i in t)
    return f'''
        def Mesh "{name}" (prepend apiSchemas = ["MaterialBindingAPI"])
        {{
            int[] faceVertexCounts = [{", ".join("3" for _ in tris)}]
            int[] faceVertexIndices = [{idx}]
            point3f[] points = [{pts}]
            rel material:binding = </tree/Looks/{material}>
        }}'''


def synthetic_usda(n_leaves=80) -> str:
    """A tree in Sand3D's layout: a bark trunk, leaf cards, a flower, and a
    wide soil disc it stands on, which the bake must drop."""
    parts = [_mesh("trunk", "bark__5a4030", [(-.1, -.1, 0), (.1, -.1, 0), (0, .1, 0), (0, 0, 2)],
                   [(0, 1, 3), (1, 2, 3), (2, 0, 3)])]
    for i in range(n_leaves):
        a = i * 2.39996
        x, y, z = 1.2 * __import__("math").cos(a) * (i % 7) / 7, 1.2 * __import__("math").sin(a) * (i % 7) / 7, 1.5 + (i % 5) / 5
        parts.append(_mesh(f"leaf_card_{i}", "leaf__3a5a30_roughness_0_9",
                           [(x, y, z), (x + .15, y, z), (x, y + .15, z + .05)], [(0, 1, 2)]))
    parts.append(_mesh("bloom", "velvet__a03050", [(0, 0, 2.5), (.2, 0, 2.5), (0, .2, 2.6)], [(0, 1, 2)]))
    parts.append(_mesh("pale_rock", "rock__c8c0b0", [(1, 1, 0), (1.5, 1, 0), (1.2, 1.4, 0), (1.2, 1.2, 0.5)],
                       [(0, 1, 3), (1, 2, 3), (2, 0, 3)]))
    parts.append(_mesh("earth_island", "soil__604020", [(-4, -4, 0), (4, -4, 0), (4, 4, 0), (-4, 4, 0.02)],
                       [(0, 1, 2), (0, 2, 3)]))
    mats = "".join(f'''
        def Material "{m}" {{}}''' for m in ("bark__5a4030", "leaf__3a5a30_roughness_0_9", "velvet__a03050", "rock__c8c0b0", "soil__604020"))
    return f'''#usda 1.0
(
    defaultPrim = "tree"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "tree"
{{
    def Scope "Geometry"
    {{{"".join(parts)}
    }}
    def Scope "Looks"
    {{{mats}
    }}
}}
'''


@pytest.fixture(scope="module")
def baked(tmp_path_factory):
    cache = tmp_path_factory.mktemp("cache")
    text = synthetic_usda()
    digest = hashlib.sha256(text.encode()).hexdigest()
    lib = sand3d.load()
    lines = ["version: 1", f'dataset: "{lib.dataset}"', f'revision: "{lib.revision}"', f'licence: "{lib.licence}"',
             f'attribution: "{lib.attribution}"', "assets:"]
    # The real keys the hill_country species and rocks use, so the scene picks them up.
    for key, kind, budget in (("oak_dense", "plant", 40), ("stone_pine", "plant", 40), ("limestone_outcrop", "rock", 400)):
        lines.append(f'  {key}: {{asset_id: "nature:test", subject: "test", style: "test", kind: "{kind}", '
                     f'usda_path: "usda/test.usda", usda_sha256: "{digest}", program_sha256: "{"0" * 64}", '
                     f'usda_bytes: {len(text)}, triangles: 90, max_triangles: {budget}, licence: "CC-BY-4.0"}}')
        p = sand3d.usda_path(cache, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    mapping = cache / "mapping.yaml"
    mapping.write_text("\n".join(lines) + "\n")
    _blender("-P", "scripts/bake_sand3d.py", "--", "--cache", str(cache), "--mapping", str(mapping))
    report = json.loads((sand3d.baked_path(cache, "x").parent / "report.json").read_text())
    return cache, report


def test_bake_drops_the_ground_and_meets_the_budget(baked):
    cache, report = baked
    r = report["oak_dense"]
    assert "soil" in r["dropped"] and "rock" in r["dropped"]  # a plant keeps no rock
    assert r["triangles"] <= 40 + 4  # thinned leaf cards; the trunk is 3 faces
    assert r["grow"] > 1.0  # the kept cards are grown so the crown stays full
    rock = report["limestone_outcrop"]
    assert rock["kind"] == "rock" and {"soil", "bark", "leaf"} <= set(rock["dropped"]) and rock["triangles"] == 3
    for k in ("oak_dense", "stone_pine", "limestone_outcrop"):
        assert sand3d.baked_path(cache, k).is_file()


def test_baked_form_is_normalised_with_the_plant_attributes(baked):
    cache, _ = baked
    out = _blender("--python-expr", f'''
import bpy, json, numpy as np
with bpy.data.libraries.load("{sand3d.baked_path(cache, "oak_dense")}") as (s, d):
    d.meshes = list(s.meshes)
m = d.meshes[0]
v = np.empty(len(m.vertices) * 3); m.vertices.foreach_get("co", v); v = v.reshape(-1, 3)
mi = np.empty(len(m.polygons), np.int32); m.polygons.foreach_get("material_index", mi)
part = np.empty(len(m.polygons), np.float32); m.attributes["s2s_part"].data.foreach_get("value", part)
print("S2S_BAKED", json.dumps({{"name": m.name, "zmin": float(v[:, 2].min()), "zmax": float(v[:, 2].max()),
      "xy": float(np.abs(v[:, :2]).max()), "wood": int((mi == 1).sum()), "accent": int((part == 1).sum()),
      "faces": len(m.polygons), "src": m.get("s2s_source", "")}}))
''')
    d = json.loads(next(ln for ln in out.splitlines() if ln.startswith("S2S_BAKED "))[10:])
    assert d["name"] == "S2S_s3d_oak_dense"
    assert d["zmin"] == pytest.approx(0) and d["zmax"] == pytest.approx(1) and d["xy"] == pytest.approx(0.5)
    assert d["wood"] == 3 and d["accent"] >= 1  # the velvet bloom takes the accent colour
    assert "CC BY 4.0" in d["src"]


def test_scene_instances_the_models_and_the_rocks(baked, tmp_path):
    cache, _ = baked
    from tests.test_scene_sand3d import _hill_plan

    plan = _hill_plan(tmp_path)
    out = tmp_path / "site.blend"
    _blender("-P", "s2s/scene.py", "--", "--dem", str(FIX / "terrain" / "dem.tif"), "--dsm", str(FIX / "terrain" / "dsm.tif"),
             "--plan", str(plan), "--categories", str(plants.DEFAULT_CATEGORIES), "--out", str(out),
             "--sand3d-cache", str(cache))
    stdout = _blender(str(out), "--python-expr", '''
import bpy, json
forms = sorted(o.name for o in bpy.data.collections["S2S Plant Forms"].objects)
rocks = [o.name for o in bpy.data.objects if o.name.startswith("Rock")]
p = bpy.data.objects["Plants"]
idx = [0] * len(p.data.vertices); p.data.attributes["s2s_form"].data.foreach_get("value", idx)
print("S2S_SCENE", json.dumps({"forms": forms, "rocks": rocks, "slots": sorted(set(idx)),
      "meta": bpy.context.scene.get("s2s_sand3d", ""),
      "rock_mesh": [bpy.data.objects[r].data.name for r in rocks],
      "rock_mat": [m.name for r in rocks for m in bpy.data.objects[r].data.materials]}))
''')
    d = json.loads(next(ln for ln in stdout.splitlines() if ln.startswith("S2S_SCENE "))[10:])
    s3d = [f for f in d["forms"] if "_s3d_" in f]
    assert s3d and all(f in d["forms"] for f in s3d)
    assert sorted(d["forms"]) == d["forms"]
    base = len(plants.FORMS) * 3
    assert any(i >= base for i in d["slots"])  # some plants are drawn with the Sand3D model
    assert d["rocks"] and set(d["rock_mesh"]) == {"S2S_s3d_limestone_outcrop"}
    assert set(d["rock_mat"]) == {"S2S Limestone"}
    assert "oak_dense" in d["meta"] and "limestone_outcrop" in d["meta"]
