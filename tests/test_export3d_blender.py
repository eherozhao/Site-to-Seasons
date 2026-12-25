"""The 3D export inside Blender: export3d_blender.py exports a site.blend built from
the fixtures, and s2s.export3d stages it under the budget.

Opt-in, because the suite must run without Blender. Point S2S_BLENDER at a
Blender 4.2 binary to run it:

    S2S_BLENDER=blender python -m pytest tests/test_export3d_blender.py
"""

import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from s2s import export3d as ex
from s2s import plants

BLENDER = os.environ.get("S2S_BLENDER")
pytestmark = pytest.mark.skipif(not BLENDER, reason="set S2S_BLENDER to a Blender 4.2 binary")

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures"


def _blender(*args, timeout=600):
    proc = subprocess.run([BLENDER, "-b", "--factory-startup", *args], cwd=REPO, capture_output=True, text=True,
                          timeout=timeout)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return proc.stdout


@pytest.fixture(scope="module")
def export(tmp_path_factory):
    d = tmp_path_factory.mktemp("export3d")
    blend = d / "site.blend"
    _blender("-P", "s2s/scene.py", "--",
             "--dem", str(FIXTURES / "terrain" / "dem.tif"), "--dsm", str(FIXTURES / "terrain" / "dsm.tif"),
             "--occluders", str(FIXTURES / "terrain" / "dsm_occluders.tif"),
             "--plan", str(FIXTURES / "mini_plan.geojson"), "--categories", str(plants.DEFAULT_CATEGORIES),
             "--out", str(blend))
    settings = d / "settings.json"
    settings.write_text(json.dumps(ex.settings()))
    work = d / "work"
    out = _blender(str(blend), "-P", "s2s/export3d_blender.py", "--", "--out-dir", str(work), "--settings",
                   str(settings))
    assert "s2s export3d:" in out
    return work


def _glb_json(path: Path) -> dict:
    data = path.read_bytes()
    magic, version, length = struct.unpack("<4sII", data[:12])
    assert magic == b"glTF" and version == 2 and length == len(data)
    n, kind = struct.unpack("<I4s", data[12:20])
    assert kind == b"JSON"
    return json.loads(data[20:20 + n])


def test_scene_glb_holds_the_neighbourhood_but_not_the_plants_or_the_draped_ground(export):
    g = _glb_json(export / "scene.glb")
    names = {n["name"] for n in g["nodes"]}
    assert "Occluders" in names
    assert not names & {"Plants", "Terrain", "persp", "Sun"}
    assert all("KHR_draco_mesh_compression" not in m.get("extensions", {}) for m in g["meshes"])


def test_form_pieces_are_small_white_meshes_within_budget(export):
    summary = json.loads((export / "export.json").read_text())
    pieces = [p for s in summary["slots"] for p in s["pieces"].values()]
    assert pieces
    for p in pieces:
        g = _glb_json(export / p["file"])
        assert len(g["meshes"]) == 1
        mat = g["materials"][0]["pbrMetallicRoughness"]
        assert mat.get("baseColorFactor", [1, 1, 1, 1])[:3] == pytest.approx([1, 1, 1])
    for s in summary["slots"]:
        b = ex.BUDGETS.get(s["form"]) or ex.BUDGETS["default"]
        leaves = sum(p["faces"] for k, p in s["pieces"].items() if k.startswith("leaf"))
        assert leaves <= b["leaf"], s


def test_plants_and_terrain_round_trip_and_stage_under_budget(export, tmp_path):
    a = dict(np.load(export / "plants.npz"))
    assert len(a["position"]) == json.loads((export / "export.json").read_text())["plants"] > 0
    t = dict(np.load(export / "terrain.npz"))
    assert t["z"].shape == (len(t["y"]), len(t["x"])) and not np.isnan(t["z"]).any()
    view = tmp_path / "viewer"
    view.mkdir()
    (view / "viewer.json").write_text("{}")
    v = ex.build(export, view)
    assert v["totalBytes"] < v["budgetBytes"]
    assert v["plants"]["count"] == len(a["position"])
    ex.stage(export, view)
    assert json.loads((view / "viewer.json").read_text())["view3d"] == "3d/view3d.json"
