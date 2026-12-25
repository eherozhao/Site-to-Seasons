"""A looked-up site flows through terrain, scene and viewer offline.

A fake cache under tmp_path holds the 50 m fixture tile and mini parcel as
if s2s.lookup had written them for a non-demo PIN.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import rasterio

from s2s import plan as plan_mod
from s2s import plants, scene, site, terrain, viewer

FIXTURES = Path(__file__).resolve().parent / "fixtures"
PIN = "9999999999"
ADDRESS = "1 FIXTURE WAY, Seattle, WA, 98121"
BLENDER_ARGV = ["blender", "-b", "-P", "s2s/scene.py", "--"]


@pytest.fixture
def cache(tmp_path, monkeypatch):
    d = tmp_path / "data/raw/sites" / PIN
    d.mkdir(parents=True)
    fc = json.loads((FIXTURES / "mini_parcel.geojson").read_text())
    fc["features"][0]["properties"] = {"PIN": PIN, "address": ADDRESS, "site": PIN}
    (d / "parcel.geojson").write_text(json.dumps(fc))
    shutil.copyfile(FIXTURES / "tile.laz", d / "tile.laz")
    (d / "site.json").write_text(
        json.dumps({"address": ADDRESS, "pin": PIN, "city": "Seattle", "centroid": {"lat": 47.6, "lon": -122.3},
                    "files": {"parcel": "parcel.geojson", "lidar": "tile.laz"}})
    )
    monkeypatch.setattr(site, "REPO", tmp_path)
    monkeypatch.setattr(terrain, "REPO", tmp_path)
    monkeypatch.setattr(viewer, "REPO", tmp_path)
    return tmp_path


def test_terrain_address_uses_the_cached_site(cache, capsys):
    out = cache / "build" / "terrain"
    rc = terrain.main(["--address", "1 Fixture Way, Seattle", "--out-dir", str(out),
                       "--buffer-m", "5", "--occluder-buffer-m", "15"])
    assert rc == 0
    for name in ("dem.tif", "dsm.tif", "dsm_occluders.tif"):
        with rasterio.open(out / name) as ds:
            tags = ds.tags()
        assert tags["PARCEL_PIN"] == PIN
        assert tags["PARCEL_ADDRESS"] == ADDRESS


def test_terrain_address_not_cached_exits_2_with_the_lookup_hint(cache, capsys):
    assert terrain.main(["--address", "400 Broad St, Seattle"]) == 2
    assert "python -m s2s.lookup" in capsys.readouterr().err


def test_viewer_header_uses_the_sites_address(cache):
    out = cache / "output"
    assert viewer.main(["--output", str(out), "--address", "1 Fixture Way, Seattle"]) == 0
    v = json.loads((out / "viewer.json").read_text())
    assert v["site"]["address"] == ADDRESS
    assert v["site"]["pin"] == PIN


def test_viewer_unknown_address_exits_2(cache, capsys):
    assert viewer.main(["--output", str(cache / "o"), "--address", "400 Broad St, Seattle"]) == 2


# --- scene: the plan must stand on the site --------------------------------------

def _args(tmp_path, plan, parcel=None):
    argv = ["--dem", str(FIXTURES / "terrain/dem.tif"), "--dsm", str(FIXTURES / "terrain/dsm.tif"),
            "--plan", str(plan), "--categories", str(plants.DEFAULT_CATEGORIES), "--out", str(tmp_path / "s.blend")]
    if parcel:
        argv += ["--parcel", str(parcel)]
    return scene.parse_args(BLENDER_ARGV + argv)


def test_scene_records_the_parcels_pin_and_address(tmp_path):
    inputs = scene.build_inputs(_args(tmp_path, FIXTURES / "mini_plan.geojson", FIXTURES / "mini_parcel.geojson"))
    assert inputs.metadata["s2s_pin"] == "FIXTURE"
    assert inputs.metadata["s2s_parcel"].endswith("mini_parcel.geojson")


def test_scene_fails_when_no_plant_is_on_the_parcel(tmp_path):
    denny = FIXTURES / "lookup" / "parcels_good.json"  # Denny Park, two blocks north
    with pytest.raises(plan_mod.PlanError) as exc:
        scene.build_inputs(_args(tmp_path, FIXTURES / "mini_plan.geojson", denny))
    msg = str(exc.value)
    assert "1991201077" in msg and "no plant" in msg and "mini_plan.geojson" in msg


def _shifted_plan(tmp_path, dx_ft):
    doc = json.loads((FIXTURES / "mini_plan.geojson").read_text())

    def shift(c):
        return [shift(v) for v in c] if isinstance(c[0], list) else [c[0] + dx_ft, c[1]]

    for f in doc["features"]:
        f["geometry"]["coordinates"] = shift(f["geometry"]["coordinates"])
    p = tmp_path / "far_plan.geojson"
    p.write_text(json.dumps(doc))
    return p


def test_scene_fails_when_the_plan_is_off_the_terrain(tmp_path):
    with pytest.raises(plan_mod.PlanError, match="outside the terrain"):
        scene.build_inputs(_args(tmp_path, _shifted_plan(tmp_path, 3000.0)))


def test_demo_plan_stands_on_the_spheres_parcel():
    plan = plan_mod.load_plan(plan_mod.DEFAULT_PLAN, plants.load_categories(plants.DEFAULT_CATEGORIES))
    outline = plan_mod.load_parcel_outline(FIXTURES / "parcel_spheres.geojson")
    assert outline.pin == "0660000220"
    assert plan_mod.count_on_parcel(plan.scatter(), outline) > 0


def test_integrated_demo_plan_passes_the_parcel_check_on_the_spheres_parcel():
    """Integration: the first scene's plan passes The address lookup's plan-inside-parcel check
    for PIN 0660000220 with every plant on the parcel and no warning."""
    plan = plan_mod.load_plan(plan_mod.DEFAULT_PLAN, plants.load_categories(plants.DEFAULT_CATEGORIES))
    outline = plan_mod.load_parcel_outline(FIXTURES / "parcel_spheres.geojson")
    points = plan.scatter()
    assert plan_mod.count_on_parcel(points, outline) == len(points)
    huge = (-1e9, -1e9, 1e9, 1e9)
    assert plan_mod.check_on_site(plan, points, huge, plan_mod.DEFAULT_PLAN, outline) == []


def test_demo_plan_is_off_the_denny_park_parcel():
    plan = plan_mod.load_plan(plan_mod.DEFAULT_PLAN, plants.load_categories(plants.DEFAULT_CATEGORIES))
    outline = plan_mod.load_parcel_outline(FIXTURES / "lookup" / "parcels_good.json")
    assert outline.pin == "1991201077"
    assert plan_mod.count_on_parcel(plan.scatter(), outline) == 0


@pytest.mark.parametrize("module", ["sun", "calendar", "shade", "render_task", "summarize", "scene"])
def test_sun_position_takes_lat_lon_from_the_site_not_a_seattle_constant(module):
    import re

    src = (Path(scene.__file__).parent / f"{module}.py").read_text()
    code = "\n".join(line.split("#")[0] for line in src.splitlines())
    assert not re.search(r"\b47\.\d{2,}|-122\.\d{2,}", code), f"s2s/{module}.py hard-codes a Seattle lat/lon"
