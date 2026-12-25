"""s2s.prepare, the job's prepare step (plan, footprints, site.blend).

No Blender and no network: the Blender runner, the footprint fetch and (where
a plan is drawn) plangen are fakes; the terrain is the small fixture."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from s2s import plangen, prepare

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TERRAIN = FIXTURES / "terrain"


def _site(tmp_path: Path, plan: bool = True, context: bool = True) -> Path:
    site = tmp_path / "site"
    site.mkdir()
    shutil.copyfile(FIXTURES / "mini_parcel.geojson", site / "parcel.geojson")
    if plan:
        shutil.copyfile(FIXTURES / "mini_plan.geojson", site / "plan.geojson")
    if context:
        for n in ("buildings.geojson", "streets.geojson"):
            shutil.copyfile(FIXTURES / "context" / n, site / n)
    return site


class FakeBlender:
    def __init__(self):
        self.args = None

    def __call__(self, args):
        self.args = args
        Path(args[args.index("--out") + 1]).write_bytes(b"blend")


def test_prepare_uses_the_given_plan_and_footprints_and_builds_the_scene(tmp_path):
    site, out, blender = _site(tmp_path), tmp_path / "out", FakeBlender()
    rec = prepare.prepare(TERRAIN, site, "seattle", out, blender=blender,
                          fetch=lambda *a: pytest.fail("no fetch: the site has footprints"))
    assert (rec["plan"], rec["context"], rec["scene"]) == ("given", "given", "built")
    assert json.loads((out / "plan.geojson").read_text()) == json.loads((FIXTURES / "mini_plan.geojson").read_text())
    for n in ("parcel.geojson", "buildings.geojson", "streets.geojson", "site.blend", prepare.RECORD):
        assert (out / n).is_file(), n
    a = blender.args
    assert a[a.index("--plan") + 1] == str(out / "plan.geojson")
    assert a[a.index("--parcel") + 1] == str(out / "parcel.geojson")
    assert a[a.index("--out") + 1] == str(out / "site.blend")
    assert a[a.index("--buildings") + 1] == str(out / "buildings.geojson")  # the fixture has dem_occluders.tif
    assert "--sand3d-cache" not in a
    assert json.loads((out / prepare.RECORD).read_text())["style"] == "pnw_woodland"


def test_prepare_fetches_footprints_and_draws_the_plan_when_the_site_has_none(tmp_path, monkeypatch):
    site, out = _site(tmp_path, plan=False, context=False), tmp_path / "out"
    drawn, fetched = [], []

    def fake_generate(terrain, parcel, style, plan_out, year=None, **kw):
        drawn.append((Path(terrain), Path(parcel).name, style, year))
        Path(plan_out).write_text("{}")

    def fake_fetch(where, city, log):
        fetched.append((where, city))
        (where / "buildings.geojson").write_text("{}")

    monkeypatch.setattr(plangen, "generate", fake_generate)
    rec = prepare.prepare(TERRAIN, site, "austin", out, year=2031, blender=FakeBlender(), fetch=fake_fetch)
    assert (rec["plan"], rec["context"]) == ("generated", "fetched")
    assert drawn == [(TERRAIN, "parcel.geojson", "hill_country", 2031)]
    assert fetched == [(out, "austin")]


def test_a_failed_footprint_fetch_falls_back_to_the_lidar_surface(tmp_path):
    site, out, blender = _site(tmp_path, context=False), tmp_path / "out", FakeBlender()

    def broken(*a):
        raise OSError("layer down")

    logs = []
    rec = prepare.prepare(TERRAIN, site, "seattle", out, blender=blender, fetch=broken, log=logs.append)
    assert rec["context"] == "none" and "--buildings" not in blender.args
    assert any("layer down" in m for m in logs)


def test_prepare_passes_the_staged_sand3d_models_only_when_they_exist(tmp_path):
    site, blender = _site(tmp_path), FakeBlender()
    prepare.prepare(TERRAIN, site, "seattle", tmp_path / "o1", blender=blender, sand3d_cache=tmp_path / "none")
    assert "--sand3d-cache" not in blender.args
    (tmp_path / "s3d").mkdir()
    rec = prepare.prepare(TERRAIN, site, "seattle", tmp_path / "o2", blender=blender, sand3d_cache=tmp_path / "s3d")
    assert blender.args[blender.args.index("--sand3d-cache") + 1] == str(tmp_path / "s3d") and rec["sand3d"]


def test_no_scene_is_the_local_path_without_blender(tmp_path):
    rec = prepare.prepare(TERRAIN, _site(tmp_path), "seattle", tmp_path / "out", scene=False, fetch=None)
    assert "scene" not in rec and not (tmp_path / "out" / "site.blend").exists()


def test_main_exits_1_on_a_missing_parcel(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    code = prepare.main(["--terrain", str(TERRAIN), "--site", str(tmp_path / "empty"), "--city", "seattle",
                         "--out", str(tmp_path / "out"), "--no-scene", "--no-fetch"])
    assert code == 1 and "error: prepare:" in capsys.readouterr().err


def test_main_refuses_an_unknown_city(tmp_path, capsys):
    code = prepare.main(["--terrain", str(TERRAIN), "--site", str(_site(tmp_path)), "--city", "boston",
                         "--out", str(tmp_path / "out"), "--no-scene", "--no-fetch"])
    assert code == 1 and "boston" in capsys.readouterr().err
