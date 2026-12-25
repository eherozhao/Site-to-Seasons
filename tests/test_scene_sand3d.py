"""Scene.py draws a planting with the Sand3D model of its species and
the limestone rocks, when the baked models are in the cache, and exactly as
before when they are not. No Blender: build_inputs only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from s2s import plan as plan_mod, plants, sand3d, scene

FIX = Path(__file__).resolve().parent / "fixtures"
ARGV = ["blender", "-b", "-P", "s2s/scene.py", "--"]
OAK = "Quercus fusiformis (Texas live oak)"
BLUESTEM = "Schizachyrium scoparium (little bluestem)"


def _hill_plan(tmp_path: Path) -> Path:
    doc = json.loads((FIX / "mini_plan.geojson").read_text())
    doc["style"] = "hill_country"
    trees = beds = 0
    for f in doc["features"]:
        p = f["properties"]
        if p.get("kind") == "planting" and p["category"] == "canopy_tree":
            p.update(habit="live_oak", species=OAK)
            trees += 1
        elif p.get("kind") == "planting" and p["category"] == "perennial" and not beds:
            p.update(habit="little_bluestem", species=BLUESTEM)
            beds += 1
        elif p.get("kind") == "planting":
            p.pop("habit", None)
            p.pop("species", None)
    boulder = next(f for f in doc["features"] if f["properties"].get("element") == "boulder")
    rock = json.loads(json.dumps(boulder))
    rock["properties"].update(rock="outcrop", name="Limestone outcrop 1", size_m=1.8)
    doc["features"].append(rock)
    out = tmp_path / "hill_plan.geojson"
    out.write_text(json.dumps(doc))
    return out


def _args(plan: Path, out: Path, cache: Path | None):
    argv = ARGV + ["--dem", str(FIX / "terrain" / "dem.tif"), "--dsm", str(FIX / "terrain" / "dsm.tif"),
                   "--plan", str(plan), "--categories", str(plants.DEFAULT_CATEGORIES), "--out", str(out)]
    if cache is not None:
        argv += ["--sand3d-cache", str(cache)]
    return scene.parse_args(argv)


def _bake_fakes(cache: Path, keys):
    for k in keys:
        p = sand3d.baked_path(cache, k)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"fake")


@pytest.fixture
def cache(tmp_path):
    c = tmp_path / "cache"
    lib = sand3d.load()
    _bake_fakes(c, [k for k in lib.assets])
    return c


def test_species_pick_their_sand3d_model(tmp_path, cache):
    inp = scene.build_inputs(_args(_hill_plan(tmp_path), tmp_path / "s.blend", cache))
    lib = sand3d.load()
    oaks = [p for p in inp.plants if p["category"] == "canopy_tree"]
    assert oaks and all(p["s3d"] == lib.species[OAK][p["variant"] % len(lib.species[OAK])] for p in oaks)
    grass = [p for p in inp.plants if p.get("habit") == "little_bluestem"]
    assert grass and {p["s3d"] for p in grass} == {"sideoats_grama"}
    assert all(p["s3d"] is None for p in inp.plants if p.get("habit") not in ("live_oak", "little_bluestem"))
    used = sorted({p["s3d"] for p in inp.plants if p["s3d"]})
    assert inp.s3d_keys == used
    # Their instance slots come after every form's variants, in s3d_keys order.
    base = len(plants.FORMS) * plan_mod.VARIANTS
    for i, k in enumerate(inp.s3d_keys):
        assert scene.s3d_slot(inp, k) == base + i
        assert scene.s3d_object_name(inp, k) == f"Form{base + i:02d}_s3d_{k}"
    assert inp.metadata["s2s_sand3d"] == ",".join(used + inp.s3d_rock_keys)


def test_the_limestone_is_an_instanced_rock(tmp_path, cache):
    inp = scene.build_inputs(_args(_hill_plan(tmp_path), tmp_path / "s.blend", cache))
    assert len(inp.rocks) == 1
    r = inp.rocks[0]
    assert r["key"] == "limestone_outcrop" and r["size_m"] == pytest.approx(1.8)
    assert "limestone_outcrop" in inp.s3d_rock_keys


def test_without_the_cache_nothing_changes(tmp_path):
    plan = _hill_plan(tmp_path)
    empty = scene.build_inputs(_args(plan, tmp_path / "a.blend", tmp_path / "nothing"))
    assert empty.s3d_keys == [] and empty.rocks == [] and empty.s3d_rock_keys == []
    assert all(p["s3d"] is None for p in empty.plants)
    assert "s2s_sand3d" not in empty.metadata
    # The rock falls back to the procedural boulder of the Stones object.
    assert "Stones" in empty.hardscape


def test_a_plan_without_species_never_uses_sand3d(tmp_path, cache):
    # The mini plan (pnw_woodland) names no species: its scene is what it was.
    with_cache = scene.build_inputs(_args(FIX / "mini_plan.geojson", tmp_path / "a.blend", cache))
    without = scene.build_inputs(_args(FIX / "mini_plan.geojson", tmp_path / "b.blend", tmp_path / "nothing"))
    assert with_cache.s3d_keys == [] and with_cache.rocks == []
    strip = lambda pts: [{k: v for k, v in p.items() if k != "s3d"} for p in pts]  # noqa: E731
    assert strip(with_cache.plants) == strip(without.plants)
    assert with_cache.metadata == without.metadata


def _pnw_plan(tmp_path: Path) -> Path:
    """The mini plan with PNW species, and a mossy boulder."""
    doc = json.loads((FIX / "mini_plan.geojson").read_text())
    by_cat = {"canopy_tree": ("conifer", "Pseudotsuga menziesii (Douglas fir)"),
              "perennial": ("fern", "Polystichum munitum (sword fern)"),
              "large_shrub": ("rhododendron", "Rhododendron macrophyllum (Pacific rhododendron)")}
    for f in doc["features"]:
        p = f["properties"]
        if p.get("kind") == "planting" and p["category"] in by_cat:
            p["habit"], p["species"] = by_cat[p["category"]]
        if p.get("element") == "boulder":
            p["rock"] = "mossy_boulder"
    out = tmp_path / "pnw_plan.geojson"
    out.write_text(json.dumps(doc))
    return out


def test_pnw_species_pick_their_sand3d_models(tmp_path, cache):
    inputs = scene.build_inputs(_args(_pnw_plan(tmp_path), tmp_path / "a.blend", cache))
    assert {"douglas_fir", "holly_fern", "rhododendron"} <= set(inputs.s3d_keys)
    assert [r["key"] for r in inputs.rocks] == ["river_boulder"]
    # without the cache the same plan draws the old forms and the procedural boulder
    bare = scene.build_inputs(_args(_pnw_plan(tmp_path), tmp_path / "b.blend", tmp_path / "nothing"))
    assert bare.s3d_keys == [] and bare.rocks == [] and "Stones" in bare.hardscape


def test_pnw_neighbour_trees_cycle_the_styles_neighbour_species(cache):
    lib = sand3d.load()
    keys = [scene._neighbour_asset(lib, "pnw_woodland", c, i, "", cache) for c in (False, True) for i in range(3)]
    assert keys == ["red_maple", "paper_birch", "red_maple", "douglas_fir", "cedar", "douglas_fir"]
    # hill_country keeps the Sand3D step's rule: broadleaf = its canopy species, conifers Sapling
    oak = "Quercus fusiformis (Texas live oak)"
    assert scene._neighbour_asset(lib, "hill_country", False, 1, oak, cache) == "stone_pine"
    assert scene._neighbour_asset(lib, "hill_country", True, 0, oak, cache) is None


def test_sand3d_cache_defaults_to_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("S2S_SAND3D_CACHE", str(tmp_path))
    a = scene.parse_args(ARGV + ["--dem", "d", "--dsm", "s", "--plan", "p", "--categories", "c", "--out", "o"])
    assert a.sand3d_cache == tmp_path


def test_the_foliage_grade_pulls_dark_crowns_toward_the_style_colour():
    # Austin's live oak #3d5530 (HSV 99 deg, 0.44, 0.33) rendered 89 deg, 0.63-0.71, 0.10-0.11:
    # the grade lowers saturation, shifts toward green and lifts value on dark foliage pixels only.
    lo, hi = scene.FOLIAGE_DARK_V
    assert 0 < lo < hi < 0.2  # scene-linear: dark crowns only, lit leaves and grasses untouched
    assert 0.6 <= scene.FOLIAGE_DARK_SAT < 1 and 1 < scene.FOLIAGE_DARK_VALUE <= 1.5
    assert 0 < scene.FOLIAGE_HUE_SHIFT <= 0.05
    assert scene.FOLIAGE_PASS_INDEX > 0


def test_the_pnw_look_has_a_dark_rock_with_moss():
    look = scene.style_look("pnw_woodland")
    assert len(look["rock"]) == 2 and len(look["rock_moss"]["colors"]) == 2
    assert "rock_moss" not in scene.style_look("hill_country")  # the limestone stays bare
