"""the planting plan file (plantings + the human-eye viewpoint)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Point, shape

from s2s import plan as plan_mod
from s2s import geotiff, plants
from s2s.grid import FT_PER_M
from s2s.parcel import load_parcel
from tests.blender_safe import assert_blender_safe

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SIX = {"canopy_tree", "understory_tree", "large_shrub", "small_shrub", "perennial", "groundcover"}


@pytest.fixture(scope="module")
def cats():
    return plants.load_categories(plants.DEFAULT_CATEGORIES)


@pytest.fixture(scope="module")
def demo(cats):
    return plan_mod.load_plan(plan_mod.DEFAULT_PLAN, cats)


def test_demo_plan_uses_all_six_categories(demo):
    assert {p.category for p in demo.plantings} == SIX


def test_the_first_viewpoint_is_the_human_eye_camera(demo):
    cam = demo.camera
    assert cam is demo.viewpoints[0]
    assert cam.name == "persp"
    assert cam.eye_height_m == pytest.approx(1.6)
    assert cam.lens_mm == pytest.approx(35)
    assert math.dist(cam.eye, cam.target) > 5 * FT_PER_M


def test_demo_plants_and_eye_sit_on_the_demo_parcel(demo, fixtures):
    parcel = load_parcel(fixtures / "parcel_spheres.geojson").geometry
    pts = demo.scatter()
    assert len(pts) > 50
    inside = sum(parcel.contains(Point(p.x, p.y)) for p in pts)
    assert inside == len(pts)
    near = parcel.buffer(30 * FT_PER_M)
    assert near.contains(Point(*demo.camera.eye))
    assert near.contains(Point(*demo.camera.target))


@pytest.fixture(scope="module")
def open_ground():
    """1 where the demo parcel is open ground (DSM - DEM < 0.5 m), else 0;
    cut by scripts/make_open_ground_fixture.py."""
    return geotiff.read(FIXTURES / "spheres_open.tif")


def _is_open(raster, x, y):
    g = raster.grid
    col, row = int((x - g.x0) // g.pixel), int((g.y0 - y) // g.pixel)
    return 0 <= row < g.height and 0 <= col < g.width and raster.array[row, col] == 1


def _heading(a, b):
    """Grid bearing from a to b, degrees clockwise from +Y."""
    return math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) % 360


def _off_axis(cam, xy):
    return (_heading(cam.eye, xy) - _heading(cam.eye, cam.target) + 180) % 360 - 180


HALF_FOV_DEG = math.degrees(math.atan(18 / 35))  # 36 mm sensor, 35 mm lens


def test_every_demo_plant_stands_on_open_ground(demo, open_ground):
    bad = [(p.category, round(p.x, 1), round(p.y, 1)) for p in demo.scatter() if not _is_open(open_ground, p.x, p.y)]
    assert not bad, f"{len(bad)} plants on trees or buildings, e.g. {bad[:5]}"


def test_every_demo_bed_lies_inside_the_parcel(demo, fixtures):
    parcel = load_parcel(fixtures / "parcel_spheres.geojson").geometry
    for p in demo.plantings:
        geom = Point(p.coordinates) if p.geometry == "Point" else shape({"type": "Polygon", "coordinates": p.coordinates})
        assert parcel.contains(geom), (p.category, p.geometry)


def test_the_camera_stands_and_looks_inside_the_parcel_on_open_ground(demo, fixtures, open_ground):
    parcel = load_parcel(fixtures / "parcel_spheres.geojson").geometry
    cam = demo.camera
    for xy in (cam.eye, cam.target):
        assert parcel.contains(Point(*xy)), xy
        assert _is_open(open_ground, *xy), xy


def test_the_camera_looks_along_the_plaza(demo, open_ground):
    # The first 25 m of the view axis run over open parcel ground: not into
    # the Spheres, a tree or the street.
    cam = demo.camera
    d = math.dist(cam.eye, cam.target)
    ux, uy = (cam.target[0] - cam.eye[0]) / d, (cam.target[1] - cam.eye[1]) / d
    for k in range(1, 51):
        s = 0.5 * k * FT_PER_M
        assert _is_open(open_ground, cam.eye[0] + ux * s, cam.eye[1] + uy * s), f"blocked {0.5 * k} m out"


def test_the_camera_tilts_up_a_little_for_sky(demo):
    cam = demo.camera
    d_m = math.dist(cam.eye, cam.target) / FT_PER_M
    pitch = math.degrees(math.atan2(cam.target_height_m - cam.eye_height_m, d_m))  # over level ground
    assert 2 <= pitch <= 8


def test_canopy_trees_frame_both_sides_of_the_view(demo):
    cam = demo.camera
    trees = [p.coordinates for p in demo.plantings if p.category == "canopy_tree" and p.geometry == "Point"]
    angles = [_off_axis(cam, xy) for xy in trees]
    in_view = [a for a in angles if abs(a) < HALF_FOV_DEG + 10]
    assert any(a < -5 for a in in_view) and any(a > 5 for a in in_view), angles
    assert len(trees) >= 4


def test_demo_plan_is_a_planting_not_a_placeholder(demo):
    beds = [p for p in demo.plantings if p.geometry == "Polygon"]
    assert len(beds) >= 6
    assert len(demo.scatter()) >= 200
    assert {p.category for p in beds} >= {"large_shrub", "small_shrub", "perennial", "groundcover"}
    assert sum(p.category == "understory_tree" for p in demo.plantings) >= 3


def test_scatter_is_seeded(demo):
    a, b = demo.scatter(), demo.scatter()
    assert a == b
    c = demo.scatter(seed=demo.seed + 1)
    assert [(p.x, p.y) for p in a] != [(p.x, p.y) for p in c]


def _plan(tmp_path, features, crs="EPSG:2926", **extra):
    doc = {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": crs}}, "features": features}
    doc.update(extra)
    p = tmp_path / "plan.geojson"
    p.write_text(json.dumps(doc))
    return p


VIEW = {
    "type": "Feature",
    "properties": {"kind": "viewpoint", "name": "persp", "eye_height_m": 1.6, "lens_mm": 35},
    "geometry": {"type": "LineString", "coordinates": [[0, 0], [60, 40]]},
}


def _bed(category="groundcover", spacing=0.6, size_m=10.0):
    s = size_m * FT_PER_M
    ring = [[100, 100], [100 + s, 100], [100 + s, 100 + s], [100, 100 + s], [100, 100]]
    return {
        "type": "Feature",
        "properties": {"kind": "planting", "category": category, "spacing_m": spacing},
        "geometry": {"type": "Polygon", "coordinates": [ring]},
    }


def test_a_bed_is_filled_at_its_spacing(tmp_path, cats):
    p = plan_mod.load_plan(_plan(tmp_path, [VIEW, _bed(spacing=0.6)]), cats)
    pts = p.scatter()
    poly = shape(_bed()["geometry"])
    assert all(poly.contains(Point(q.x, q.y)) for q in pts)
    expected = 100 / (0.6 * 0.6)
    assert 0.75 * expected < len(pts) < 1.25 * expected
    xy = [(q.x, q.y) for q in pts]
    nearest = min(math.dist(a, b) for i, a in enumerate(xy) for b in xy[i + 1 :])
    assert nearest > 0.3 * 0.6 * FT_PER_M


def test_points_carry_a_seeded_rotation_and_size_variation(tmp_path, cats):
    p = plan_mod.load_plan(_plan(tmp_path, [VIEW, _bed(spacing=1.0)]), cats)
    pts = p.scatter()
    assert len({round(q.rotation, 6) for q in pts}) > len(pts) // 2
    assert all(0 <= q.rotation < 2 * math.pi for q in pts)
    assert all(0.8 <= q.vigor <= 1.2 for q in pts)


def test_a_point_is_one_plant(tmp_path, cats):
    tree = {
        "type": "Feature",
        "properties": {"kind": "planting", "category": "canopy_tree"},
        "geometry": {"type": "Point", "coordinates": [123.0, 456.0]},
    }
    pts = plan_mod.load_plan(_plan(tmp_path, [VIEW, tree]), cats).scatter()
    assert [(q.category, q.x, q.y) for q in pts] == [("canopy_tree", 123.0, 456.0)]


@pytest.mark.parametrize(
    "features,match",
    [
        ([_bed()], "viewpoint"),
        ([VIEW, _bed(category="roses")], "roses"),
        ([VIEW, _bed(spacing=None)], "spacing_m"),
        ([dict(VIEW, properties=dict(VIEW["properties"], name="aerial")), _bed()], "persp"),
        ([dict(VIEW, geometry={"type": "LineString", "coordinates": [[0, 0], [0, 0]]}), _bed()], "target"),
        ([VIEW, dict(_bed(), properties={"category": "perennial", "spacing_m": 1})], "kind"),
    ],
)
def test_plan_errors_name_the_problem(tmp_path, cats, features, match):
    with pytest.raises(plan_mod.PlanError, match=match):
        plan_mod.load_plan(_plan(tmp_path, features), cats)


def test_plan_must_be_in_epsg_2926(tmp_path, cats):
    with pytest.raises(plan_mod.PlanError, match="2926"):
        plan_mod.load_plan(_plan(tmp_path, [VIEW, _bed()], crs="EPSG:4326"), cats)


def test_runs_in_blenders_python():
    assert_blender_safe("s2s.plan")


# --- A sun-led, naturalistic plan ----------------------------------------

from s2s import zones  # noqa: E402


@pytest.fixture(scope="module")
def sun():
    """Growing-season (Apr-Sep) mean sun hours on the open-ground grid; cut by
    scripts/make_sun_fixture.py from the shade step's sun-hours rasters."""
    return geotiff.read(FIXTURES / "spheres_sun_growing.tif")


@pytest.fixture(scope="module")
def parcel():
    return load_parcel(FIXTURES / "parcel_spheres.geojson").geometry


def _geom(p):
    return Point(p.coordinates) if p.geometry == "Point" else shape({"type": "Polygon", "coordinates": p.coordinates})


def _measured(p, sun, open_ground):
    if p.geometry == "Point":
        return zones.hours_at(sun, *p.coordinates)
    return zones.mean_hours(sun, p.coordinates, open_ground)


def test_every_planting_is_documented(demo):
    for p in demo.plantings:
        where = (p.name, p.category)
        assert p.name and p.species and p.reason, where
        assert p.sun_hours is not None and p.sun_hours >= 0, where
        assert len(p.reason) <= 160 and "\n" not in p.reason, where


def test_recorded_sun_hours_are_the_parcels(demo, sun, open_ground):
    for p in demo.plantings:
        assert p.sun_hours == pytest.approx(_measured(p, sun, open_ground), abs=0.15), (p.name, p.category)


def test_every_planting_is_in_its_sun_zone(demo, sun, open_ground):
    for p in demo.plantings:
        hours = _measured(p, sun, open_ground)
        assert zones.fits(p.category, p.habit, hours), (p.name, p.category, p.habit, round(hours, 2), zones.zone(hours))


def _needs_sun(p):
    return "shade" not in zones.allowed(p.category, p.habit)


def test_plants_that_need_sun_take_the_sunniest_ground(demo):
    # Beds whose plants may not go in shade (blossom shrubs in the woodland,
    # grasses and flowers in the meadow) have more sun, on average, than the
    # ferns and groundcover: the plan follows the sun.
    sunny = [p.sun_hours for p in demo.plantings if p.geometry == "Polygon" and _needs_sun(p)]
    shady = [p.sun_hours for p in demo.plantings if p.category == "groundcover" or p.habit == "fern"]
    assert sunny and shady
    assert min(sunny) >= zones.PART_SUN_H
    assert sum(sunny) / len(sunny) > sum(shady) / len(shady) + 1.0


def test_canopy_trees_do_not_shade_the_sunniest_beds(demo, cats):
    # At year 10, on the longest day from 10:00 to 16:00, no canopy crown's
    # shadow falls on the three sunniest beds of plants that need sun.
    beds = sorted((p for p in demo.plantings if p.geometry == "Polygon" and _needs_sun(p)), key=lambda p: -p.sun_hours)[:3]
    canopy = cats["canopy_tree"]
    for t in (p for p in demo.plantings if p.category == "canopy_tree"):
        for cx, cy, r in zones.crown_shadows(*t.coordinates, canopy.height_m(10), canopy.spread_m(10), 2026):
            shadow = Point(cx, cy).buffer(r)
            for b in beds:
                hit = shadow.intersection(_geom(b)).area / _geom(b).area
                assert hit < 0.1, (t.name, b.name, round(hit, 2))


def test_the_demo_is_the_seattle_woodland_garden(demo):
    assert demo.style == plan_mod.DEFAULT_STYLE == "pnw_woodland"
    habits = {(p.category, p.habit) for p in demo.plantings}
    assert {("perennial", "fern"), ("perennial", "deer_fern"), ("perennial", "sedge"), ("small_shrub", "salal"),
            ("large_shrub", "currant"), ("large_shrub", "rhododendron"), ("large_shrub", "huckleberry"),
            ("small_shrub", "oregon_grape")} <= habits
    assert {("groundcover", "oxalis"), ("groundcover", "wild_ginger")} & habits
    assert all(p.habit == "conifer" for p in demo.plantings if p.category == "canopy_tree")
    # No prairie grasses or summer prairie flowers.
    assert not {h for _, h in habits if h} & {"grass", "low_grass", "tall_grass"}
    assert not any(h and h.startswith("flower_") for _, h in habits)
    names = " ".join(p.species for p in demo.plantings)
    for sp in ("Acer circinatum", "Pseudotsuga menziesii", "Thuja plicata", "Ribes sanguineum", "Rhododendron macrophyllum",
               "Gaultheria shallon", "Polystichum munitum", "Carex"):
        assert sp in names, sp


def test_blossom_shrubs_in_part_sun_ferns_and_salal_in_shade(demo, sun, open_ground):
    # The rule for the woodland: currant and rhododendron where there is
    # part sun, ferns and salal mostly in the shade cells.
    for p in demo.plantings:
        if p.habit in ("currant", "rhododendron"):
            assert p.sun_hours >= zones.PART_SUN_H, p.name
    shade_lovers = [p for p in demo.plantings if p.habit in ("fern", "salal")]
    assert sum(p.sun_hours < zones.PART_SUN_H for p in shade_lovers) > 0.6 * len(shade_lovers)


def test_the_planting_is_dense(demo):
    beds = [p for p in demo.plantings if p.geometry == "Polygon" and p.category in ("perennial", "groundcover", "small_shrub")]
    assert all(p.spacing_m <= 0.6 for p in beds)


def test_other_styles_lay_out_too():
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_demo_plan", plan_mod.REPO / "scripts" / "make_demo_plan.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert set(m.STYLES_DEF) <= set(plan_mod.STYLES)
    doc, rows, *_ = m.make("meadow")
    assert doc["style"] == "meadow"
    habits = {f["properties"].get("habit") for f in doc["features"] if f["properties"]["kind"] == "planting"}
    assert {"grass", "tall_grass"} <= habits
    hard = {f["properties"]["element"] for f in doc["features"] if f["properties"]["kind"] == "hardscape"}
    assert {"path", "steps", "deck", "railing"} <= hard


def test_style_is_checked(tmp_path, cats):
    with pytest.raises(plan_mod.PlanError, match="style"):
        plan_mod.load_plan(_plan(tmp_path, [VIEW, _bed()], style="tundra"), cats)


def _path(demo):
    paths = [h for h in demo.hardscape if h.element == "path"]
    assert len(paths) == 1
    from shapely.geometry import LineString

    return paths[0], LineString(paths[0].coordinates)


def test_low_plants_edge_the_path_and_tall_ones_stand_behind(demo):
    _, line = _path(demo)
    for p in demo.plantings:
        if p.habit == "tall_grass" or p.category in ("large_shrub", "understory_tree", "canopy_tree"):
            assert line.distance(_geom(p)) >= 1.2 * FT_PER_M, (p.name, p.category, p.habit)


def _footprint(h):
    from shapely.geometry import LineString, Polygon

    if h.geometry == "Polygon":
        return Polygon(h.coordinates[0])
    if h.geometry == "Point":
        return Point(h.coordinates[0]).buffer(h.size["size_m"] / 2 * FT_PER_M)
    half = h.size.get("width_m", 0.1) / 2 * FT_PER_M
    return LineString(h.coordinates).buffer(half, cap_style=2)


def test_hardscape_is_a_flagstone_path_cedar_benches_and_boulders(demo):
    kinds = [h.element for h in demo.hardscape]
    assert kinds.count("path") == 1
    path, line = _path(demo)
    assert path.surface in ("flagstone", "gravel")
    benches = [h for h in demo.hardscape if h.element == "bench"]
    assert benches and all(b.surface == "cedar" for b in benches)
    assert 1 <= kinds.count("boulder") <= 3
    assert 0.9 <= path.size["width_m"] <= 1.8
    assert line.length > 15 * FT_PER_M
    # It winds: the walk turns, it is not a straight strip.
    straight = math.dist(path.coordinates[0], path.coordinates[-1])
    assert line.length > 1.03 * straight
    # It starts at the visitor's feet.
    assert Point(*demo.camera.eye).distance(line) < 3 * FT_PER_M


def test_hardscape_stands_inside_the_parcel_on_open_ground(demo, parcel, open_ground):
    for h in demo.hardscape:
        fp = _footprint(h)
        assert parcel.contains(fp), h.element
        minx, miny, maxx, maxy = fp.bounds
        step = 0.5 * FT_PER_M
        bad = []
        y = miny
        while y <= maxy:
            x = minx
            while x <= maxx:
                if fp.contains(Point(x, y)) and not _is_open(open_ground, x, y):
                    bad.append((round(x, 1), round(y, 1)))
                x += step
            y += step
        assert not bad, (h.element, bad[:3])


def test_no_plant_stands_on_the_walk_benches_or_deck(demo):
    from shapely.ops import unary_union

    hard = unary_union([_footprint(h) for h in demo.hardscape if h.element != "railing"])
    on = [(p.category, round(p.x), round(p.y)) for p in demo.scatter() if hard.contains(Point(p.x, p.y))]
    assert not on, on[:5]


def test_planting_covers_the_open_ground(demo, parcel, open_ground):
    # No bare soil: beds and hardscape cover most of the parcel's open ground.
    from shapely.ops import unary_union

    cover = unary_union([_geom(p) for p in demo.plantings if p.geometry == "Polygon"]
                        + [_footprint(h) for h in demo.hardscape])
    g = open_ground.grid
    rows, cols = np.nonzero(open_ground.array == 1)
    pts = [Point(g.x0 + (c + 0.5) * g.pixel, g.y0 - (r + 0.5) * g.pixel) for r, c in zip(rows, cols)]
    share = sum(cover.contains(q) for q in pts) / len(pts)
    assert share >= 0.7, share


def test_a_hardscape_feature_loads(tmp_path, cats):
    bench = {
        "type": "Feature",
        "properties": {"kind": "hardscape", "element": "bench", "width_m": 0.5, "height_m": 0.45},
        "geometry": {"type": "LineString", "coordinates": [[10, 10], [16, 10]]},
    }
    p = plan_mod.load_plan(_plan(tmp_path, [VIEW, bench]), cats)
    (h,) = p.hardscape
    assert h.element == "bench" and h.size == {"width_m": 0.5, "height_m": 0.45}
    path = dict(bench, properties={"kind": "hardscape", "element": "path", "width_m": 1.2})
    (h,) = plan_mod.load_plan(_plan(tmp_path, [VIEW, path]), cats).hardscape
    assert h.size["plank_m"] > 0 and h.size["gap_m"] > 0


@pytest.mark.parametrize(
    "props,geom,match",
    [
        ({"element": "fountain"}, {"type": "Point", "coordinates": [0, 0]}, "element"),
        ({"element": "bench", "width_m": 0.5}, {"type": "LineString", "coordinates": [[0, 0], [5, 0]]}, "height_m"),
        ({"element": "deck", "height_m": 0.4}, {"type": "LineString", "coordinates": [[0, 0], [5, 0]]}, "Polygon"),
    ],
)
def test_hardscape_errors_name_the_problem(tmp_path, cats, props, geom, match):
    f = {"type": "Feature", "properties": dict(kind="hardscape", **props), "geometry": geom}
    with pytest.raises(plan_mod.PlanError, match=match):
        plan_mod.load_plan(_plan(tmp_path, [VIEW, f]), cats)


def test_a_bed_carries_its_habit_to_every_plant(tmp_path, cats):
    bed = _bed(category="perennial", spacing=1.0)
    bed["properties"].update(habit="fern", species="Polystichum munitum", sun_hours=1.2, reason="shade")
    p = plan_mod.load_plan(_plan(tmp_path, [VIEW, bed]), cats)
    assert p.plantings[0].species == "Polystichum munitum" and p.plantings[0].sun_hours == 1.2
    pts = p.scatter()
    assert {q.habit for q in pts} == {"fern"}
    assert {q.variant for q in pts} <= set(range(plan_mod.VARIANTS)) and len({q.variant for q in pts}) > 1


def test_an_unknown_habit_is_an_error(tmp_path, cats):
    bed = _bed(category="perennial")
    bed["properties"]["habit"] = "cactus"
    with pytest.raises(plan_mod.PlanError, match="cactus"):
        plan_mod.load_plan(_plan(tmp_path, [VIEW, bed]), cats)


def test_the_design_note_tabulates_every_bed(demo):
    note = (plan_mod.DEFAULT_PLAN.parent / "demo_design.md").read_text()
    for p in demo.plantings:
        assert f"| {p.name} |" in note, p.name
        assert p.species in note
    assert "full sun" in note.lower() and "part sun" in note.lower() and "shade" in note.lower()


def test_zones_run_in_blenders_python():
    assert_blender_safe("s2s.zones")
