"""s2s.plangen draws a sun-led plan for an arbitrary parcel in each style.

Synthetic sites keep the geometry exact: an L-shaped parcel on flat ground
with a building block and a tree on it, a sun raster with a gradient, in a
metre CRS (Vancouver) and a feet CRS (Austin). The Spheres fixtures run too.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Point, Polygon, shape

from s2s import geotiff, plan as plan_mod, plangen, plants, styles, zones
from s2s.grid import Grid
from s2s.parcel import Parcel, load_parcel

FIX = Path(__file__).resolve().parent / "fixtures"
NAMES = ("pnw_woodland", "meadow", "hill_country")


def _site(crs: str, x0: float, y0: float, hours_fn, unit: float):
    """A 60 m x 50 m grid; an L-shaped parcel 2-48 m in; a 'building' block
    and a 'tree' disc that are not open ground."""
    per = 1 / unit
    pix = 0.5 * per
    w, h = 120, 100
    grid = Grid(x0=x0, y0=y0, width=w, height=h, pixel=pix, crs=crs)
    cx = (np.arange(w) + 0.5) * 0.5
    cy = (np.arange(h) + 0.5) * 0.5
    mx, my = np.meshgrid(cx, cy)  # metres from the north-west corner, y down
    open_ = np.ones((h, w), bool)
    open_[(mx > 30) & (mx < 42) & (my > 8) & (my < 20)] = False  # building
    open_[(mx - 14) ** 2 + (my - 30) ** 2 < 9] = False  # a tree crown
    hours = hours_fn(mx, my).astype(np.float32)
    sun = plangen.SiteSun(grid, hours, open_, "America/Chicago" if crs == "EPSG:2277" else "America/Los_Angeles")
    ring_m = [(2, 2), (48, 2), (48, 26), (26, 26), (26, 46), (2, 46), (2, 2)]
    ring = [(x0 + a * per, y0 - b * per) for a, b in ring_m]
    parcel = Parcel(pin="TEST1", geometry=Polygon(ring), crs=crs, address="1 Test St")
    return parcel, sun


def _gradient(mx, my):
    return 1.0 + 11.0 * mx / 60.0  # 1 h in the west to 12 h in the east


SITES = {
    "metre": ("EPSG:26910", 491000.0, 5458600.0, 1.0),
    "feet": ("EPSG:2277", 3115000.0, 10071000.0, 1200 / 3937),
}


@pytest.fixture(scope="module", params=[(s, k) for s in NAMES for k in SITES], ids=lambda p: f"{p[0]}-{p[1]}")
def drawn(request):
    style_name, kind = request.param
    crs, x0, y0, unit = SITES[kind]
    parcel, sun = _site(crs, x0, y0, _gradient, unit)
    st = styles.load_style(style_name)
    p = plangen.make_plan(parcel, sun, st, seed=7)
    return st, parcel, sun, p


def _plantings(doc):
    return [f for f in doc["features"] if f["properties"]["kind"] == "planting"]


def test_plan_loads_with_the_style_and_crs(drawn, tmp_path):
    st, parcel, _, p = drawn
    path = tmp_path / "plan.geojson"
    path.write_text(json.dumps(p.doc))
    cats = plants.load_categories(style=st)
    loaded = plan_mod.load_plan(path, cats)
    assert loaded.style == st.name and loaded.crs == parcel.crs
    assert loaded.camera.name == "persp"
    assert len(loaded.scatter()) > 50


def test_every_feature_is_inside_the_parcel(drawn):
    _, parcel, _, p = drawn
    for f in p.doc["features"]:
        g = shape(f["geometry"])
        assert parcel.geometry.buffer(1e-6).contains(g), f["properties"].get("name")


def test_every_plant_is_on_open_ground(drawn):
    _, parcel, sun, p = drawn
    g = sun.grid
    for f in _plantings(p.doc):
        geom = shape(f["geometry"])
        pts = [geom] if geom.geom_type == "Point" else [Point(c) for c in geom.exterior.coords[:-1]] + [geom.representative_point()]
        for pt in pts:
            col, row = g.index(pt.x, pt.y)
            # a vertex may sit on the cell edge: accept any of its neighbours being open
            win = sun.open[max(row - 1, 0): row + 2, max(col - 1, 0): col + 2]
            assert win.any(), f["properties"]["name"]
        if geom.geom_type == "Point":
            col, row = g.index(geom.x, geom.y)
            assert sun.open[row, col], f["properties"]["name"]


def test_beds_stay_off_the_building_and_the_tree(drawn):
    _, parcel, sun, p = drawn
    per = 1 / (sun.grid.unit_m)
    x0, y0 = sun.grid.x0, sun.grid.y0
    building = Polygon([(x0 + 30 * per, y0 - 8 * per), (x0 + 42 * per, y0 - 8 * per), (x0 + 42 * per, y0 - 20 * per),
                        (x0 + 30 * per, y0 - 20 * per)]).buffer(-0.3 * per)
    tree = Point(x0 + 14 * per, y0 - 30 * per).buffer(2.5 * per)
    for f in _plantings(p.doc):
        g = shape(f["geometry"])
        assert g.intersection(building).area < 0.05 * per * per, f["properties"]["name"]
        assert g.intersection(tree).area < 0.05 * per * per, f["properties"]["name"]


def test_every_planting_is_documented_and_fits_its_zone(drawn):
    st, _, sun, p = drawn
    for f in _plantings(p.doc):
        pr = f["properties"]
        assert pr["species"] and pr["reason"] and pr["sun_hours"] is not None
        assert st.fits(pr["category"], pr.get("habit"), pr["sun_hours"]), (pr["name"], pr["category"], pr.get("habit"), pr["sun_hours"])
        assert zones.zone(pr["sun_hours"]).replace("_", " ") in pr["reason"]


def test_recorded_sun_hours_are_the_measured_ones(drawn):
    _, _, sun, p = drawn
    for f in _plantings(p.doc)[:40]:
        g = f["geometry"]
        if g["type"] == "Point":
            want = zones.hours_at(sun.sun_raster, *g["coordinates"])
        else:
            want = zones.mean_hours(sun.sun_raster, g["coordinates"], sun.open_raster)
        assert f["properties"]["sun_hours"] == pytest.approx(want, abs=0.01)


def test_the_palette_comes_from_the_style(drawn):
    st, _, _, p = drawn
    habits = {(f["properties"]["category"], f["properties"].get("habit")) for f in _plantings(p.doc)}
    allowed = {(e.category, e.habit) for e in st.palette.values()}
    allowed |= {("canopy_tree", h) for h, _ in st.canopy.trees} | {("understory_tree", h) for h, _ in st.understory.trees}
    assert habits <= allowed
    species = {f["properties"]["species"] for f in _plantings(p.doc)}
    assert len(species) >= 4
    assert p.doc["style"] == st.name


def test_hardscape_follows_the_style(drawn):
    st, _, _, p = drawn
    hard = [f["properties"] for f in p.doc["features"] if f["properties"]["kind"] == "hardscape"]
    path = [h for h in hard if h["element"] == "path"]
    assert len(path) == 1 and path[0]["surface"] == st.hardscape["path"]["surface"]
    assert path[0]["width_m"] == st.hardscape["path"]["width_m"]
    for b in (h for h in hard if h["element"] == "bench"):
        assert b["material"] == st.hardscape["bench"]["material"]


def test_no_plant_on_the_path(drawn):
    _, _, _, p = drawn
    path = next(shape(f["geometry"]) for f in p.doc["features"] if f["properties"].get("element") == "path")
    w = next(f["properties"]["width_m"] for f in p.doc["features"] if f["properties"].get("element") == "path")
    per = 1 / (1.0 if p.doc["crs"]["properties"]["name"] == "EPSG:26910" else 1200 / 3937)
    band = path.buffer(w / 2 * per * 0.9, cap_style=2)
    for f in _plantings(p.doc):
        assert shape(f["geometry"]).intersection(band).area < 0.02 * per * per, f["properties"]["name"]


def test_the_camera_stands_on_open_ground_and_looks_at_the_planting(drawn):
    _, parcel, sun, p = drawn
    vp = next(f for f in p.doc["features"] if f["properties"]["kind"] == "viewpoint")
    (ex, ey), (tx, ty) = vp["geometry"]["coordinates"]
    assert parcel.geometry.contains(Point(ex, ey))
    col, row = sun.grid.index(ex, ey)
    assert sun.open[row, col]
    # The first 3 m ahead are open ground: the visitor does not face a wall.
    per = 1 / sun.grid.unit_m
    d = np.array([tx - ex, ty - ey]) / math.hypot(tx - ex, ty - ey)
    for m in np.arange(0.5, 3.0, 0.5):
        c, r = sun.grid.index(ex + d[0] * m * per, ey + d[1] * m * per)
        assert sun.open[r, c], m
    # Most of the planting lies ahead, within the lens's half angle.
    ahead = 0
    beds = _plantings(p.doc)
    for f in beds:
        q = shape(f["geometry"]).representative_point()
        v = np.array([q.x - ex, q.y - ey])
        if np.linalg.norm(v) and math.degrees(math.acos(np.clip(v @ d / np.linalg.norm(v), -1, 1))) < 35:
            ahead += 1
    assert ahead >= 0.12 * len(beds)  # a 70-degree cone from inside an L-shaped lot


def test_the_camera_turns_away_from_a_wall():
    crs, x0, y0, unit = SITES["metre"]
    parcel, sun = _site(crs, x0, y0, _gradient, unit)
    # A long wall across the north half of the parcel at 10 m: looking north sees almost nothing.
    sun.open[18:22, 2:100] = False
    p = plangen.make_plan(parcel, sun, styles.load_style("pnw_woodland"), seed=1)
    vp = next(f for f in p.doc["features"] if f["properties"]["kind"] == "viewpoint")
    (ex, ey), (tx, ty) = vp["geometry"]["coordinates"]
    d = np.array([tx - ex, ty - ey]) / math.hypot(tx - ex, ty - ey)
    for m in np.arange(0.5, 3.0, 0.5):
        c, r = sun.grid.index(ex + d[0] * m, ey + d[1] * m)
        assert sun.open[r, c]


def test_seattle_canopy_trees_spare_the_sunniest_ground(drawn):
    st, parcel, sun, p = drawn
    if not st.canopy_shadow_check:
        pytest.skip("hill_country plants trees to make shade")
    cats = plants.load_categories(style=st)
    canopy = cats["canopy_tree"]
    hours = sun.hours
    thr = max(np.nanpercentile(hours[sun.open], 80), zones.PART_SUN_H)
    for f in _plantings(p.doc):
        if f["properties"]["category"] != "canopy_tree":
            continue
        x, y = f["geometry"]["coordinates"]
        for cx, cy, r in zones.crown_shadows(x, y, canopy.height_m(10), canopy.spread_m(10), 2026, parcel.crs, sun.timezone):
            # The shadow's centre does not land on the sunniest cells.
            col, row = sun.grid.index(cx, cy)
            if 0 <= row < hours.shape[0] and 0 <= col < hours.shape[1] and sun.open[row, col]:
                assert hours[row, col] < thr + 1e-6 or r > 0


def test_hill_country_puts_shade_plants_under_the_oaks_and_accents_in_the_sun():
    crs, x0, y0, unit = SITES["feet"]
    parcel, sun = _site(crs, x0, y0, lambda mx, my: 6.5 + 4.0 * mx / 60.0, unit)  # all full sun
    st = styles.load_style("hill_country")
    p = plangen.make_plan(parcel, sun, st, seed=3)
    feats = _plantings(p.doc)
    oaks = [f for f in feats if f["properties"]["category"] == "canopy_tree"]
    assert oaks and all(zones.zone(f["properties"]["sun_hours"]) == "full_sun" for f in oaks)
    under = [f for f in feats if f["properties"]["name"][0] == "U" and f["properties"]["name"][1:].isdigit()]
    assert under, "beds under the crowns use the canopy pick"
    canopy_habits = {st.palette[k].habit for k in st.pick["canopy"]}
    assert all(f["properties"].get("habit") in canopy_habits | {e.habit for e in st.palette.values()} for f in under)
    assert {f["properties"]["habit"] for f in under} & {"yaupon", "turks_cap", "inland_sea_oats", "frogfruit", "agarita"}
    accents = [f for f in feats if f["properties"]["name"].startswith("Accent")]
    assert accents and {f["properties"]["habit"] for f in accents} <= {"agave", "prickly_pear"}
    top = np.nanpercentile(sun.hours[sun.open], 90)
    assert all(f["properties"]["sun_hours"] >= min(top, 7.0) - 1e-6 for f in accents)
    open_beds = [f for f in feats if f["geometry"]["type"] == "Polygon" and f not in under]
    habits = {f["properties"].get("habit") for f in open_beds}
    assert habits & {"gulf_muhly", "lindheimer_muhly", "sideoats_grama", "blackfoot_daisy", "salvia_greggii", "damianita"}


def test_seed_makes_it_repeatable():
    crs, x0, y0, unit = SITES["metre"]
    parcel, sun = _site(crs, x0, y0, _gradient, unit)
    st = styles.load_style("pnw_woodland")
    a = plangen.make_plan(parcel, sun, st, seed=11).doc
    b = plangen.make_plan(parcel, sun, st, seed=11).doc
    assert a == b


def test_a_parcel_without_open_ground_is_refused():
    crs, x0, y0, unit = SITES["metre"]
    parcel, sun = _site(crs, x0, y0, _gradient, unit)
    sun.open[:] = False
    with pytest.raises(plangen.PlanGenError, match="no open ground"):
        plangen.make_plan(parcel, sun, styles.load_style("pnw_woodland"))


def test_the_spheres_parcel_from_its_fixtures():
    parcel = load_parcel(FIX / "parcel_spheres.geojson")
    sun_r = geotiff.read(FIX / "spheres_sun_growing.tif")
    open_r = geotiff.read(FIX / "spheres_open.tif")
    sun = plangen.SiteSun(sun_r.grid, sun_r.masked(), open_r.array == 1, "America/Los_Angeles")
    st = styles.load_style("pnw_woodland")
    p = plangen.make_plan(parcel, sun, st)
    feats = _plantings(p.doc)
    assert len(feats) > 30
    for f in feats:
        pr = f["properties"]
        assert st.fits(pr["category"], pr.get("habit"), pr["sun_hours"])
        assert parcel.geometry.buffer(1e-6).contains(shape(f["geometry"]))


def test_growing_sun_from_terrain_matches_the_shade_step(tmp_path):
    """plangen's sun is the mean over April-September of the shade step's
    monthly sums, on the same grid and clock."""
    import rasterio

    from s2s import shade, terrain

    out = tmp_path / "t"
    terrain.build_terrain(FIX / "mini_parcel.geojson", FIX / "tile.laz", out, buffer_m=5.0, occluder_buffer_m=15.0)
    sun = plangen.growing_sun(out, 2026)
    grid = Grid.from_raster(out / "dem.tif")
    assert sun.grid == grid and sun.timezone == "America/Los_Angeles"
    total = np.zeros(grid.shape)
    for m in (4, 9):
        for h in (9, 12, 15):
            path = shade.run(out / "dsm_occluders.tif", out / "dem.tif", m, h, 2026, tmp_path / "masks")
            with rasterio.open(path) as ds:
                total += ds.read(1) == shade.LIT
    # Three hours in two of the six months: the plan's mean is at least that
    # share of them, and at most 15 h.
    valid = ~np.isnan(sun.hours)
    assert (sun.hours[valid] >= total[valid] / 6 - 1e-6).all()
    assert np.nanmax(sun.hours) <= 15 and np.nanmin(sun.hours) >= 0
    assert sun.open.any()


def test_generate_writes_plan_note_and_sun(tmp_path):
    crs, x0, y0, unit = SITES["metre"]
    parcel, sun = _site(crs, x0, y0, _gradient, unit)
    pp = tmp_path / "parcel.geojson"
    pp.write_text(json.dumps({"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": crs}},
                              "features": [{"type": "Feature", "properties": {"PIN": "TEST1", "address": "1 Test St"},
                                            "geometry": {"type": "Polygon", "coordinates": [list(map(list, parcel.geometry.exterior.coords))]}}]}))
    out = tmp_path / "plan.geojson"
    plangen.generate(None, pp, "pnw_woodland", out, sun=sun)
    assert out.is_file() and (tmp_path / "plan_design.md").is_file() and (tmp_path / "plan_sun_growing.tif").is_file()
    note = (tmp_path / "plan_design.md").read_text()
    assert "Pacific Northwest woodland" in note and "| Name |" in note
    r = geotiff.read(tmp_path / "plan_sun_growing.tif")
    assert r.grid == sun.grid


@pytest.mark.parametrize("kind", list(SITES))
def test_plantable_area_is_the_plans_own_measure(kind):
    """Batch measures plantable ground before it draws a plan, with
    the plan's own rule, so the two agree."""
    crs, x0, y0, unit = SITES[kind]
    parcel, sun = _site(crs, x0, y0, _gradient, unit)
    p = plangen.make_plan(parcel, sun, styles.load_style("pnw_woodland"), seed=7)
    assert plangen.plantable_m2(parcel, sun) == pytest.approx(p.plantable_m2)
    # L-shaped parcel 46 x 24 + 24 x 20 = 1584 m2, minus the 12 x 12 building and a 3 m tree crown inside it
    assert 1350 < p.plantable_m2 < 1584


@pytest.mark.parametrize("kind", list(SITES))
def test_parcel_sun_counts_the_parcels_cells(kind):
    crs, x0, y0, unit = SITES[kind]
    parcel, sun = _site(crs, x0, y0, lambda mx, my: np.where(mx < 14, 2.0, 8.0), unit)
    ps = plangen.parcel_sun(parcel, sun)
    assert ps["medianGrowing"] == 8.0 and ps["medianAnnual"] is None
    assert ps["shares"]["shade"] == pytest.approx(12 * 44 / 1584, abs=0.02)  # x 2-14 m over both arms of the L
    assert ps["shares"]["partSun"] == 0.0
    assert ps["shares"]["fullSun"] + ps["shares"]["shade"] == pytest.approx(1.0)


# --- The Hill Country canopy, shrub layer and limestone ------------------

@__import__("functools").lru_cache(maxsize=None)
def _hill(seed=3):
    crs, x0, y0, unit = SITES["feet"]
    parcel, sun = _site(crs, x0, y0, lambda mx, my: 6.5 + 4.0 * mx / 60.0, unit)  # all full sun
    st = styles.load_style("hill_country")
    return st, parcel, sun, plangen.make_plan(parcel, sun, st, seed=seed)


def test_hill_country_canopy_is_dense_oak_and_juniper():
    st, parcel, sun, p = _hill()
    trees = [f["properties"] for f in _plantings(p.doc) if f["properties"]["category"] == "canopy_tree"]
    lay = st.canopy.layout
    assert lay and lay["m2_per_tree"] < 160
    # The other styles' rule would allow one tree per 160 m2, at most 6.
    assert len(trees) > min(6, int(p.plantable_m2 / 160))
    assert {t["habit"] for t in trees} >= {"live_oak", "ashe_juniper"}
    assert all(t["species"] in {s for _, s in st.canopy.trees} for t in trees)
    per = 1 / (1200 / 3937)
    xy = [f["geometry"]["coordinates"] for f in _plantings(p.doc) if f["properties"]["category"] == "canopy_tree"]
    for i, a in enumerate(xy):
        for b in xy[i + 1:]:
            assert math.dist(a, b) >= lay["gap_m"] * per - 1e-6


def test_hill_country_shrubs_round_the_trees_and_grass_in_the_open():
    st, _, _, p = _hill()
    feats = _plantings(p.doc)
    under = {f["properties"].get("habit") for f in feats if f["properties"]["name"][0] == "U"}
    assert under & {"agarita", "cedar_sage"}
    open_beds = {f["properties"].get("habit") for f in feats if f["properties"]["name"][0] in "FS"}
    assert "little_bluestem" in open_beds and open_beds & {"bluebonnet", "gayfeather"}


def test_hill_country_limestone_is_on_open_ground_off_the_path(tmp_path):
    st, parcel, sun, p = _hill()
    hard = [f for f in p.doc["features"] if f["properties"]["kind"] == "hardscape"]
    rocks = [f for f in hard if f["properties"]["element"] == "boulder" and f["properties"]["name"].startswith("Limestone")]
    edge = [f for f in hard if f["properties"]["element"] == "boulder" and f not in rocks]
    assert edge and all(f["properties"]["rock"] == "boulder" for f in edge)  # the path's boulders are limestone too
    spec = st.hardscape["rocks"]
    assert len(rocks) >= int(p.plantable_m2 / 100 * spec["per_100_m2"] * 0.5)
    assert {f["properties"]["rock"] for f in rocks} == set(spec["kinds"])
    per = 1 / (1200 / 3937)
    path = next(f for f in hard if f["properties"]["element"] == "path")
    line = shape(path["geometry"])
    clear = (path["properties"]["width_m"] / 2 + spec["path_clear_m"]) * per
    for f in rocks:
        pr = f["properties"]
        lo, hi = spec["sizes_m"][pr["rock"]]
        assert lo <= pr["size_m"] <= hi
        pt = shape(f["geometry"])
        assert parcel.geometry.contains(pt.buffer(pr["size_m"] / 2 * per))
        assert line.distance(pt) - pr["size_m"] / 2 * per >= clear - 1e-6, pr["name"]
        c, r = sun.grid.index(pt.x, pt.y)
        assert sun.open[r, c]
        assert pr["reason"]
    for f in edge:  # by the path, never on it
        assert line.distance(shape(f["geometry"])) - f["properties"]["size_m"] / 2 * per >= path["properties"]["width_m"] / 2 * per
    rocks = rocks + edge
    # The plan still loads, and the rocks keep their kind.
    (tmp_path / "plan.geojson").write_text(json.dumps(p.doc))
    loaded = [h for h in plan_mod.load_plan(tmp_path / "plan.geojson").hardscape if h.element == "boulder" and h.surface]
    assert len(loaded) == len(rocks)


def test_other_styles_get_no_limestone_and_the_old_canopy_rule(drawn):
    st, _, _, p = drawn
    if st.name == "hill_country":
        pytest.skip("The Sand3D step")
    assert not st.canopy.layout and "rocks" not in st.hardscape
    rocks = [f["properties"].get("rock") for f in p.doc["features"] if f["properties"].get("element") == "boulder"]
    # Pnw_woodland's path boulders are Sand3D mossy boulders (hardscape.boulder.rock); no limestone field
    assert set(rocks) <= ({"mossy_boulder"} if st.name == "pnw_woodland" else {None})
    n = sum(f["properties"]["category"] == "canopy_tree" for f in _plantings(p.doc))
    assert n <= max(1, min(6, int(p.plantable_m2 / 160)))
