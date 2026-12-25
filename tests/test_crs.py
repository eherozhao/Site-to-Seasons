"""The three city CRSs (s2s.crs, s2s.geo) and the unit-aware grid.

Seattle (EPSG:2926) and Austin (EPSG:2277) are in US survey feet, Vancouver
(EPSG:26910, UTM 10N) is in metres. Everything that measures the ground in
CRS units must ask the CRS for its unit.
"""

import json
import math
import random

import numpy as np
import pytest
from pyproj import Proj, Transformer

from s2s import calendar, crs, geo, plan, scene_math, zones
from s2s.grid import PIXEL_FT, Grid
from s2s.parcel import load_parcel
from tests.blender_safe import assert_blender_safe

# Each projection against its own geographic CRS, so no datum shift is mixed in.
CASES = {
    "EPSG:2926": ("EPSG:4152", [(-122.3394, 47.6156), (-122.29, 47.70), (-121.5, 48.4)]),
    "EPSG:2277": ("EPSG:4269", [(-97.7431, 30.2672), (-97.80, 30.33), (-98.9, 31.5)]),
    "EPSG:26910": ("EPSG:4269", [(-123.1207, 49.2827), (-123.17, 49.27), (-125.4, 50.1)]),
}


def test_units_per_crs():
    assert crs.unit_m("EPSG:2926") == pytest.approx(0.3048006096)
    assert crs.unit_m("EPSG:2277") == pytest.approx(0.3048006096)
    assert crs.unit_m("EPSG:26910") == 1.0
    assert crs.unit_m("urn:ogc:def:crs:EPSG::26910") == 1.0
    with pytest.raises(crs.UnsupportedCRS):
        crs.unit_m("EPSG:4326")


@pytest.mark.parametrize("code", CASES)
def test_projection_round_trips_and_matches_proj(code):
    geog, points = CASES[code]
    to_grid = Transformer.from_crs(geog, code, always_xy=True)
    for lon, lat in points:
        ex, ey = to_grid.transform(lon, lat)
        x, y = geo.from_lonlat(lon, lat, code)
        assert (x, y) == pytest.approx((ex, ey), abs=0.01)  # 1 cm or 0.01 ft
        back = geo.to_lonlat(ex, ey, code)
        assert back == pytest.approx((lon, lat), abs=1e-8)


@pytest.mark.parametrize("code", CASES)
def test_convergence_matches_proj(code):
    geog, points = CASES[code]
    for lon, lat in points:
        x, y = geo.from_lonlat(lon, lat, code)
        # PROJ's meridian convergence is grid north measured from true north;
        # ours is true north measured from grid north.
        expect = -Proj(code).get_factors(lon, lat).meridian_convergence
        assert geo.convergence_deg(x, y, code) == pytest.approx(expect, abs=1e-4)


def test_default_crs_is_seattle():
    x, y = 1268954.48, 228375.99
    assert geo.to_lonlat(x, y) == geo.to_lonlat(x, y, "EPSG:2926")


def test_crs_and_geo_are_blender_safe():
    assert_blender_safe("s2s.crs")
    assert_blender_safe("s2s.geo")


# --- the grid ---------------------------------------------------------------

def test_grid_in_a_metre_crs():
    b = (491000.2, 5458500.7, 491060.0, 5458555.1)
    g = Grid.covering(b, crs="EPSG:26910")
    assert g.crs == "EPSG:26910"
    assert g.pixel == 0.5 and g.pixel_m == 0.5 and g.unit_m == 1.0
    west, south, east, north = g.bounds
    assert west <= b[0] and east >= b[2] and south <= b[1] and north >= b[3]
    assert east - b[2] < 0.5 and b[0] - west < 0.5
    assert west / 0.5 == pytest.approx(round(west / 0.5)) and north / 0.5 == pytest.approx(round(north / 0.5))
    outer = Grid.covering((b[0] - 300, b[1] - 300, b[2] + 300, b[3] + 300), crs="EPSG:26910")
    col, row = g.offset_in(outer)
    assert (col, row) == (round((g.x0 - outer.x0) / 0.5), round((outer.y0 - g.y0) / 0.5))


def test_grid_in_a_feet_crs_keeps_the_half_metre_pixel():
    g = Grid.covering((3115000.0, 10071000.0, 3115200.0, 10071200.0), crs="EPSG:2277")
    assert g.pixel == PIXEL_FT and g.pixel_m == pytest.approx(0.5)


def test_grids_in_different_crs_do_not_align():
    a = Grid.covering((0, 0, 10, 10), crs="EPSG:26910")
    b = Grid.covering((0, 0, 100, 100), crs="EPSG:2926")
    with pytest.raises(ValueError):
        a.offset_in(b)


def test_scene_frame_in_metres():
    g = Grid(x0=491000.0, y0=5458600.0, width=100, height=80, pixel=0.5, crs="EPSG:26910")
    f = scene_math.SceneFrame.centred_on(g)
    assert f.unit_m == 1.0
    assert f.to_scene(f.origin_x + 10.0, f.origin_y - 4.0) == pytest.approx((10.0, -4.0))
    assert f.to_grid(10.0, -4.0) == pytest.approx((f.origin_x + 10.0, f.origin_y - 4.0))
    verts, _ = scene_math.heightfield(np.zeros((80, 100), np.float32), g, f)
    assert verts[:, 0].max() - verts[:, 0].min() == pytest.approx(99 * 0.5)


def test_near_points_radius_is_metres_in_both_units():
    gm = Grid(x0=0.0, y0=100.0, width=40, height=40, pixel=0.5, crs="EPSG:26910")
    gf = Grid(x0=0.0, y0=100.0 * 3.28083, width=40, height=40, pixel=PIXEL_FT, crs="EPSG:2926")
    m = scene_math.near_points(gm, [10.0], [90.0], 2.0).sum()
    f = scene_math.near_points(gf, [10.0 * 3.2808333], [90.0 * 3.2808333], 2.0).sum()
    assert m == f > 40


def _fc(code, ring, extra=None):
    feat = {"type": "Feature", "properties": {"PIN": "X1", **(extra or {})},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}
    return {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": code}}, "features": [feat]}


def test_parcel_area_and_buffer_in_a_metre_crs(tmp_path):
    ring = [[491000, 5458500], [491020, 5458500], [491020, 5458510], [491000, 5458510], [491000, 5458500]]
    p = tmp_path / "parcel.geojson"
    p.write_text(json.dumps(_fc("EPSG:26910", ring)))
    parcel = load_parcel(p)
    assert parcel.crs == "EPSG:26910"
    assert parcel.area_m2 == pytest.approx(200.0)
    assert parcel.buffered_bounds(30.0) == pytest.approx((490970, 5458470, 491050, 5458540))


def test_parcel_in_an_unsupported_crs_is_rejected(tmp_path):
    p = tmp_path / "parcel.geojson"
    p.write_text(json.dumps(_fc("EPSG:4326", [[0, 0], [1, 0], [1, 1], [0, 0]])))
    with pytest.raises(ValueError, match="EPSG:26910"):
        load_parcel(p)


def test_plan_bed_spacing_is_metres_in_a_metre_crs(tmp_path):
    ring = [[491000, 5458500], [491010, 5458500], [491010, 5458510], [491000, 5458510], [491000, 5458500]]
    doc = {
        "type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "EPSG:26910"}},
        "features": [
            {"type": "Feature", "properties": {"kind": "viewpoint", "name": "persp", "eye_height_m": 1.6, "lens_mm": 35},
             "geometry": {"type": "LineString", "coordinates": [[491001, 5458501], [491009, 5458509]]}},
            {"type": "Feature", "properties": {"kind": "planting", "category": "perennial", "spacing_m": 1.0},
             "geometry": {"type": "Polygon", "coordinates": [ring]}},
        ],
    }
    path = tmp_path / "plan.geojson"
    path.write_text(json.dumps(doc))
    p = plan.load_plan(path)
    assert p.crs == "EPSG:26910"
    n = len(p.scatter())
    # A triangular lattice at 1 m holds about 2 / sqrt(3) plants a square metre.
    assert 100 * 2 / math.sqrt(3) * 0.8 < n < 100 * 2 / math.sqrt(3) * 1.2


def test_plan_and_parcel_in_different_crs_fail_the_site_check(tmp_path):
    ring = [[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]]
    pp = tmp_path / "parcel.geojson"
    pp.write_text(json.dumps(_fc("EPSG:2277", ring)))
    doc = {
        "type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "EPSG:26910"}},
        "features": [
            {"type": "Feature", "properties": {"kind": "viewpoint", "name": "persp", "eye_height_m": 1.6, "lens_mm": 35},
             "geometry": {"type": "LineString", "coordinates": [[1, 1], [50, 50]]}},
            {"type": "Feature", "properties": {"kind": "planting", "category": "groundcover"},
             "geometry": {"type": "Point", "coordinates": [10, 10]}},
        ],
    }
    path = tmp_path / "plan.geojson"
    path.write_text(json.dumps(doc))
    p = plan.load_plan(path)
    with pytest.raises(plan.PlanError, match="EPSG:2277"):
        plan.check_on_site(p, p.scatter(), (0, 0, 100, 100), path, plan.load_parcel_outline(pp))


# --- time zones ---------------------------------------------------------------

def test_shade_samples_follow_the_site_time_zone():
    la = calendar.ShadeSample(2026, 6, 14)
    chi = calendar.ShadeSample(2026, 6, 14, "America/Chicago")
    assert la.timezone == "America/Los_Angeles"
    assert (la.utc_time - chi.utc_time).total_seconds() == 2 * 3600
    assert calendar.render_sun_time("summer", 2026, "America/Chicago").utcoffset().total_seconds() == -5 * 3600
    assert all(s.timezone == "America/Chicago" for s in calendar.shade_samples(2026, "America/Chicago"))


def test_crown_shadows_in_austin_fall_north_and_in_feet():
    x, y = geo.from_lonlat(-97.7431, 30.2672, "EPSG:2277")
    shadows = zones.crown_shadows(x, y, 10.0, 8.0, 2026, "EPSG:2277", "America/Chicago")
    assert len(shadows) == 4
    # At 12:00 CDT (17:00 UTC, before solar noon at about 13:30 CDT) the
    # shadow falls north-west; at 16:00 north-east. Near the solstice at 30 N
    # the sun is high, so the shadows are short: well under the tree height.
    noonish = shadows[1]
    assert noonish[1] > y and noonish[0] < x
    assert math.dist(noonish[:2], (x, y)) < 10.0 * 3.28
    late = shadows[3]
    assert late[0] > x


def test_crown_shadows_in_vancouver_are_in_metres():
    x, y = geo.from_lonlat(-123.1207, 49.2827, "EPSG:26910")
    (cx, cy, r), *_ = zones.crown_shadows(x, y, 10.0, 8.0, 2026, "EPSG:26910", "America/Los_Angeles")
    # Radius is the crown radius stretched by 1/sin(elevation): 4 m to about 6 m.
    assert 4.0 < r < 7.0
    assert math.dist((cx, cy), (x, y)) < 15.0


def test_render_sun_in_austin_is_higher_than_in_seattle():
    from s2s import render_task

    sx, sy = 1268954.48, 228375.99
    ax, ay = geo.from_lonlat(-97.7431, 30.2672, "EPSG:2277")
    sea = render_task.sun_angles("summer", 2026, sx, sy)
    aus = render_task.sun_angles("summer", 2026, ax, ay, "EPSG:2277", "America/Chicago")
    assert aus.elevation > sea.elevation + 5
    # 14:00 CDT is only half an hour after Austin's solar noon: the sun is
    # just west of south and high.
    assert 180 < aus.grid_azimuth < 240 and aus.elevation > 70


def test_random_points_round_trip_in_every_crs():
    rng = random.Random(6)
    for code, (_, pts) in CASES.items():
        lon0, lat0 = pts[0]
        for _ in range(20):
            lon, lat = lon0 + rng.uniform(-0.2, 0.2), lat0 + rng.uniform(-0.2, 0.2)
            assert geo.to_lonlat(*geo.from_lonlat(lon, lat, code), code) == pytest.approx((lon, lat), abs=1e-7)
