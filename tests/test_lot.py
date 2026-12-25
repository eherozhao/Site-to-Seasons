"""The near-wall share, the overhead camera and the lot verdict
(s2s.viewpoint.assess), on small synthetic sites. No Blender, no network."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from s2s import plangen, styles, viewpoint as vp
from s2s.grid import Grid
from tests.test_plangen import SITES, _gradient, _site

PIX = 0.5
G = Grid(x0=491000.0, y0=5458700.0, width=160, height=160, pixel=PIX, crs="EPSG:26910")  # 80 m square
GROUND = 10.0


def _box(z, x0, y0, x1, y1, h):
    """Raise z over metres (x0..x1 east, y0..y1 south) from the north-west corner."""
    c = (np.arange(G.width) + 0.5) * PIX
    mx, my = np.meshgrid(c, c)
    z[(mx >= x0) & (mx < x1) & (my >= y0) & (my < y1)] = GROUND + h
    return z


def _geometry(lot, walls, plantable=None, area=None, plan=None):
    """A SiteGeometry: ground at GROUND, ``walls`` (x0, y0, x1, y1, h) metres,
    the parcel and its open ground the rectangle ``lot``."""
    z = np.full(G.shape, GROUND, np.float64)
    for w in walls:
        _box(z, *w)
    parcel = _box(np.zeros(G.shape), *lot, 1.0) > 0
    open_ = parcel & (z - GROUND < 0.5)
    x0, y0, x1, y1 = lot
    area = area if area is not None else (x1 - x0) * (y1 - y0)
    return vp.SiteGeometry(z, G, np.full(G.shape, GROUND), G, open_, parcel, area, plantable, plan, z)


def _xy(mx, my):
    return (G.x0 + mx, G.y0 - my)


# a small urban lot: a 5 m x 6 m yard boxed in by two-storey
# houses 0.5 m off every side (the real lot, 55 m2, has a 10 m diagonal clear: The camera check finds it a level view)
TIGHT = ((38, 38, 43, 44), [(30, 30, 50, 37.5, 7), (30, 44.5, 50, 50, 7), (30, 30, 37.5, 50, 7), (43.5, 30, 50, 50, 7)])
# The Spheres block: a big open planting, the towers 30 m off
OPEN = ((10, 10, 60, 60), [(0, 0, 80, 4, 60), (0, 76, 80, 80, 60)])
# 4612 Berkman Dr: 54 m2 between a house and the street, open to the street
LITTLE = ((30, 30, 39, 36), [(30, 20, 39, 29, 6)])


def test_a_wall_close_ahead_fills_the_frame_and_a_far_one_does_not():
    z = _box(np.full(G.shape, GROUND), 0, 30, 80, 31, 7)  # a wall across the north, 30 m from the south edge
    eye = _xy(40, 35)  # 4 m south of it
    near = vp.near_wall_share(z, G, [eye], [GROUND + 1.6], [GROUND], [0.0, 180.0])[0]
    assert near[0] > 0.6 and near[1] == 0.0  # facing it, and with it behind
    far = vp.near_wall_share(z, G, [_xy(40, 45)], [GROUND + 1.6], [GROUND], [0.0])[0, 0]  # 14 m off
    assert far == 0.0
    low = _box(np.full(G.shape, GROUND), 0, 30, 80, 31, 0.6)  # a kerb is not a wall
    assert vp.near_wall_share(low, G, [eye], [GROUND + 1.6], [GROUND], [0.0])[0, 0] == 0.0


def test_score_drops_a_view_whose_near_wall_fills_the_frame():
    s = vp.score(np.array([0.2, 0.2]), np.array([40.0, 40.0]), np.array([100, 90]), near_wall=np.array([0.6, 0.1]))
    assert int(np.argmax(s)) == 1


def test_a_boxed_in_lot_gets_the_overhead_camera_clear_of_its_walls():
    site = _geometry(*TIGHT)
    cells = np.argwhere(site.open)
    o = vp.overhead_view(site.surface, G, site.ground, G, cells[::3], site.open)
    assert o["eye_height_m"] in vp.OVERHEAD_EYES_M and o["pitch_deg"] in vp.OVERHEAD_PITCHES_DEG
    assert o["near_wall_share"] <= vp.NEAR_WALL_MAX and o["cover"] > 0.2


def test_view_surface_raises_footprints_the_lidar_missed_and_drops_trees():
    dem = np.full(G.shape, GROUND)
    dsm = dem.copy()
    c = (np.arange(G.width) + 0.5) * PIX
    mx, my = np.meshgrid(c, c)
    tree = (mx - 20) ** 2 + (my - 20) ** 2 < 16
    dsm[tree] = GROUND + 8 + 2 * np.sin(mx[tree] * 3) * np.cos(my[tree] * 3)  # a rough crown
    dsm[(mx > 50) & (mx < 60) & (my > 50) & (my < 60)] = GROUND + 7  # a house the LiDAR sees
    ring = np.array([_xy(50, 50), _xy(60, 50), _xy(60, 60), _xy(50, 60), _xy(50, 50)])[::-1]
    out = vp.view_surface(dsm, G, dem, [ring])
    assert out[110, 110] == pytest.approx(GROUND + 7, abs=0.5)  # the footprint stands
    assert out[40, 40] == GROUND  # the tree is drawn as a tree, not a wall


@pytest.mark.parametrize("case, verdict, mode", [
    (TIGHT, "tight", "overhead"),
    (OPEN, "ok", "eye_level"),  # the Spheres
    (LITTLE, "little_garden", "eye_level"),  # 4612 Berkman Dr
])
def test_verdicts(case, verdict, mode):
    v = vp.assess(_geometry(*case))
    assert v["verdict"] == verdict and v["cameraMode"] == mode
    assert v["badge"] == vp.BADGES[verdict]
    assert v["reason"] and v["plantableM2"] > 0
    if verdict == "tight":
        assert v["levelNearWallShare"] > vp.NEAR_WALL_MAX
        assert v["reason"] == ("This lot is tightly enclosed by buildings, so we'll show your garden from above "
                               "instead of at eye level.")
    if verdict == "little_garden":
        assert v["reason"] == "Only 54 m² is open ground: expect a small courtyard planting."


def test_mostly_building():
    # 500 W 2nd St, Austin: 36 m2 of open ground on a 3,331 m2 parcel
    v = vp.assess(_geometry(*LITTLE, plantable=35.8, area=3330.7), mostly_building_note="Mostly building")
    assert v["verdict"] == "mostly_building" and v["cameraMode"] is None and v["badge"] == "Mostly building"
    assert v["reason"].startswith("Mostly building")


def test_an_old_camera_facing_a_wall_is_measured_and_the_search_finds_a_better_one():
    # Waterfall Garden Park before the fix: the plan's camera stood 3 m from a wall and faced it
    lot = (20, 20, 40, 30)
    walls = [(20, 16, 40, 20, 8)]
    eye, target = _xy(30, 23), _xy(30, 13)
    plan = {"features": [{"type": "Feature", "properties": {"kind": "viewpoint", "eye_height_m": 1.6,
                                                             "target_height_m": 1.6},
                          "geometry": {"type": "LineString", "coordinates": [list(eye), list(target)]}}]}
    v = vp.assess(_geometry(lot, walls, plan=plan))
    assert v["planCameraNearWallShare"] > vp.NEAR_WALL_MAX  # the render was mostly wall
    assert v["cameraMode"] == "eye_level" and v["levelNearWallShare"] <= vp.NEAR_WALL_MAX  # turning round works


def test_a_unit_2g_plan_records_its_camera_and_the_verdict_uses_it():
    plan = {"features": [{"type": "Feature", "properties": {
        "kind": "viewpoint", "eye_height_m": 6.5, "target_height_m": 0.3, "mode": "overhead",
        "near_wall_share": 0.1, "level_near_wall_share": 0.8, "level_planting_share": 0.2, "planting_share": 0.7},
        "geometry": {"type": "LineString", "coordinates": [list(_xy(40, 40)), list(_xy(40, 31))]}}]}
    v = vp.assess(_geometry(*OPEN, plan=plan))
    assert (v["verdict"], v["source"], v["levelNearWallShare"]) == ("tight", "plan", 0.8)


def test_the_verdict_carries_no_ids_or_paths():
    v = vp.assess(_geometry(*TIGHT))
    text = json.dumps(v)
    for bad in ("/home", "/local", "/Users"):
        assert bad not in text
    assert set(v) == {"verdict", "badge", "reason", "viewClear", "plantableM2", "plantableShare", "areaM2", "cameraMode",
                      "levelNearWallShare", "levelPlantingShare", "planCameraNearWallShare", "source", "thresholds"}


def test_plangen_goes_overhead_when_walls_box_the_eye_in():
    crs, x0, y0, unit = SITES["metre"]
    parcel, sun = _site(crs, x0, y0, _gradient, unit)
    occ = Grid(x0=x0 - 100, y0=y0 + 100, width=520, height=500, pixel=0.5, crs=crs)
    surface = np.zeros(occ.shape, np.float32)
    # walls 7 m tall on a 3 m grid over the whole parcel: no eye-level view without a wall in front
    c = (np.arange(occ.width) + 0.5) * 0.5 - 100
    r = (np.arange(occ.height) + 0.5) * 0.5 - 100
    gx, gy = np.meshgrid(c, r)
    surface[((gx % 3.0) < 0.5) | ((gy % 3.0) < 0.5)] = 7.0
    sun.surface, sun.surface_grid, sun.ground = surface, occ, np.zeros(sun.grid.shape, np.float32)
    sun.view_surface = surface
    p = plangen.make_plan(parcel, sun, styles.load_style("pnw_woodland"), seed=1)
    v = next(f for f in p.doc["features"] if f["properties"]["kind"] == "viewpoint")["properties"]
    assert v["mode"] == "overhead" and v["eye_height_m"] in vp.OVERHEAD_EYES_M
    assert v["level_near_wall_share"] > vp.NEAR_WALL_MAX
    assert v["view_clear"] is (v["near_wall_share"] <= vp.NEAR_WALL_MAX)  # recorded honestly either way
    assert v["target_height_m"] == pytest.approx(0.3, abs=0.05)
    (ex, ey), (tx, ty) = next(f for f in p.doc["features"] if f["properties"]["kind"] == "viewpoint")["geometry"][
        "coordinates"]
    pitch = math.degrees(math.atan2(0.3 - v["eye_height_m"], math.dist((ex, ey), (tx, ty)) / (1 / unit)))
    assert min(abs(pitch - p) for p in vp.OVERHEAD_PITCHES_DEG) < 1.0


def test_an_overhead_camera_that_still_faces_walls_is_flagged_not_hidden():
    # The camera check review: 2641 Mayfair Ave N's overhead view rendered 47% near wall. A plan that records it
    # gets a tight verdict whose reason says the walls remain, and viewClear False.
    plan = {"features": [{"type": "Feature", "properties": {
        "kind": "viewpoint", "eye_height_m": 12.0, "target_height_m": 0.3, "mode": "overhead", "view_clear": False,
        "near_wall_share": 0.47, "level_near_wall_share": 0.74, "level_planting_share": 0.1, "planting_share": 0.5},
        "geometry": {"type": "LineString", "coordinates": [list(_xy(40, 40)), list(_xy(40, 31))]}}]}
    v = vp.assess(_geometry(*OPEN, plan=plan))
    assert v["verdict"] == "tight" and v["viewClear"] is False
    assert "walls will still fill much of the picture" in v["reason"]
    assert "instead of at eye level" not in v["reason"]  # no claim that the overhead view solves it


def test_a_yard_in_a_shaft_of_towers_is_flagged_by_the_search_too():
    # a 3 m x 3 m yard between 40 m towers: no eye height or pitch clears the walls
    walls = [(30, 30, 50, 38.5, 40), (30, 41.5, 50, 50, 40), (30, 30, 38.5, 50, 40), (41.5, 30, 50, 50, 40)]
    site = _geometry((38.5, 38.5, 41.5, 41.5), walls, plantable=30.0, area=400.0)
    o = vp.overhead_view(site.surface, G, site.ground, G, np.argwhere(site.open), site.open)
    assert o["near_wall_share"] > vp.NEAR_WALL_MAX
    v = vp.assess(site)
    assert v["verdict"] == "tight" and v["viewClear"] is False and "still fill" in v["reason"]


def test_a_boxed_in_yard_the_overhead_camera_clears_says_so():
    v = vp.assess(_geometry(*TIGHT))
    assert v["verdict"] == "tight" and v["viewClear"] is True and "instead of at eye level" in v["reason"]
