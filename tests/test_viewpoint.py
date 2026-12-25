"""The camera looks toward open sky, never into a near wall."""

from __future__ import annotations

import math

import numpy as np
import pytest

from s2s import plangen, styles, viewpoint
from s2s.grid import Grid
from tests.blender_safe import assert_blender_safe
from tests.test_plangen import SITES, _gradient, _site

GRID = Grid(x0=491000.0, y0=5458700.0, width=400, height=400, pixel=0.5, crs="EPSG:26910")  # 200 m
GROUND = 10.0
EYE = (491100.0, 5458600.0)  # the middle


def _surface(walls):
    """Flat ground with walls: (mx0, my0, mx1, my1, height) in metres from the eye, y north."""
    z = np.full(GRID.shape, GROUND, np.float32)
    c = (np.arange(400) + 0.5) * 0.5 - 100
    ex, ny = np.meshgrid(c, -c)
    for x0, y0, x1, y1, h in walls:
        z[(ex >= x0) & (ex <= x1) & (ny >= y0) & (ny <= y1)] = GROUND + h
    return z


def test_runs_in_blenders_python():
    assert_blender_safe("s2s.viewpoint")


def test_open_ground_is_all_sky_above_the_horizon():
    sky, wall = viewpoint.view_openness(_surface([]), GRID, [EYE], [GROUND + 1.6], [0, 90])
    assert sky == pytest.approx(
        0.5, abs=0.04
    )  # a level camera: the upper half of the frame, and the ground falling away
    assert (wall == viewpoint.MAX_RANGE_M).all()


def test_a_near_wall_blocks_the_view_and_fills_the_frame():
    surface = _surface([(-30, 3, 30, 4, 12)])  # a 12 m wall 3 m north of the eye
    sky, wall = viewpoint.view_openness(surface, GRID, [EYE], [GROUND + 1.6], [0, 180])
    assert wall[0, 0] == pytest.approx(3.0, abs=0.6) and wall[0, 1] == viewpoint.MAX_RANGE_M
    assert sky[0, 0] < 0.05 and sky[0, 1] == pytest.approx(0.5, abs=0.04)


def test_scoring_prefers_the_open_heading():
    surface = _surface([(-30, 3, 30, 4, 12), (8, -40, 9, 40, 30)])  # wall north, tower east
    heads = np.arange(0, 360, 15.0)
    sky, wall = viewpoint.view_openness(surface, GRID, [EYE], [GROUND + 1.6], heads)
    best = heads[int(np.argmax(viewpoint.score(sky[0], wall[0])))]
    assert 165 <= best <= 270  # south or west, away from the wall and the tower


def test_planting_counts_but_never_wins_a_wall():
    sky = np.array([0.1, 0.4, 0.45])
    wall = np.array([3.0, 40.0, 40.0])
    planting = np.array([100, 90, 10])
    s = viewpoint.score(sky, wall, planting)
    assert (
        int(np.argmax(s)) == 1
    )  # the wall view sees most planting; the open view with little planting loses too


def test_plangen_turns_the_camera_toward_open_sky():
    """The synthetic L-shaped parcel with a tall wall just north of where
    plangen's camera used to stand: the camera no longer faces it."""
    crs, x0, y0, unit = SITES["metre"]
    parcel, sun = _site(crs, x0, y0, _gradient, unit)
    st = styles.load_style("pnw_woodland")
    before = plangen.make_plan(parcel, sun, st, seed=1)
    (ex, ey), (tx, ty) = next(f for f in before.doc["features"] if f["properties"]["kind"] == "viewpoint")[
        "geometry"
    ]["coordinates"]
    heading = math.atan2(tx - ex, ty - ey)
    # an occluder surface (parcel + 30 m, same lattice): a 20 m wall 3 m ahead of the old camera
    occ = Grid(
        x0=sun.grid.x0 - 60 * sun.grid.pixel,
        y0=sun.grid.y0 + 60 * sun.grid.pixel,
        width=sun.grid.width + 120,
        height=sun.grid.height + 120,
        pixel=sun.grid.pixel,
        crs=crs,
    )
    surface = np.zeros(occ.shape, np.float32)
    c = occ.x0 + (np.arange(occ.width) + 0.5) * occ.pixel
    r = occ.y0 - (np.arange(occ.height) + 0.5) * occ.pixel
    gx, gy = np.meshgrid(c, r)
    along = (gx - ex) * math.sin(heading) + (gy - ey) * math.cos(heading)
    across = -(gx - ex) * math.cos(heading) + (gy - ey) * math.sin(heading)
    surface[(along > 3) & (along < 4) & (np.abs(across) < 15)] = 20.0
    sun.surface, sun.surface_grid, sun.ground = surface, occ, np.zeros(sun.grid.shape, np.float32)
    after = plangen.make_plan(parcel, sun, st, seed=1)
    (ex2, ey2), (tx2, ty2) = next(f for f in after.doc["features"] if f["properties"]["kind"] == "viewpoint")[
        "geometry"
    ]["coordinates"]
    sky, wall = viewpoint.view_openness(
        surface, occ, [(ex2, ey2)], [viewpoint.EYE_HEIGHT_M], [math.degrees(math.atan2(tx2 - ex2, ty2 - ey2))]
    )
    assert wall[0, 0] >= viewpoint.WALL_MIN_M


def test_the_camera_pitches_down_to_frame_near_planting():
    # planting 3 m ahead: looking level it sits below the frame (atan(1.6/3) = 28 deg > 16 deg)
    near = float(viewpoint.pitch_for(3.0))
    assert near == viewpoint.MIN_PITCH_DEG
    assert viewpoint.min_visible_m(near) < viewpoint.min_visible_m(0.0)
    assert float(viewpoint.pitch_for(200.0)) == 0.0  # far planting: level
    mid = float(viewpoint.pitch_for(10.0))
    below = math.degrees(math.atan(viewpoint.EYE_HEIGHT_M / 10.0))
    assert mid - viewpoint.HALF_V_DEG < -below < mid  # inside the frame's lower half


def test_sky_is_capped_and_a_boxed_in_view_loses():
    wall = np.array([40.0, 40.0, 40.0])
    s = viewpoint.score(np.array([0.6, 0.2, 0.02]), wall, np.array([60, 100, 100]))
    assert int(np.argmax(s)) == 1  # more planting beats sky past SKY_CAP; under SKY_MIN sky loses


def test_plangen_records_the_pitch_in_the_target_height():
    crs, x0, y0, unit = SITES["metre"]
    parcel, sun = _site(crs, x0, y0, _gradient, unit)
    p = plangen.make_plan(parcel, sun, styles.load_style("pnw_woodland"), seed=1)
    vp = next(f for f in p.doc["features"] if f["properties"]["kind"] == "viewpoint")
    assert 0 < vp["properties"]["target_height_m"] < viewpoint.EYE_HEIGHT_M  # looking down at the planting


def test_planting_must_fill_the_lower_half_of_the_frame():
    g = Grid(x0=0.0, y0=100.0, width=200, height=200, pixel=0.5, crs="EPSG:26910")
    planting = np.zeros(g.shape, bool)
    planting[100:200, :] = True  # the south half; the eye at the middle
    eye = [(50.0, 50.0)]
    south, north = viewpoint.planting_cover(planting, g, eye, [180.0, 0.0], -10.0)[0]
    assert south > 0.9 and north < 0.05
    level, down = viewpoint.planting_cover(planting, g, eye, [180.0, 180.0], [[0.0, -10.0]])[0]
    assert down >= level  # looking down puts more of the planting in frame
    s = viewpoint.score(np.array([0.2, 0.2]), np.array([40.0, 40.0]), np.array([100, 100]),
                        cover=np.array([0.1, 0.5]))
    assert s[1] - s[0] == pytest.approx(viewpoint.COVER_PENALTY)


def test_a_pitched_camera_keeps_the_sky_of_its_direction():
    # pitched down, every heading sees little sky; the level frame tells an open street from a wall
    s = viewpoint.score(np.array([0.06, 0.002]), np.array([12.0, 9.0]), np.array([53, 57]),
                        level_sky=np.array([0.25, 0.10]))
    assert int(np.argmax(s)) == 0
