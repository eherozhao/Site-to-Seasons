"""Sun zones from the growing-season sun hours, and the rule that
says which zone each category (and habit) may be planted in."""

from pathlib import Path

import numpy as np
import pytest

from s2s import geotiff, zones
from tests.blender_safe import assert_blender_safe

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.mark.parametrize(
    "hours,zone",
    [(0.0, "shade"), (2.99, "shade"), (3.0, "part_sun"), (5.99, "part_sun"), (6.0, "full_sun"), (11.0, "full_sun")],
)
def test_zone_thresholds_are_the_viewers(hours, zone):
    # The same 3 h / 6 h split the viewer header uses (s2s.viewer).
    assert zones.zone(hours) == zone


def test_zone_thresholds_match_the_viewer_constants():
    from s2s import viewer

    assert (zones.PART_SUN_H, zones.FULL_SUN_H) == (viewer.PART_SUN_H, viewer.FULL_SUN_H)
    assert zones.GROWING_MONTHS == viewer.GROWING_MONTHS


def test_negative_or_missing_sun_is_not_a_zone():
    with pytest.raises(ValueError):
        zones.zone(-1.0)
    with pytest.raises(ValueError):
        zones.zone(float("nan"))


@pytest.mark.parametrize(
    "category,habit,ok,bad",
    [
        ("perennial", "grass", ["part_sun", "full_sun"], ["shade"]),
        ("perennial", "flower_violet", ["part_sun", "full_sun"], ["shade"]),
        ("perennial", "fern", ["shade", "part_sun"], ["full_sun"]),
        ("groundcover", None, ["shade"], ["part_sun", "full_sun"]),
        ("understory_tree", None, ["shade", "part_sun"], ["full_sun"]),
        ("canopy_tree", None, ["shade", "part_sun"], ["full_sun"]),
        ("large_shrub", None, ["shade", "part_sun"], ["full_sun"]),
        ("small_shrub", None, ["part_sun", "full_sun"], ["shade"]),
    ],
)
def test_each_category_has_a_sun_rule(category, habit, ok, bad):
    assert set(ok) <= zones.allowed(category, habit)
    assert not set(bad) & zones.allowed(category, habit)


def test_rules_cover_all_six_categories():
    from s2s import plants

    assert set(zones.RULES) == set(plants.CATEGORY_KEYS)


@pytest.fixture(scope="module")
def sun():
    return geotiff.read(FIXTURES / "spheres_sun_growing.tif")


def test_sun_fixture_is_on_the_open_ground_grid(sun):
    open_ground = geotiff.read(FIXTURES / "spheres_open.tif")
    assert sun.grid == open_ground.grid
    hours = sun.masked()[open_ground.array == 1]
    assert np.isfinite(hours).all()
    assert 0 <= hours.min() and hours.max() < 16


def test_the_plaza_is_mostly_part_sun_and_shade(sun):
    # The site finding the plan is built on: towers leave almost no full sun.
    open_ground = geotiff.read(FIXTURES / "spheres_open.tif").array == 1
    hours = sun.masked()[open_ground]
    full = (hours >= 6).mean()
    part = ((hours >= 3) & (hours < 6)).mean()
    assert full < 0.05
    assert part > 0.35 and (1 - full - part) > 0.3


def test_mean_hours_over_a_polygon_counts_only_open_cells(sun):
    open_ground = geotiff.read(FIXTURES / "spheres_open.tif")
    g = sun.grid
    rows, cols = np.nonzero(open_ground.array == 1)
    r, c = rows[len(rows) // 2], cols[len(cols) // 2]
    x, y = g.x0 + (c + 0.5) * g.pixel, g.y0 - (r + 0.5) * g.pixel
    d = 0.4 * g.pixel
    ring = [(x - d, y - d), (x + d, y - d), (x + d, y + d), (x - d, y + d), (x - d, y - d)]
    assert zones.mean_hours(sun, [ring], open_ground) == pytest.approx(float(sun.array[r, c]), abs=1e-5)
    assert zones.hours_at(sun, x, y) == pytest.approx(float(sun.array[r, c]), abs=1e-5)


def test_runs_in_blenders_python():
    assert_blender_safe("s2s.zones")
