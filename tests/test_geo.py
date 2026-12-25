"""s2s.geo: EPSG:2926 -> latitude/longitude and grid north vs true north,
in pure Python so render_task.py can aim the sun inside Blender."""

import pytest
from pyproj import Geod, Transformer

from s2s import geo
from tests.blender_safe import assert_blender_safe

# The projection's own geographic CRS, NAD83(HARN), so no datum shift is mixed in.
TO_LL = Transformer.from_crs("EPSG:2926", "EPSG:4152", always_xy=True)
TO_GRID = Transformer.from_crs("EPSG:4152", "EPSG:2926", always_xy=True)
GEOD = Geod(ellps="GRS80")

# The Spheres parcel, Denny Park, and the far corners of the WA North zone.
POINTS = [
    (1268954.48, 228375.99),
    (1268000.0, 233000.0),
    (1150000.0, 150000.0),
    (2200000.0, 420000.0),
]


@pytest.mark.parametrize("x,y", POINTS)
def test_inverse_projection_matches_proj(x, y):
    lon, lat = geo.to_lonlat(x, y)
    elon, elat = TO_LL.transform(x, y)
    assert lon == pytest.approx(elon, abs=1e-8)
    assert lat == pytest.approx(elat, abs=1e-8)


def test_the_spheres_are_where_the_almanac_says():
    lon, lat = geo.to_lonlat(1268954.48, 228375.99)
    assert lat == pytest.approx(47.6156, abs=0.002)
    assert lon == pytest.approx(-122.3394, abs=0.002)


@pytest.mark.parametrize("x,y", POINTS)
@pytest.mark.parametrize("az", [0.0, 90.0, 135.0, 260.0])
def test_true_azimuth_becomes_grid_azimuth(x, y, az):
    import math

    lon, lat = TO_LL.transform(x, y)
    lon2, lat2, _ = GEOD.fwd(lon, lat, az, 50.0)
    x2, y2 = TO_GRID.transform(lon2, lat2)
    expected = math.degrees(math.atan2(x2 - x, y2 - y)) % 360
    assert geo.grid_azimuth(az, x, y) == pytest.approx(expected, abs=0.01)


def test_seattle_true_north_is_about_a_degree_east_of_grid_north():
    # West of the zone's central meridian (-120.83), meridians lean east going north.
    c = geo.convergence_deg(1268954.48, 228375.99)
    assert 0.8 < c < 1.5
    assert geo.grid_azimuth(0.0, 1268954.48, 228375.99) == pytest.approx(c)


def test_runs_in_blenders_python():
    assert_blender_safe("s2s.geo")
