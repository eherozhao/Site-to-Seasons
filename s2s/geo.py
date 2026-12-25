"""Grid coordinates <-> latitude/longitude, and true -> grid azimuth.

For the projected CRSs of s2s.crs: Lambert Conformal Conic with two standard
parallels (EPSG:2926 Seattle, EPSG:2277 Austin) and Transverse Mercator
(EPSG:26910, UTM 10N, Vancouver), on the GRS 1980 ellipsoid. pyproj is not
available inside Blender, so render_task.py and scene.py use these
closed-form formulas (Snyder, *Map Projections: A Working Manual*, USGS PP
1395, 1987: LCC eqs. 15-1 to 15-11 and 7-9; TM eqs. 8-9 to 8-25) to aim the
sun. Tested against PROJ.

Every function takes ``crs`` (default EPSG:2926, the Seattle grid) and
coordinates in that CRS's own units (US survey feet or metres).
"""

from __future__ import annotations

import math
from functools import lru_cache

from s2s import crs as crs_mod

_A = 6378137.0
_F = 1 / 298.257222101
_E2 = 2 * _F - _F * _F
_E = math.sqrt(_E2)
_EP2 = _E2 / (1 - _E2)


# --- Lambert Conformal Conic ---------------------------------------------------

def _m(phi: float) -> float:
    s = math.sin(phi)
    return math.cos(phi) / math.sqrt(1 - _E2 * s * s)


def _t(phi: float) -> float:
    s = math.sin(phi)
    return math.tan(math.pi / 4 - phi / 2) / ((1 - _E * s) / (1 + _E * s)) ** (_E / 2)


@lru_cache(maxsize=None)
def _lcc(code: str) -> tuple[float, float, float, float]:
    p = crs_mod.PROJECTIONS[code]
    lat1, lat2, lat0 = (math.radians(v) for v in (p.lat1, p.lat2, p.lat0))
    n = (math.log(_m(lat1)) - math.log(_m(lat2))) / (math.log(_t(lat1)) - math.log(_t(lat2)))
    big_f = _m(lat1) / (n * _t(lat1) ** n)
    rho0 = _A * big_f * _t(lat0) ** n
    return n, big_f, rho0, math.radians(p.lon0)


def _lcc_inverse(p, x_m: float, y_m: float) -> tuple[float, float]:
    n, big_f, rho0, lon0 = _lcc(p.code)
    x, y = x_m - p.false_easting_m, y_m - p.false_northing_m
    rho = math.copysign(math.hypot(x, rho0 - y), n)
    theta = math.atan2(x, rho0 - y)
    t = (rho / (_A * big_f)) ** (1 / n)
    lon = theta / n + lon0
    phi = math.pi / 2 - 2 * math.atan(t)
    for _ in range(15):
        s = math.sin(phi)
        nxt = math.pi / 2 - 2 * math.atan(t * ((1 - _E * s) / (1 + _E * s)) ** (_E / 2))
        if abs(nxt - phi) < 1e-14:
            phi = nxt
            break
        phi = nxt
    return math.degrees(lon), math.degrees(phi)


def _lcc_forward(p, lon: float, lat: float) -> tuple[float, float]:
    n, big_f, rho0, lon0 = _lcc(p.code)
    rho = _A * big_f * _t(math.radians(lat)) ** n
    theta = n * (math.radians(lon) - lon0)
    return p.false_easting_m + rho * math.sin(theta), p.false_northing_m + rho0 - rho * math.cos(theta)


# --- Transverse Mercator -------------------------------------------------------

def _meridian(phi: float) -> float:
    e2, e4, e6 = _E2, _E2**2, _E2**3
    return _A * (
        (1 - e2 / 4 - 3 * e4 / 64 - 5 * e6 / 256) * phi
        - (3 * e2 / 8 + 3 * e4 / 32 + 45 * e6 / 1024) * math.sin(2 * phi)
        + (15 * e4 / 256 + 45 * e6 / 1024) * math.sin(4 * phi)
        - (35 * e6 / 3072) * math.sin(6 * phi)
    )


def _tm_forward(p, lon: float, lat: float) -> tuple[float, float]:
    phi, lam = math.radians(lat), math.radians(lon)
    lam0, phi0 = math.radians(p.lon0), math.radians(p.lat0)
    s, c = math.sin(phi), math.cos(phi)
    nu = _A / math.sqrt(1 - _E2 * s * s)
    t = math.tan(phi) ** 2
    cc = _EP2 * c * c
    a = (lam - lam0) * c
    m, m0 = _meridian(phi), _meridian(phi0)
    k0 = p.k0
    x = k0 * nu * (a + (1 - t + cc) * a**3 / 6 + (5 - 18 * t + t * t + 72 * cc - 58 * _EP2) * a**5 / 120)
    y = k0 * (m - m0 + nu * math.tan(phi) * (
        a * a / 2 + (5 - t + 9 * cc + 4 * cc * cc) * a**4 / 24
        + (61 - 58 * t + t * t + 600 * cc - 330 * _EP2) * a**6 / 720))
    return p.false_easting_m + x, p.false_northing_m + y


def _tm_inverse(p, x_m: float, y_m: float) -> tuple[float, float]:
    k0 = p.k0
    m = _meridian(math.radians(p.lat0)) + (y_m - p.false_northing_m) / k0
    e1 = (1 - math.sqrt(1 - _E2)) / (1 + math.sqrt(1 - _E2))
    mu = m / (_A * (1 - _E2 / 4 - 3 * _E2**2 / 64 - 5 * _E2**3 / 256))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1**3 / 32) * math.sin(2 * mu)
            + (21 * e1**2 / 16 - 55 * e1**4 / 32) * math.sin(4 * mu)
            + (151 * e1**3 / 96) * math.sin(6 * mu)
            + (1097 * e1**4 / 512) * math.sin(8 * mu))
    s, c = math.sin(phi1), math.cos(phi1)
    c1 = _EP2 * c * c
    t1 = math.tan(phi1) ** 2
    n1 = _A / math.sqrt(1 - _E2 * s * s)
    r1 = _A * (1 - _E2) / (1 - _E2 * s * s) ** 1.5
    d = (x_m - p.false_easting_m) / (n1 * k0)
    phi = phi1 - (n1 * math.tan(phi1) / r1) * (
        d * d / 2 - (5 + 3 * t1 + 10 * c1 - 4 * c1 * c1 - 9 * _EP2) * d**4 / 24
        + (61 + 90 * t1 + 298 * c1 + 45 * t1 * t1 - 252 * _EP2 - 3 * c1 * c1) * d**6 / 720)
    lam = math.radians(p.lon0) + (
        d - (1 + 2 * t1 + c1) * d**3 / 6
        + (5 - 2 * c1 + 28 * t1 - 3 * c1 * c1 + 8 * _EP2 + 24 * t1 * t1) * d**5 / 120) / c
    return math.degrees(lam), math.degrees(phi)


# --- public --------------------------------------------------------------------

def to_lonlat(x: float, y: float, crs: str = crs_mod.DEFAULT_CRS) -> tuple[float, float]:
    """(longitude, latitude) in degrees of a point in ``crs`` units."""
    p = crs_mod.get(crs)
    xm, ym = x * p.unit_m, y * p.unit_m
    return _lcc_inverse(p, xm, ym) if p.kind == "lcc" else _tm_inverse(p, xm, ym)


def from_lonlat(lon: float, lat: float, crs: str = crs_mod.DEFAULT_CRS) -> tuple[float, float]:
    """(x, y) in ``crs`` units of a longitude and latitude in degrees."""
    p = crs_mod.get(crs)
    xm, ym = _lcc_forward(p, lon, lat) if p.kind == "lcc" else _tm_forward(p, lon, lat)
    return xm / p.unit_m, ym / p.unit_m


def convergence_deg(x: float, y: float, crs: str = crs_mod.DEFAULT_CRS) -> float:
    """Grid azimuth of true north at the point, degrees clockwise from grid
    north. Positive west of the zone's central meridian."""
    p = crs_mod.get(crs)
    if p.kind == "lcc":
        n, _, rho0, _ = _lcc(p.code)
        theta = math.atan2(x * p.unit_m - p.false_easting_m, rho0 - (y * p.unit_m - p.false_northing_m))
        return -math.degrees(theta)
    lon, lat = to_lonlat(x, y, crs)
    x1, y1 = from_lonlat(lon, lat + 1e-4, crs)
    x0, y0 = from_lonlat(lon, lat, crs)
    return math.degrees(math.atan2(x1 - x0, y1 - y0))


def grid_azimuth(true_azimuth_deg: float, x: float, y: float, crs: str = crs_mod.DEFAULT_CRS) -> float:
    """A true azimuth (clockwise from true north) as an azimuth clockwise from
    grid north, the +Y axis of every s2s raster and of the Blender scene.
    The projection is conformal, so one rotation serves every direction."""
    return (true_azimuth_deg + convergence_deg(x, y, crs)) % 360.0
