"""The projected coordinate systems Site to Seasons works in, and their units.

Each city keeps its own local CRS so the 0.5 m raster lattice of s2s.grid
stays square and nearly true to ground distance:

* ``EPSG:2926`` NAD83(HARN) / Washington North (ftUS), Seattle.
* ``EPSG:2277`` NAD83 / Texas Central (ftUS), Austin.
* ``EPSG:26910`` NAD83 / UTM zone 10N (metre), Vancouver BC.

Two are in US survey feet and one in metres, so code that measures ground
distance in CRS units asks :func:`unit_m` (metres per CRS unit) instead of
assuming feet. Standard library only: Blender's Python imports it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

M_PER_FT = 1200 / 3937  # US survey foot
FT_PER_M = 3937 / 1200
DEFAULT_CRS = "EPSG:2926"


@dataclass(frozen=True)
class Projection:
    """A projected CRS on the GRS 1980 ellipsoid (NAD83 and its
    realisations differ from it by far less than a pixel)."""

    code: str
    name: str
    unit_m: float  # metres per CRS unit
    kind: str  # "lcc" (Lambert Conformal Conic, 2 standard parallels) or "tm" (Transverse Mercator)
    lat0: float  # degrees
    lon0: float
    false_easting_m: float
    false_northing_m: float
    lat1: float = 0.0  # LCC standard parallels
    lat2: float = 0.0
    k0: float = 1.0  # TM scale on the central meridian

    @property
    def unit(self) -> str:
        return "metre" if self.unit_m == 1.0 else "US survey foot"


def _dms(d: float, m: float = 0.0) -> float:
    return d + math.copysign(m / 60.0, d)


PROJECTIONS: dict[str, Projection] = {
    "EPSG:2926": Projection(
        "EPSG:2926", "NAD83(HARN) / Washington North (ftUS)", M_PER_FT, "lcc",
        lat0=47.0, lon0=_dms(-120, 50), false_easting_m=500000.0, false_northing_m=0.0,
        lat1=_dms(48, 44), lat2=47.5,
    ),
    "EPSG:2277": Projection(
        "EPSG:2277", "NAD83 / Texas Central (ftUS)", M_PER_FT, "lcc",
        lat0=_dms(29, 40), lon0=_dms(-100, 20), false_easting_m=700000.0, false_northing_m=3000000.0,
        lat1=_dms(31, 53), lat2=_dms(30, 7),
    ),
    "EPSG:26910": Projection(
        "EPSG:26910", "NAD83 / UTM zone 10N", 1.0, "tm",
        lat0=0.0, lon0=-123.0, false_easting_m=500000.0, false_northing_m=0.0, k0=0.9996,
    ),
}
SUPPORTED = tuple(PROJECTIONS)


class UnsupportedCRS(ValueError):
    """A CRS Site to Seasons has no projection or unit for."""


def normalize(name: str | None) -> str | None:
    """'EPSG:2926' for 'EPSG:2926', 'epsg:2926' or 'urn:ogc:def:crs:EPSG::2926';
    None when ``name`` names no EPSG code."""
    if not name:
        return None
    upper = str(name).strip().upper()
    if "EPSG" not in upper:
        return None
    code = upper.rsplit(":", 1)[-1]
    return f"EPSG:{code}" if code.isdigit() else None


def get(name: str | None) -> Projection:
    code = normalize(name)
    if code not in PROJECTIONS:
        raise UnsupportedCRS(f"unsupported CRS {name!r}; one of {SUPPORTED}")
    return PROJECTIONS[code]


def is_supported(name: str | None) -> bool:
    return normalize(name) in PROJECTIONS


def unit_m(name: str | None = DEFAULT_CRS) -> float:
    """Metres per horizontal unit of ``name``."""
    return get(name).unit_m


def per_m(name: str | None = DEFAULT_CRS) -> float:
    """Horizontal units of ``name`` per metre (exactly FT_PER_M for feet)."""
    u = get(name).unit_m
    return FT_PER_M if u == M_PER_FT else 1.0 / u
