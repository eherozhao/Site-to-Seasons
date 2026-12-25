"""Sun zones for the planting plan.

The plan is laid out from the parcel's growing-season sun: the mean of the
April-September sun-hours rasters (hours of direct sun a day),
split at the viewer's thresholds into full sun (6 h or more), part sun
(3-6 h) and shade (under 3 h). ``RULES`` says which zones each category may
be planted in; a habit (plants/categories.yaml) can narrow its category's
rule, so ferns, filed under perennial, go in shade while meadow grasses
need sun. Standard library and numpy only.
"""

from __future__ import annotations

import math

import numpy as np

GROWING_MONTHS = (4, 5, 6, 7, 8, 9)
PART_SUN_H = 3  # hours of direct sun a day: below is shade
FULL_SUN_H = 6  # at or above is full sun
ZONES = ("shade", "part_sun", "full_sun")

_SHADE, _PART, _FULL = (frozenset(z) for z in (("shade",), ("part_sun",), ("full_sun",)))
RULES: dict[str, frozenset] = {
    # Canopy trees go where their crowns cost the meadow nothing: in shade
    # or part sun, never on the little full sun there is (the plan tests
    # also check their shadows miss the sunniest beds).
    "canopy_tree": _SHADE | _PART,
    "understory_tree": _SHADE | _PART,
    "large_shrub": _SHADE | _PART,
    "small_shrub": _PART | _FULL,
    "perennial": _PART | _FULL,
    "groundcover": _SHADE,
}
HABIT_RULES: dict[tuple[str, str], frozenset] = {
    ("perennial", "fern"): _SHADE | _PART,
    ("perennial", "deer_fern"): _SHADE | _PART,
    ("perennial", "sedge"): _SHADE | _PART,  # woodland Carex
    ("small_shrub", "salal"): _SHADE | _PART,
    ("small_shrub", "oregon_grape"): _SHADE | _PART | _FULL,  # Mahonia takes sun or shade
    # Blossom shrubs need some sun to flower: part sun, not deep shade.
    ("large_shrub", "currant"): _PART | _FULL,
    ("large_shrub", "rhododendron"): _PART,
}


CROWN_CENTRE = 0.62  # crown centre as a share of tree height (scene.py's tree form)
SHADOW_DATE = (6, 21)  # the longest day, when the meadow most needs its sun
SHADOW_HOURS = (10, 12, 14, 16)


def crown_shadows(
    x: float, y: float, height_m: float, spread_m: float, year: int, crs: str = "EPSG:2926", tz: str | None = None
):
    """Where a tree's crown throws its shadow on the ground on SHADOW_DATE
    at SHADOW_HOURS (local time in ``tz``, default America/Los_Angeles):
    (centre x, centre y, radius) in ``crs`` units, one per hour with the sun
    up. The crown is a sphere of ``spread_m`` across centred at CROWN_CENTRE
    of ``height_m``; its shadow is drawn as a circle stretched to the long
    axis of the true ellipse."""
    import datetime

    from s2s import calendar, geo, sun
    from s2s import crs as crs_mod

    per_m = crs_mod.per_m(crs)
    lon, lat = geo.to_lonlat(x, y, crs)
    out = []
    for hour in SHADOW_HOURS:
        when = datetime.datetime(year, *SHADOW_DATE, hour, tzinfo=calendar.zone(tz))
        p = sun.sun_position(when, lat, lon)
        if p.elevation <= 0:
            continue
        az = math.radians(geo.grid_azimuth(p.azimuth, x, y, crs))
        el = math.radians(p.elevation)
        reach = CROWN_CENTRE * height_m / math.tan(el) * per_m
        radius = spread_m / 2 / math.sin(el) * per_m
        out.append((x - reach * math.sin(az), y - reach * math.cos(az), radius))
    return out


def zone(hours: float) -> str:
    if hours is None or math.isnan(hours) or hours < 0:
        raise ValueError(f"sun hours must be >= 0, got {hours!r}")
    if hours >= FULL_SUN_H:
        return "full_sun"
    if hours >= PART_SUN_H:
        return "part_sun"
    return "shade"


def allowed(category: str, habit: str | None = None) -> frozenset:
    """The zones ``category`` (with ``habit``) may be planted in."""
    if habit is not None and (category, habit) in HABIT_RULES:
        return HABIT_RULES[(category, habit)]
    try:
        return RULES[category]
    except KeyError:
        raise ValueError(f"no sun rule for category {category!r}") from None


def fits(category: str, habit: str | None, hours: float) -> bool:
    return zone(hours) in allowed(category, habit)


def _cell(raster, x: float, y: float) -> tuple[int, int]:
    g = raster.grid
    return int((g.y0 - y) // g.pixel), int((x - g.x0) // g.pixel)


def hours_at(raster, x: float, y: float) -> float:
    """Sun hours of the cell holding (x, y), in the raster's CRS units; NaN off the raster."""
    r, c = _cell(raster, x, y)
    band = raster.masked()
    if not (0 <= r < band.shape[0] and 0 <= c < band.shape[1]):
        return float("nan")
    return float(band[r, c])


def _in_ring(px, py, ring) -> np.ndarray:
    ring = np.asarray(ring, dtype=float)
    inside = np.zeros(px.shape, dtype=bool)
    for (xi, yi), (xj, yj) in zip(ring[:-1], ring[1:]):
        if yi == yj:
            continue
        crosses = (yi > py) != (yj > py)
        inside ^= crosses & (px < (xj - xi) * (py - yi) / (yj - yi) + xi)
    return inside


def cells_in(raster, rings) -> np.ndarray:
    """Boolean mask of the cells whose centre lies in the polygon ``rings``
    (outer ring first, then holes)."""
    g = raster.grid
    cx = g.x0 + (np.arange(g.width) + 0.5) * g.pixel
    cy = g.y0 - (np.arange(g.height) + 0.5) * g.pixel
    px, py = np.meshgrid(cx, cy)
    inside = _in_ring(px, py, rings[0])
    for hole in rings[1:]:
        inside &= ~_in_ring(px, py, hole)
    return inside


def mean_hours(raster, rings, open_ground=None) -> float:
    """Mean sun hours over the cells of a polygon, open-ground cells only
    when ``open_ground`` (a raster on the same grid, 1 = open) is given."""
    mask = cells_in(raster, rings)
    if open_ground is not None:
        if open_ground.grid != raster.grid:
            raise ValueError("open-ground and sun rasters are not on the same grid")
        mask &= open_ground.array == 1
    band = raster.masked()[mask]
    band = band[np.isfinite(band)]
    if not band.size:  # a sliver smaller than a cell: use the cell under its centre
        ring = np.asarray(rings[0], dtype=float)
        return hours_at(raster, *ring[:-1].mean(axis=0))
    return float(band.mean())
