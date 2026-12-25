"""A sun-led planting plan for any parcel, in any style.

    python -m s2s.plangen --terrain build/sites/austin/<key>/terrain \\
        --parcel data/raw/sites/<key>/parcel.geojson --style hill_country --out plan.geojson

The same zone rules as the planting plan's Spheres plan (scripts/make_demo_plan.py),
generalised from that one hand-placed parcel to whatever s2s.lookup finds:

1. **Sun.** The growing-season (April-September) mean of the daily sun
   hours, computed here from the site's terrain with s2s.shade's ray march:
   90 samples (6 months x 15 hours on the 15th, the shade step's own
   calendar in the site's time zone). This is the same number the
   shade + summarize steps produce, so the plan can be drawn first.
2. **Open ground**: parcel cells where DSM - DEM < 0.5 m (no tree, roof or
   wall), shrunk by a 0.3 m opening so slivers are dropped.
3. **The visitor** stands where the most plantable ground is in view before
   a wall, hedge or trunk blocks it (rays over the open-ground mask, a 50
   degree fan, 24 directions; ties look north, so the planting is lit from
   behind), and a path in the style's surface winds from their feet along
   the view.
4. **Trees** go on a staggered lattice where the style's zone rule allows
   them; with ``canopy_shadow_check`` (Seattle styles) a canopy tree whose
   crown shadow on 21 June, 10:00-16:00, would cover the sunniest ground
   is moved or left out. In ``hill_country`` the trees go on the open, sunny
   ground instead, to make shade.
5. **Beds**: the rest of the open ground is cut into long drifts along the
   view (a stretched Voronoi), each planted from the style's ``pick`` for
   its measured sun tier (``canopy`` under a canopy tree's year-10 crown,
   ``_edge`` beside the path) with a plant whose zone rule fits the bed's
   mean sun. **Accents** (agave, prickly pear) take the sunniest cells.

Every feature records ``category``, ``habit``, ``species`` (a label),
``sun_hours`` (the measured growing-season mean) and ``reason``. Writes the
plan and a short design note next to it. Deterministic for a given seed.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from s2s import calendar, crs as crs_mod, geotiff, plants, shade, styles as styles_mod, viewpoint, zones
from s2s.grid import Grid
from s2s.parcel import Parcel, load_parcel

OPEN_BELOW_M = 0.5  # DSM - DEM: open ground (as tests/fixtures/spheres_open.tif)
OPENING_M = 0.3
EDGE_INSET_M = 0.05  # beds stop this far inside the parcel and open-ground edges
PATH_EDGE_M = 1.2  # beds closer than this to the path take the low edging plants
CLEAR_OF_EYE_M = 4.0  # no large shrub or tree this close to the visitor
EYE_INSET_M = 1.2
MIN_PLANTABLE_M2 = 12.0
MIN_PATH_M = 5.0
SHADE_EVERY_M = 0.5  # sample spacing of the drift seeds' frame
SEED = 2026
YEAR = 2026
# Canopy trees: one per m2_per_tree of plantable ground, at most max, on a
# lattice_m lattice, gap_m apart; a style's canopy.layout overrides.
CANOPY_LAYOUT = {"m2_per_tree": 160.0, "max": 6, "lattice_m": 8.0, "gap_m": 7.0}


class PlanGenError(ValueError):
    """No plan can be drawn for this parcel (too little open ground)."""


@dataclass
class SiteSun:
    """The site's growing-season sun and open ground, on the DEM grid."""

    grid: Grid
    hours: np.ndarray  # float32 hours a day, NaN off the surface
    open: np.ndarray  # bool, DSM - DEM < OPEN_BELOW_M
    timezone: str
    # The occluder surface (parcel + 300 m) and the ground on the DEM
    # grid, for the camera's sky and wall test; None leaves them out.
    surface: np.ndarray | None = None
    surface_grid: Grid | None = None
    ground: np.ndarray | None = None
    # The walls the render draws (footprint buildings and the LiDAR
    # blobs scene.py keeps, viewpoint.view_surface), for the near-wall share
    # only; None: ``surface``. The shade never reads it.
    view_surface: np.ndarray | None = None

    def raster(self, band: np.ndarray, nodata=None) -> geotiff.Raster:
        return geotiff.Raster(array=band.astype(np.float32), grid=self.grid, nodata=nodata)

    @property
    def sun_raster(self) -> geotiff.Raster:
        return self.raster(np.where(np.isnan(self.hours), -1.0, self.hours), nodata=-1.0)

    @property
    def open_raster(self) -> geotiff.Raster:
        return self.raster(self.open.astype(np.float32))


# --- sun from the terrain -------------------------------------------------------

def growing_sun(terrain_dir: str | Path, year: int = YEAR, timezone: str | None = None) -> SiteSun:
    """Growing-season mean sun hours on the DEM grid, by s2s.shade's ray march
    over dsm_occluders.tif: one sample per (month, hour) of GROWING_MONTHS x
    calendar.HOURS, each standing for one hour of sun, summed per month and
    averaged over the months (s2s.summarize's arithmetic)."""
    import rasterio

    terrain = Path(terrain_dir)
    dem_path, occ_path = terrain / "dem.tif", terrain / "dsm_occluders.tif"
    tz = timezone or shade.raster_timezone(dem_path)
    grid = Grid.from_raster(dem_path)
    with rasterio.open(occ_path) as ds:
        surface = ds.read(1, masked=True).astype(np.float32).filled(np.nan)
    occ_grid = Grid.from_raster(occ_path)
    north = shade.true_north_bearing(grid)
    total = np.zeros(grid.shape, np.float32)
    hole = np.zeros(grid.shape, bool)
    for month in zones.GROWING_MONTHS:
        for hour in calendar.HOURS:
            s = calendar.ShadeSample(year, month, hour, tz)
            sun = shade.sun_for(s, grid)
            mask = shade.shadow_mask(surface, occ_grid, grid, (sun.azimuth + north) % 360.0, sun.apparent_elevation)
            total += mask == shade.LIT
            hole |= mask == shade.NODATA
    hours = (total / len(zones.GROWING_MONTHS)).astype(np.float32)
    hours[hole] = np.nan
    with rasterio.open(dem_path) as d, rasterio.open(terrain / "dsm.tif") as s:
        dem = d.read(1, masked=True).filled(np.nan)
        dsm = s.read(1, masked=True).filled(np.nan)
    with np.errstate(invalid="ignore"):
        is_open = (dsm - dem) < OPEN_BELOW_M
    return SiteSun(grid, hours, is_open & ~np.isnan(hours), tz, surface, occ_grid, dem.astype(np.float32))


def write_sun(sun: SiteSun, path: str | Path) -> Path:
    """The growing-season sun as a GeoTIFF (for the design note and tests)."""
    import rasterio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=sun.grid.width, height=sun.grid.height, count=1,
                       dtype="float32", crs=sun.grid.crs, transform=sun.grid.transform, nodata=-1.0,
                       compress="deflate") as ds:
        ds.write(np.where(np.isnan(sun.hours), -1.0, sun.hours).astype(np.float32), 1)
        ds.update_tags(LAYER="growing_season_sun_hours", MONTHS="4-9", TIMEZONE=sun.timezone)
    return path


# --- geometry helpers -----------------------------------------------------------

def _mask_polygon(mask: np.ndarray, grid: Grid):
    from rasterio.features import shapes
    from rasterio.transform import from_origin
    from shapely.geometry import shape
    from shapely.ops import unary_union

    t = from_origin(grid.x0, grid.y0, grid.pixel, grid.pixel)
    polys = [shape(g) for g, v in shapes(mask.astype(np.uint8), mask=mask, transform=t) if v == 1]
    return unary_union(polys) if polys else None


def _polys(g):
    from shapely.geometry import Polygon

    return [p for p in getattr(g, "geoms", [g]) if isinstance(p, Polygon) and not p.is_empty]


def _ring_coords(p, simplify: float):
    q = p.simplify(simplify, preserve_topology=True).intersection(p)
    parts = _polys(q)
    if not parts:
        return None
    p = max(parts, key=lambda g: g.area)
    return [[[round(x, 3), round(y, 3)] for x, y in r.coords] for r in [p.exterior, *p.interiors]]


class Frame:
    """The view frame: s along the view from the eye, lat to its left, metres."""

    def __init__(self, eye, target, per_m: float):
        self.eye = np.asarray(eye, float)
        d = np.asarray(target, float) - self.eye
        self.u = d / np.linalg.norm(d)
        self.n = np.array([-self.u[1], self.u[0]])
        self.per_m = per_m

    def xy(self, s: float, lat: float) -> tuple[float, float]:
        p = self.eye + (self.u * s + self.n * lat) * self.per_m
        return (round(float(p[0]), 3), round(float(p[1]), 3))

    def sl(self, x: float, y: float) -> tuple[float, float]:
        d = np.array([x, y]) - self.eye
        return float(d @ self.u) / self.per_m, float(d @ self.n) / self.per_m


def _axis(poly):
    """End points of the long axis of the polygon's minimum rotated rectangle."""
    rect = poly.minimum_rotated_rectangle
    c = np.array(rect.exterior.coords)[:4]
    e0, e1 = c[1] - c[0], c[2] - c[1]
    if np.linalg.norm(e0) >= np.linalg.norm(e1):
        a, b = (c[0] + c[3]) / 2, (c[1] + c[2]) / 2
    else:
        a, b = (c[0] + c[1]) / 2, (c[2] + c[3]) / 2
    return a, b


def choose_view(plantable, per_m: float):
    """(eye, target): the visitor at the end of the open ground's long axis
    from which they look north-ish, on open ground, EYE_INSET_M in."""
    from shapely.geometry import LineString, Point

    a, b = _axis(plantable)
    if b[1] - a[1] < 0 or (abs(b[1] - a[1]) < 1e-9 and b[0] < a[0]):
        a, b = b, a  # look north
    inner = plantable.buffer(-EYE_INSET_M * per_m)
    if inner.is_empty:
        inner = plantable
    line = LineString([a, b])
    best = None
    for t in np.linspace(0, 0.5, 51):
        p = line.interpolate(t, normalized=True)
        if inner.contains(p):
            best = p
            break
    if best is None:
        best = inner.representative_point()
    far = None
    for t in np.linspace(1.0, 0.5, 51):
        p = line.interpolate(t, normalized=True)
        if plantable.contains(p) and p.distance(best) > 3 * per_m:
            far = p
            break
    if far is None:
        far = Point(np.asarray(best.coords[0]) + (b - a) / max(np.linalg.norm(b - a), 1e-9) * 10 * per_m)
    return (float(best.x), float(best.y)), (float(far.x), float(far.y))


VIEW_RANGE_M = 18.0
VIEW_HALF_ANGLE = 25.0  # degrees, about a 35 mm lens across a 16:9 frame


def add_view_surface(sun: SiteSun, terrain_dir, parcel_path) -> SiteSun:
    """Set ``sun.view_surface`` from the site's footprints
    (buildings.geojson beside the parcel) and dem_occluders.tif; unchanged
    when either is missing."""
    from s2s import neighbourhood as nb

    b = Path(parcel_path).parent / "buildings.geojson"
    d = Path(terrain_dir) / "dem_occluders.tif"
    if sun.surface is None or not b.is_file() or not d.is_file():
        return sun
    dem_o = geotiff.read(d)
    if dem_o.grid != sun.surface_grid:
        return sun
    rings = nb.footprint_rings(nb.load_features(b))
    sun.view_surface = viewpoint.view_surface(sun.surface, sun.surface_grid, dem_o.masked(), rings)
    return sun


def best_view(main, plantable_mask: np.ndarray, open_mask: np.ndarray, grid: Grid, per_m: float,
              rng: random.Random | None = None, sun: SiteSun | None = None, info: dict | None = None):
    """(eye, target, pitch_deg): the visitor's spot and direction that see the most
    plantable ground. Candidate eyes are open cells of the main open area
    EYE_INSET_M in from its edge; for each of 24 directions, rays fan across
    VIEW_HALF_ANGLE either side and run over the ground until they meet a
    cell that is not open (a wall, a trunk, a hedge), counting the parcel's
    plantable cells they cross. Ties go to looking north, so the planting is
    lit from behind the visitor. The target is 0.6 of the median ray reach
    along the view.

    A view whose near wall (viewpoint.near_wall_share, over the
    render's surface) fills more than viewpoint.NEAR_WALL_MAX of the frame
    loses; when the best still does, the camera goes up over the parcel
    (viewpoint.overhead_view). ``info``, when given, gets the camera mode,
    eye height and the near-wall and planting shares of the eye-level view
    and of the chosen one."""
    from shapely import contains_xy

    inner = main.buffer(-EYE_INSET_M * per_m)
    if inner.is_empty:
        inner = main.buffer(-0.4 * per_m)
    if inner.is_empty:
        inner = main
    px, py = np.meshgrid(grid.x0 + (np.arange(grid.width) + 0.5) * grid.pixel,
                         grid.y0 - (np.arange(grid.height) + 0.5) * grid.pixel)
    cand = np.argwhere(contains_xy(inner, px, py) & open_mask)
    if not len(cand):  # A narrow lot; stand anywhere on its open ground
        cand = np.argwhere(contains_xy(main, px, py) & open_mask)
    info = {} if info is None else info
    info.update(mode="eye_level", eye_height_m=viewpoint.EYE_HEIGHT_M, near_wall_share=None,
                level_near_wall_share=None, level_cover=None, cover=None)
    if not len(cand):
        p = main.representative_point()
        return (p.x, p.y), (p.x, p.y + 10 * per_m), 0.0
    step = max(1, int(len(cand) / 120))
    cand = cand[::step]
    n_steps = int(VIEW_RANGE_M / grid.pixel_m)
    fan = np.radians(np.linspace(-VIEW_HALF_ANGLE, VIEW_HALF_ANGLE, 11))
    az = 2 * np.pi * np.arange(24) / 24  # clockwise from grid north
    ang = az[:, None] + fan[None, :]  # (24, 11)
    i = np.arange(2, n_steps)  # (S,)
    h, w = open_mask.shape
    # Every ray of every candidate at once: (C, 24, 11, S) cells.
    rr = np.rint(cand[:, 0, None, None, None] - np.cos(ang)[None, :, :, None] * i).astype(np.int64)
    cc = np.rint(cand[:, 1, None, None, None] + np.sin(ang)[None, :, :, None] * i).astype(np.int64)
    inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    rr_c, cc_c = np.clip(rr, 0, h - 1), np.clip(cc, 0, w - 1)
    ok = inside & open_mask[rr_c, cc_c]
    alive = np.cumprod(ok, axis=-1).astype(bool)  # open up to the first blocked cell
    reach = np.where(alive.any(-1), i[alive.sum(-1).clip(1) - 1] * 1.0, 0.0)  # (C, 24, 11) last open step
    reach = np.where(alive.sum(-1) > 0, reach, 0.0)
    hit = alive & plantable_mask[rr_c, cc_c]
    # Distinct plantable cells seen per (candidate, direction).
    n_c, n_d = len(cand), len(az)
    group = (np.arange(n_c)[:, None] * n_d + np.arange(n_d)[None, :])[:, :, None, None]
    key = (np.broadcast_to(group, hit.shape)[hit] * (h * w) + (rr_c * w + cc_c)[hit])
    seen = np.bincount(np.unique(key) // (h * w), minlength=n_c * n_d).reshape(n_c, n_d)
    north = np.round(np.cos(az), 3)
    rank = seen.astype(float)
    # The camera looks down at the planting, so the near planting is
    # in frame (s2s.viewpoint.pitch_for).
    dist_m = i * grid.pixel_m  # (S,)
    n_hit = hit.sum(axis=(-1, -2))
    mean_m = np.where(n_hit > 0, (hit * dist_m).sum(axis=(-1, -2)) / np.maximum(n_hit, 1), VIEW_RANGE_M)
    pitch = viewpoint.pitch_for(mean_m)  # (C, D)
    if sun is not None and sun.surface is not None and sun.ground is not None:
        # Across the planting toward open sky, never into a wall within
        # viewpoint.WALL_MIN_M; only planting the pitched frame shows counts.
        framed = hit & (dist_m >= viewpoint.min_visible_m(pitch)[:, :, None, None])
        key_f = np.broadcast_to(group, hit.shape)[framed] * (h * w) + (rr_c * w + cc_c)[framed]
        seen_f = np.bincount(np.unique(key_f) // (h * w), minlength=n_c * n_d).reshape(n_c, n_d)
        exy = np.array([grid.center(int(c), int(r)) for r, c in cand])
        gz = sun.ground[cand[:, 0], cand[:, 1]].astype(float)
        ez = gz + viewpoint.EYE_HEIGHT_M
        ws = sun.surface if sun.view_surface is None else sun.view_surface
        sky, wall = viewpoint.view_openness(sun.surface, sun.surface_grid, exy, ez, np.degrees(az), pitch)
        cover = viewpoint.planting_cover(plantable_mask, grid, exy, np.degrees(az), pitch)
        level, _ = viewpoint.view_openness(sun.surface, sun.surface_grid, exy, ez, np.degrees(az))
        nws = viewpoint.near_wall_share(ws, sun.surface_grid, exy, ez, gz, np.degrees(az), pitch)
        rank = np.round(viewpoint.score(sky, wall, seen_f, cover, level, nws), 3)
    # Best rank (most cells seen without the sky test), then most northward;
    # first candidate and direction on ties.
    order = np.lexsort((-np.arange(n_c * n_d), np.broadcast_to(north, (n_c, n_d)).ravel(), rank.ravel()))
    flat = int(order[-1])
    ci, k = divmod(flat, n_d)
    best = (None, tuple(cand[ci]), float(az[k]), float(np.median(reach[ci, k])))
    (_, (r0, c0), az, reach) = best
    ex, ey = grid.center(int(c0), int(r0))
    dist = max(3.0, 0.6 * reach * grid.pixel_m) * per_m
    if sun is not None and sun.surface is not None and sun.ground is not None:
        info.update(near_wall_share=round(float(nws[ci, k]), 3), level_near_wall_share=round(float(nws[ci, k]), 3),
                    level_cover=round(float(cover[ci, k]), 3), cover=round(float(cover[ci, k]), 3))
        if nws[ci, k] > viewpoint.NEAR_WALL_MAX:
            # no eye-level view clears the near walls: from above, over the open ground of the parcel
            cells = np.argwhere(contains_xy(main, px, py) & open_mask)
            sg = sun.surface_grid
            cxy = np.array([grid.center(int(c), int(r)) for r, c in cells])
            sc = np.clip(np.floor((cxy[:, 0] - sg.x0) / sg.pixel).astype(int), 0, sg.width - 1)
            sr = np.clip(np.floor((sg.y0 - cxy[:, 1]) / sg.pixel).astype(int), 0, sg.height - 1)
            clear = ws[sr, sc] - sun.ground[cells[:, 0], cells[:, 1]] < OPEN_BELOW_M  # not inside a footprint
            cells = cells[clear][:: max(1, int(clear.sum() / 60))]
            if len(cells):
                o = viewpoint.overhead_view(ws, sg, sun.ground, grid, cells, plantable_mask)
                h, p = o["eye_height_m"], o["pitch_deg"]
                d = (h - 0.3) / math.tan(math.radians(-p)) * per_m  # the frame's centre on the ground
                a = math.radians(o["heading_deg"])
                info.update(mode="overhead", eye_height_m=h, near_wall_share=round(o["near_wall_share"], 3),
                            cover=round(o["cover"], 3),
                            view_clear=bool(o["near_wall_share"] <= viewpoint.NEAR_WALL_MAX))
                (ox, oy) = o["eye"]
                return (ox, oy), (ox + math.sin(a) * d, oy + math.cos(a) * d), p
    return (ex, ey), (ex + math.sin(az) * dist, ey + math.cos(az) * dist), float(pitch[ci, k])


def _drifts(region, frame: Frame, rng: random.Random, per_m: float):
    """Cut ``region`` into long drifts: a Voronoi diagram of jittered seeds in
    a frame stretched 2.5 times along the view."""
    from shapely import voronoi_polygons
    from shapely.affinity import affine_transform
    from shapely.geometry import MultiPoint, Polygon

    stretch = 2.5
    a, b = frame.u / per_m / stretch, frame.n / per_m
    to_v = [a[0], a[1], b[0], b[1], -float(frame.eye @ a), -float(frame.eye @ b)]
    m = np.array([[a[0], a[1]], [b[0], b[1]]])
    inv = np.linalg.inv(m)
    off = inv @ np.array([float(frame.eye @ a), float(frame.eye @ b)])
    from_v = [inv[0, 0], inv[0, 1], inv[1, 0], inv[1, 1], off[0], off[1]]
    rv = affine_transform(region, to_v)
    minx, miny, maxx, maxy = rv.bounds
    step = 1.7
    seeds = []
    y, row = miny, 0
    while y <= maxy + step:
        x = minx + (step / 2 if row % 2 else 0)
        while x <= maxx + step:
            seeds.append((x + rng.uniform(-0.35, 0.35) * step, y + rng.uniform(-0.35, 0.35) * step))
            x += step
        y += step * 0.866
        row += 1
    cells = voronoi_polygons(MultiPoint(seeds), extend_to=rv.buffer(5))
    out = []
    for c in cells.geoms:
        piece = affine_transform(c, from_v).intersection(region)
        for p in getattr(piece, "geoms", [piece]):
            if isinstance(p, Polygon) and p.area > 0.5 * per_m * per_m:
                out.append(p)
    return out


def _smooth_hours(hours: np.ndarray, is_open: np.ndarray) -> np.ndarray:
    h = np.where(is_open, np.nan_to_num(hours), 0.0)
    w = is_open.astype(np.float64)
    ph, pw = np.pad(h, 1), np.pad(w, 1)
    num = sum(ph[1 + dr: 1 + dr + h.shape[0], 1 + dc: 1 + dc + h.shape[1]] for dr in (-1, 0, 1) for dc in (-1, 0, 1))
    den = sum(pw[1 + dr: 1 + dr + h.shape[0], 1 + dc: 1 + dc + h.shape[1]] for dr in (-1, 0, 1) for dc in (-1, 0, 1))
    return np.where(den > 0, num / np.maximum(den, 1), 0.0)


# --- the plan ------------------------------------------------------------------

def _inside(parcel: Parcel, grid: Grid) -> np.ndarray:
    """Cells of ``grid`` whose centre is inside the parcel."""
    from shapely import contains_xy

    px, py = np.meshgrid(grid.x0 + (np.arange(grid.width) + 0.5) * grid.pixel,
                         grid.y0 - (np.arange(grid.height) + 0.5) * grid.pixel)
    return contains_xy(parcel.geometry, px, py)


def _plantable(parcel: Parcel, sun: SiteSun, inside: np.ndarray | None = None):
    """(open ground, plantable ground) on the parcel as polygons in the CRS:
    open cells, opened by OPENING_M so slivers between roofs drop out."""
    M = crs_mod.per_m(parcel.crs)
    inside = _inside(parcel, sun.grid) if inside is None else inside
    open_poly = _mask_polygon(sun.open & inside, sun.grid)
    if open_poly is None:
        return None, None
    open_poly = open_poly.intersection(parcel.geometry)
    plantable = open_poly.buffer(-OPENING_M * M, join_style=2).buffer(OPENING_M * M, join_style=2).intersection(open_poly)
    return open_poly, plantable


def plantable_m2(parcel: Parcel, sun: SiteSun) -> float:
    """Square metres of plantable ground on the parcel, by make_plan's own
    rule."""
    if parcel.crs != sun.grid.crs:
        raise PlanGenError(f"parcel in {parcel.crs}, terrain in {sun.grid.crs}")
    _, plantable = _plantable(parcel, sun)
    M = crs_mod.per_m(parcel.crs)
    return 0.0 if plantable is None or plantable.is_empty else float(plantable.area / M / M)


def parcel_sun(parcel: Parcel, sun: SiteSun) -> dict | None:
    """The parcel's growing-season sun from the local ray march, in the shape
    of viewer.json ``parcelSun`` (s2s.viewer.parcel_sun) without the annual
    median, which only the summarize step has. For a site that gets no
    renders (mostly building), so the ranking still shows its sun."""
    from s2s import viewer

    h = sun.hours[_inside(parcel, sun.grid)]
    h = h[~np.isnan(h)]
    if not h.size:
        return None
    n = float(h.size)
    full, part = viewer.FULL_SUN_H, viewer.PART_SUN_H
    return {
        "pixels": int(h.size), "medianAnnual": None, "medianGrowing": round(float(np.median(h)), 2),
        "growingMonths": list(zones.GROWING_MONTHS), "thresholds": {"partSun": part, "fullSun": full},
        "shares": {"fullSun": float((h >= full).sum()) / n, "partSun": float(((h >= part) & (h < full)).sum()) / n,
                   "shade": float((h < part).sum()) / n},
        "source": "local growing-season ray march",
    }


@dataclass
class Plan:
    doc: dict
    rows: list  # (name, category, habit, species, hours, reason)
    plantable_m2: float
    zone_shares: dict  # zone -> share of the open ground


def make_plan(
    parcel: Parcel,
    sun: SiteSun,
    style: styles_mod.Style,
    seed: int = SEED,
    year: int = YEAR,
    name: str = "",
) -> Plan:
    """A sun-led plan for ``parcel`` in ``style`` from the site's sun."""
    from shapely import contains_xy
    from shapely.geometry import LineString, Point
    from shapely.ops import unary_union

    crs = parcel.crs
    if crs != sun.grid.crs:
        raise PlanGenError(f"parcel in {parcel.crs}, terrain in {sun.grid.crs}")
    per_m = crs_mod.per_m(crs)
    M = per_m
    rng = random.Random(seed)
    cats = plants.load_categories(style=style)
    palette = style.palette
    grid = sun.grid
    sun_r, open_r = sun.sun_raster, sun.open_raster

    geom = parcel.geometry
    px, py = (a for a in np.meshgrid(grid.x0 + (np.arange(grid.width) + 0.5) * grid.pixel,
                                     grid.y0 - (np.arange(grid.height) + 0.5) * grid.pixel))
    inside = contains_xy(geom, px, py)
    is_open = sun.open & inside
    open_poly, plantable = _plantable(parcel, sun, inside)
    if open_poly is None:
        raise PlanGenError(f"parcel {parcel.pin}: no open ground (every cell is under a tree, roof or wall)")
    if plantable.is_empty or plantable.area / M / M < MIN_PLANTABLE_M2:
        area = 0.0 if plantable.is_empty else plantable.area / M / M
        raise PlanGenError(f"parcel {parcel.pin}: only {area:.0f} m2 of open ground; at least {MIN_PLANTABLE_M2:.0f} needed")
    # Plant on the largest piece of open ground; the visitor stands on it.
    main = max(_polys(plantable), key=lambda p: p.area)
    plantable_m2 = plantable.area / M / M

    hours = sun.hours
    smooth = _smooth_hours(hours, is_open)
    zone_cells = {z: 0 for z in zones.ZONES}
    for h in hours[is_open]:
        if np.isfinite(h):
            zone_cells[zones.zone(float(h))] += 1
    n_open = max(1, sum(zone_cells.values()))
    zone_shares = {z: round(v / n_open, 3) for z, v in zone_cells.items()}

    main_mask = contains_xy(main, px, py) & is_open
    view = {}
    eye, target, pitch = best_view(main, main_mask, sun.open, grid, M, sun=sun, info=view)
    eye_h = float(view.get("eye_height_m", viewpoint.EYE_HEIGHT_M))
    target_h = max(0.3, eye_h + math.tan(math.radians(pitch)) * math.dist(eye, target) / M)
    frame = Frame(eye, target, M)
    length_m = math.dist(eye, target) / M

    # --- hardscape: a path along the view, a bench, boulders -------------
    hs = style.hardscape
    width = float(hs["path"]["width_m"])
    path_pts = []
    path_m = length_m / 0.6  # the view's median reach
    for s in np.linspace(0.6, path_m, max(3, int(path_m / 2.5) + 1)):
        lat = 0.7 * math.sin(s / max(path_m, 1) * 2 * math.pi) if path_m > 8 else 0.0
        path_pts.append(frame.xy(s, lat))
    path_zone = main.buffer(-(width / 2 + 0.1) * M)
    kept = []
    for p in path_pts:
        if path_zone.contains(Point(p)):
            kept.append(p)
        elif kept:
            break
    hard = []
    path_line = None
    if len(kept) >= 2 and LineString(kept).length / M >= MIN_PATH_M:
        path_line = LineString(kept)
        size = {"width_m": width}
        if hs["path"]["surface"] == "plank":
            size.update(plank_m=0.16, gap_m=0.025)
        hard.append(("path", "LineString", [list(p) for p in kept], size, hs["path"]["name"], hs["path"]["reason"],
                     {"surface": hs["path"]["surface"]}))

    def footprint(t, c, sz):
        from shapely.geometry import Polygon

        if t == "Point":
            return Point(c[0] if isinstance(c[0], (list, tuple)) else c).buffer(sz["size_m"] / 2 * M)
        if t == "Polygon":
            return Polygon(c[0])
        return LineString(c).buffer(sz.get("width_m", 0.1) / 2 * M, cap_style=2)

    taken_fp = [footprint(*h[1:4]) for h in hard]
    if path_line is not None:
        bench_len = 1.6
        for frac, side in ((0.45, 1.6), (0.75, -1.6)):
            q = path_line.interpolate(frac, normalized=True)
            s0, l0 = frame.sl(q.x, q.y)
            a, b = frame.xy(s0 - bench_len / 2, l0 + side), frame.xy(s0 + bench_len / 2, l0 + side)
            fp = LineString([a, b]).buffer(0.25 * M, cap_style=2)
            if main.contains(fp.buffer(0.1 * M)) and not any(fp.intersects(t) for t in taken_fp):
                hard.append(("bench", "LineString", [list(a), list(b)], {"width_m": 0.45, "height_m": 0.45},
                             f"Bench {sum(h[0] == 'bench' for h in hard) + 1}", hs["bench"]["reason"],
                             {"material": hs["bench"]["material"]}))
                taken_fp.append(fp)
                break
        sizes = list(hs["boulder"]["sizes_m"])
        for i, (frac, side) in enumerate(((0.25, -1.4), (0.6, 1.5), (0.9, -1.3))):
            q = path_line.interpolate(frac, normalized=True)
            s0, l0 = frame.sl(q.x, q.y)
            size_m = sizes[i % len(sizes)]
            c = frame.xy(s0, l0 + side)
            fp = Point(c).buffer(size_m / 2 * M)
            if main.contains(fp.buffer(0.05 * M)) and all(fp.distance(t) > 0.15 * M for t in taken_fp):
                hard.append(("boulder", "Point", [list(c)], {"size_m": size_m},
                             f"Boulder {sum(h[0] == 'boulder' for h in hard) + 1}", hs["boulder"]["reason"],
                             {"rock": hs["boulder"].get("rock") or "boulder"} if hs.get("rocks") or hs["boulder"].get("rock")
                             else {}))  # Limestone by the path: the style's boulder rock
                taken_fp.append(fp)
    hard_fp = unary_union(taken_fp) if taken_fp else None

    # --- trees ----------------------------------------------------------
    def hours_at(x, y):
        return zones.hours_at(sun_r, x, y)

    canopy_cat = cats["canopy_tree"]
    sunny = None
    if style.canopy_shadow_check:
        thr = np.nanpercentile(hours[is_open], 80) if is_open.any() else 99
        sunny_mask = is_open & (np.nan_to_num(hours) >= max(thr, zones.PART_SUN_H))
        sunny = _mask_polygon(sunny_mask, grid) if sunny_mask.any() else None

    tree_zone = main.buffer(-1.0 * M)
    eye_pt = Point(eye)
    view_line = LineString([eye, target])

    def tree_ok(x, y, cat, habit, min_gap, taken):
        p = Point(x, y)
        if not tree_zone.contains(p) or p.distance(eye_pt) < CLEAR_OF_EYE_M * M:
            return None
        if path_line is not None and path_line.distance(p) < 1.3 * M:
            return None
        if hard_fp is not None and hard_fp.buffer(0.8 * M).contains(p):
            return None
        if view_line.distance(p) < 1.5 * M and Frame(eye, target, M).sl(x, y)[0] < length_m * 0.6:
            return None  # keep the near view open
        if any(math.dist((x, y), q) < min_gap * M for q in taken):
            return None
        h = hours_at(x, y)
        if not math.isfinite(h) or not style.fits(cat, habit, round(h, 2)):
            return None
        return h

    def lattice(spacing_m, offset):
        minx, miny, maxx, maxy = main.bounds
        step = spacing_m * M
        pts = []
        y, row = miny + step * offset, 0
        while y < maxy:
            x = minx + step * (0.5 if row % 2 else 0.0) + step * offset
            while x < maxx:
                pts.append((x + rng.uniform(-0.2, 0.2) * step, y + rng.uniform(-0.2, 0.2) * step))
                x += step
            y += step * 0.866
            row += 1
        return pts

    trees, taken = [], []

    def shades_sunny(x, y):
        if sunny is None:
            return False
        for cx, cy, r in zones.crown_shadows(x, y, canopy_cat.height_m(10), canopy_cat.spread_m(10), year, crs,
                                             sun.timezone):
            if Point(cx, cy).buffer(r).intersection(sunny).area > 0.08 * sunny.area:
                return True
        return False

    lay = {**CANOPY_LAYOUT, **style.canopy.layout}
    n_canopy = max(1, min(int(lay["max"]), int(plantable_m2 / lay["m2_per_tree"])))
    for i, (x, y) in enumerate(sorted(lattice(lay["lattice_m"], 0.35), key=lambda p: -frame.sl(*p)[0])):
        if len([t for t in trees if t[0] == "canopy_tree"]) >= n_canopy:
            break
        habit, species = style.canopy.trees[len(trees) % len(style.canopy.trees)]
        h = tree_ok(x, y, "canopy_tree", habit, lay["gap_m"], taken)
        if h is None or shades_sunny(x, y):
            continue
        taken.append((x, y))
        trees.append(("canopy_tree", habit, species, x, y, h, style.canopy.role))
    n_under = max(1, min(8, int(plantable_m2 / 90)))
    for x, y in lattice(4.0, 0.15):
        if len([t for t in trees if t[0] == "understory_tree"]) >= n_under:
            break
        k = len([t for t in trees if t[0] == "understory_tree"])
        habit, species = style.understory.trees[k % len(style.understory.trees)]
        h = tree_ok(x, y, "understory_tree", habit, 3.5, taken)
        if h is None:
            continue
        taken.append((x, y))
        trees.append(("understory_tree", habit, species, x, y, h, style.understory.role))

    canopy_crowns = unary_union([Point(t[3], t[4]).buffer(
        canopy_cat.spread_m(10) * canopy_cat.habit(t[1]).spread_scale / 2 * M) for t in trees if t[0] == "canopy_tree"]) \
        if any(t[0] == "canopy_tree" for t in trees) else None

    # --- Limestone on the open ground, never on the path ------------
    rocks = _place_rocks(style, main, path_line, width, hard_fp, trees, eye_pt, view_line, frame, length_m, rng, M)
    for el, t, c, sz, nm, why, extra in rocks:
        hard.append((el, t, c, sz, nm, why, extra))
    if rocks:
        rock_fp = unary_union([Point(r[2][0]).buffer(r[3]["size_m"] / 2 * M) for r in rocks])
        hard_fp = rock_fp if hard_fp is None else hard_fp.union(rock_fp)

    # --- beds -----------------------------------------------------------
    region = plantable.buffer(-EDGE_INSET_M * M, join_style=2)
    if hard_fp is not None:
        region = region.difference(hard_fp.buffer(0.08 * M))
    tiers = {}
    for t in ("shade", "part", "sun", "full"):
        lo, hi = {"shade": (-1, zones.PART_SUN_H), "part": (zones.PART_SUN_H, min(style.bright_h, zones.FULL_SUN_H)),
                  "sun": (min(style.bright_h, zones.FULL_SUN_H), zones.FULL_SUN_H), "full": (zones.FULL_SUN_H, 99)}[t]
        m = is_open & (smooth >= lo) & (smooth < hi)
        tiers[t] = _mask_polygon(m, grid) if m.any() and hi > lo else None
    beds = []
    for piece in _drifts(region, frame, rng, M):
        for t, tpoly in tiers.items():
            if tpoly is None:
                continue
            for p in _polys(piece.intersection(tpoly)):
                if p.area >= 0.5 * M * M:
                    beds.append(p)
    placed, out_beds = [], []
    for p in sorted(beds, key=lambda b: frame.sl(*b.centroid.coords[0])):
        rings = _ring_coords(p, 0.1 * M)
        if rings is None:
            continue
        h = zones.mean_hours(sun_r, rings, open_r)
        if not math.isfinite(h):
            continue
        h = round(h, 2)  # as recorded, so the zone rule holds for the number in the file
        tier = style.tier(h)
        d_path = path_line.distance(p) / M if path_line is not None else 99.0
        under = canopy_crowns is not None and canopy_crowns.contains(p.representative_point())
        near = {k for q, k in placed if q.distance(p) < 0.05 * M}

        def ok(k):
            e = palette[k]
            if not style.fits(e.category, e.habit, h):
                return False
            if e.category == "large_shrub" and (d_path < 1.4 or p.area < 2 * M * M or p.distance(eye_pt) < CLEAR_OF_EYE_M * M):
                return False
            return True

        key = "canopy" if under else tier + ("_edge" if d_path < PATH_EDGE_M else "")
        pool = [k for k in style.pick[key] if ok(k)]
        if not pool and under:
            pool = [k for k in style.pick[tier + ("_edge" if d_path < PATH_EDGE_M else "")] if ok(k)]
        pool = [k for k in pool if k not in near] or pool or [k for k in style.fallback if ok(k)]
        if not pool:
            continue  # nothing in the style fits this sun; leave the ground as mulch
        choice = rng.choice(pool)
        placed.append((p, choice))
        out_beds.append((choice, rings, h, p, "canopy" if under else tier))

    # --- accents on the sunniest cells -----------------------------------
    accents = []
    if style.accents:
        keys = list(style.accents["keys"])
        n = int(plantable_m2 / 100 * float(style.accents.get("per_100_m2", 1)))
        top = float(np.nanpercentile(hours[is_open], 90))
        floor = max(float(style.accents["min_hours"]), top)
        cand = [(float(hours[r, c]), grid.center(c, r)) for r, c in zip(*np.nonzero(is_open))
                if np.isfinite(hours[r, c]) and hours[r, c] >= floor]
        cand.sort(key=lambda t: (-t[0], t[1]))
        inner = region.buffer(-0.6 * M)
        spots = []
        for h, (x, y) in cand:
            if len(spots) >= n:
                break
            pt = Point(x, y)
            if not inner.contains(pt) or any(math.dist((x, y), q) < 2.5 * M for q in spots + taken):
                continue
            if path_line is not None and path_line.distance(pt) < 1.0 * M:
                continue
            if canopy_crowns is not None and canopy_crowns.contains(pt):
                continue
            spots.append((x, y))
            k = keys[len(accents) % len(keys)]
            e = palette[k]
            if style.fits(e.category, e.habit, round(h, 2)):
                accents.append((k, x, y, h))

    # --- the document ---------------------------------------------------
    def r3(v):
        return round(float(v), 3)

    features = [{
        "type": "Feature",
        "properties": {
            "kind": "viewpoint", "name": "persp", "eye_height_m": round(eye_h, 2), "lens_mm": 35,
            "target_height_m": round(target_h, 2),
            "mode": view.get("mode", "eye_level"),  # Eye_level, or overhead when walls box the lot in
            "near_wall_share": view.get("near_wall_share"), "level_near_wall_share": view.get("level_near_wall_share"),
            "level_planting_share": view.get("level_cover"), "planting_share": view.get("cover"),
            # False when even the overhead camera has near walls over NEAR_WALL_MAX
            "view_clear": view.get("view_clear", view.get("near_wall_share") is None
                                   or view["near_wall_share"] <= viewpoint.NEAR_WALL_MAX),
            "note": (f"Visitor where the most plantable ground is in view before a wall or trunk, looking "
                     f"{length_m:.0f} m along the planting (ties: toward north, lit from behind)")
            if view.get("mode") != "overhead" else
            (f"No eye-level view keeps near walls under {viewpoint.NEAR_WALL_MAX:.0%} of the frame: the camera "
             f"looks down {-pitch:.0f} deg from {eye_h:.1f} m over the parcel"
             + ("" if view.get("view_clear", True) else
                f"; near walls still fill {view['near_wall_share']:.0%} of that view")),
        },
        "geometry": {"type": "LineString", "coordinates": [[r3(eye[0]), r3(eye[1])], [r3(target[0]), r3(target[1])]]},
    }]
    for el, t, c, sz, nm, why, extra in hard:
        coords = c[0] if t == "Point" else c
        features.append({"type": "Feature",
                         "properties": {"kind": "hardscape", "element": el, "name": nm, **sz, **extra, "reason": why},
                         "geometry": {"type": t, "coordinates": coords}})
    rows = []
    for i, (cat, habit, species, x, y, h, role) in enumerate(trees, 1):
        z = zones.zone(round(h, 2))  # the zone of the recorded sun_hours
        why = f"{h:.1f} h of sun ({z.replace('_', ' ')}); {role}"
        if cat == "canopy_tree" and style.canopy_shadow_check:
            why += "; its summer shadow misses the sunniest ground"
        elif cat == "canopy_tree":
            why += "; planted on the open, sunny ground to make shade"
        props = {"kind": "planting", "category": cat, "name": f"{'Canopy' if cat == 'canopy_tree' else 'Understory'} tree {i}",
                 "species": species, "sun_hours": round(h, 2), "reason": why}
        if habit:
            props["habit"] = habit
        features.append({"type": "Feature", "properties": props, "geometry": {"type": "Point", "coordinates": [r3(x), r3(y)]}})
        rows.append((props["name"], cat, habit, species, h, why))
    counter = {}
    for choice, rings, h, p, tier in out_beds:
        e = palette[choice]
        prefix = {"shade": "W", "part": "P", "sun": "S", "full": "F", "canopy": "U"}[tier]
        counter[prefix] = counter.get(prefix, 0) + 1
        nm = f"{prefix}{counter[prefix]:02d}"
        species = e.species_for("shade" if tier == "canopy" else tier)
        why = f"{h:.1f} h of sun ({zones.zone(h).replace('_', ' ')}); {e.role}"
        if tier == "canopy":
            why += "; under a canopy tree's crown"
        props = {"kind": "planting", "category": e.category, "name": nm, "species": species, "sun_hours": round(h, 2),
                 "spacing_m": e.spacing_m, "reason": why}
        if e.habit:
            props["habit"] = e.habit
        features.append({"type": "Feature", "properties": props, "geometry": {"type": "Polygon", "coordinates": rings}})
        rows.append((nm, e.category, e.habit, species, h, why))
    for i, (k, x, y, h) in enumerate(accents, 1):
        e = palette[k]
        why = f"{h:.1f} h of sun ({zones.zone(h).replace('_', ' ')}); {e.role}; an accent on the sunniest ground"
        props = {"kind": "planting", "category": e.category, "habit": e.habit, "name": f"Accent {i}",
                 "species": e.species_for("full"), "sun_hours": round(h, 2), "reason": why}
        features.append({"type": "Feature", "properties": props, "geometry": {"type": "Point", "coordinates": [r3(x), r3(y)]}})
        rows.append((props["name"], e.category, e.habit, props["species"], h, why))
    if not any(f["properties"]["kind"] == "planting" for f in features):
        raise PlanGenError(f"parcel {parcel.pin}: no plant of style {style.name} fits the open ground's sun")

    doc = {
        "type": "FeatureCollection",
        "name": name or f"plan_{parcel.pin}",
        "description": f"{style.title} for parcel {parcel.pin}" + (f" ({parcel.address})" if parcel.address else "")
                       + f", laid out by s2s.plangen from the April-September sun hours. {crs}. "
                       "kind=planting: Point = one plant, Polygon = bed at spacing_m, with habit, species (a label "
                       "only), sun_hours and reason; kind=hardscape; kind=viewpoint: the persp camera. Every plant "
                       "stands on open ground of the parcel (LiDAR DSM - DEM < 0.5 m).",
        "style": style.name,
        "seed": seed,
        "crs": {"type": "name", "properties": {"name": crs}},
        "features": features,
    }
    return Plan(doc, rows, plantable_m2, zone_shares)


def _place_rocks(style, main, path_line, path_w, hard_fp, trees, eye_pt, view_line, frame, length_m, rng, M):
    """The style's ``hardscape.rocks``: limestone boulders, outcrops and rubble
    on the open ground of ``main``, ``path_clear_m`` clear of the path's edge,
    off the other hardscape, the tree trunks and the visitor's near view.
    Kinds cycle through ``kinds``; sizes are drawn from ``sizes_m``."""
    from shapely.geometry import Point

    spec = style.hardscape.get("rocks")
    if not spec:
        return []
    n = int(main.area / M / M / 100 * float(spec["per_100_m2"]))
    if n <= 0:
        return []
    kinds = list(spec["kinds"])
    clear = (path_w / 2 + float(spec["path_clear_m"])) * M
    minx, miny, maxx, maxy = main.bounds
    out, spots = [], []
    tries = 0
    while len(out) < n and tries < 60 * n:
        tries += 1
        kind = kinds[len(out) % len(kinds)]
        lo, hi = spec["sizes_m"][kind]
        size = round(rng.uniform(lo, hi), 2)
        x, y = rng.uniform(minx, maxx), rng.uniform(miny, maxy)
        pt = Point(x, y)
        fp = pt.buffer(size / 2 * M)
        if not main.buffer(-0.1 * M).contains(fp):
            continue
        if path_line is not None and path_line.distance(pt) - size / 2 * M < clear:
            continue
        if hard_fp is not None and fp.buffer(0.2 * M).intersects(hard_fp):
            continue
        if pt.distance(eye_pt) < CLEAR_OF_EYE_M * M:
            continue
        if view_line.distance(pt) < (1.2 + size / 2) * M and frame.sl(x, y)[0] < length_m * 0.4:
            continue  # the near view stays open
        if any(math.dist((x, y), (t[3], t[4])) < (0.8 + size / 2) * M for t in trees):
            continue
        if any(math.dist((x, y), q) < (s2 + size) / 2 * M + 0.4 * M for q, s2 in spots):
            continue
        spots.append(((x, y), size))
        c = [round(x, 3), round(y, 3)]
        out.append(("boulder", "Point", [c], {"size_m": size}, f"Limestone {kind} {len(out) + 1}", str(spec["reason"]),
                    {"rock": kind}))
    return out


def design_note(plan: Plan, style: styles_mod.Style, parcel: Parcel, sun_tz: str) -> str:
    counts = {}
    for _, cat, *_ in plan.rows:
        counts[cat] = counts.get(cat, 0) + 1
    shares = ", ".join(f"{z.replace('_', ' ')} {v:.0%}" for z, v in plan.zone_shares.items())
    lines = [
        f"# {style.title}: parcel {parcel.pin}",
        "",
        f"Generated by `python -m s2s.plangen` in the `{style.name}` style; edit the style file "
        f"(plants/styles/{style.name}.yaml) and rerun, not this file.",
        "",
        f"{parcel.address or ''}. {plan.plantable_m2:.0f} m² of open ground. Growing-season (April-September) "
        f"sun on it, {sun_tz} clock: {shares}.",
        "",
        style.description,
        "",
        "Plantings by category: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + ".",
        "",
        "| Name | Category | Habit | Example species | Sun (h/day) | Why |",
        "|---|---|---|---|---|---|",
    ]
    for nm, cat, habit, species, h, why in plan.rows:
        lines.append(f"| {nm} | {cat} | {habit or ''} | {species} | {h:.1f} | {why} |")
    return "\n".join(lines) + "\n"


def generate(
    terrain_dir: str | Path, parcel_path: str | Path, style_name: str, out: str | Path,
    year: int = YEAR, seed: int = SEED, sun: SiteSun | None = None,
) -> Plan:
    """Compute the site's sun (unless given), draw the plan and write it, its
    design note and the growing-season sun raster next to ``out``."""
    parcel = load_parcel(parcel_path)
    style = styles_mod.load_style(style_name)
    sun = sun or growing_sun(terrain_dir, year)
    if sun.view_surface is None and terrain_dir is not None:
        add_view_surface(sun, terrain_dir, parcel_path)
    plan = make_plan(parcel, sun, style, seed, year)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan.doc, indent=1) + "\n")
    out.with_name(out.stem + "_design.md").write_text(design_note(plan, style, parcel, sun.timezone))
    write_sun(sun, out.with_name(out.stem + "_sun_growing.tif"))
    return plan


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Draw a sun-led planting plan for a parcel in a style.")
    ap.add_argument("--terrain", type=Path, required=True, help="directory with dem.tif, dsm.tif, dsm_occluders.tif")
    ap.add_argument("--parcel", type=Path, required=True)
    ap.add_argument("--style", required=True, choices=styles_mod.names())
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--year", type=int, default=YEAR)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    try:
        plan = generate(a.terrain, a.parcel, a.style, a.out, a.year, a.seed)
    except PlanGenError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    n = sum(1 for f in plan.doc["features"] if f["properties"]["kind"] == "planting")
    print(f"{a.out}: style {a.style}, {n} plantings on {plan.plantable_m2:.0f} m2 of open ground")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
