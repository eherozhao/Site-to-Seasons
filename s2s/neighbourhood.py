"""The neighbourhood round a site as separate things the render can draw.

The shade pass casts shadows from ``dsm_occluders.tif`` and keeps doing so;
nothing here feeds it. For the render, the LiDAR surface round the parcel is
split into what a visitor sees:

* ``buildings``: each footprint of buildings.geojson (s2s.footprints)
  extruded from the ground to its roof height, the ROOF_PERCENTILE of the
  DSM inside it. Footprints under PITCHED_MAX_M2 whose DSM rises toward the
  middle get a gable roof along their long axis; the rest are flat.
  Footprints the LiDAR does not see standing (under MIN_BUILDING_M) were
  demolished and are left out, and so is any footprint on the parcel where
  the plan puts plants.
* ``trees``: one tree per local maximum of the canopy height model (DSM -
  DEM) on vegetation, which is canopy above TREE_MIN_M, off every
  footprint and rough (crowns are uneven, roofs are not). Each tree has a
  height, a crown diameter and a conifer flag (tall and narrow).
* ``residual``: tall cells that are neither a footprint nor a crown, in
  blobs of at least RESIDUAL_MIN_M2 (a building the footprint layer
  missed); the render keeps the LiDAR surface there.
* ``ground``: a class per cell, STREET within half a carriageway of a
  centreline, SIDEWALK on the next SIDEWALK_M, PAVING close round a
  building, LAWN elsewhere.

Runs inside Blender (numpy and the standard library only). Coordinates in
are the site's CRS; meshes out are scene metres (s2s.scene_math.SceneFrame).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from s2s.grid import Grid

ROOF_PERCENTILE = 90
MIN_BUILDING_M = 2.0  # roof above ground; lower, the building is gone
TIER_STEP_M = 3.0  # a flat roof spanning more than a storey (and TIER_SHARE of its height) has tiers
TIER_SHARE = 0.25
TIER_MIN_M2 = 40.0
TIER_DEPTH = 2
PITCHED_MAX_M2 = 300.0  # houses: a gable roof when the DSM shows one
PITCHED_MAX_HEIGHT_M = 15.0
MIN_RISE_M = 0.7  # DSM rise from eave to ridge below which a house roof is flat
MAX_PITCH_DEG = 40.0
MIN_EAVE_M = 2.4
SIMPLIFY_M = 0.25
BASE_SINK_M = 0.3  # walls start this far below the lowest ground under them

TREE_MIN_M = 3.0  # canopy above the ground
ROUGH_M = 0.35  # local spread of canopy heights that marks vegetation
FOOTPRINT_CLEAR_M = 1.0  # canopy this close to a footprint is the building's edge
MAX_TREES = 2500
TREE_SPACING_FACTOR = 0.4  # peaks closer than this times the taller one's height are one tree
MIN_GAP_M = 2.5  # no two tree tops closer than this
MIN_CROWN_M = 2.0
MAX_CROWN_M = 18.0
CONIFER_RATIO = 1.8  # height / crown diameter at or above which a tall tree is a conifer
CONIFER_MIN_M = 8.0
RESIDUAL_MIN_M2 = 25.0

STREET_HALF_M = {"highway": 7.0, "arterial": 6.0, "local": 4.0, "alley": 2.5}
SIDEWALK_M = 2.0  # beside each kerb of a highway, arterial or local street
APRON_M = 1.5  # paving round a building

LAWN, STREET, SIDEWALK, PAVING = 0, 1, 2, 3
GROUND_CLASSES = ("lawn", "street", "sidewalk", "paving")


# --- reading ------------------------------------------------------------------------


def load_features(path: str | Path) -> list[dict]:
    doc = json.loads(Path(path).read_text())
    return doc.get("features") or []


def footprint_rings(features: list[dict]) -> list[np.ndarray]:
    """The outer ring of every footprint, (N, 2) in CRS units, open (no
    repeated last point), counter-clockwise. Courtyards are not cut out."""
    out = []
    for f in features:
        g = f.get("geometry") or {}
        if g.get("type") == "Polygon":
            polys = [g["coordinates"]]
        elif g.get("type") == "MultiPolygon":
            polys = g["coordinates"]
        else:
            polys = []
        for rings in polys:
            if not rings or len(rings[0]) < 4:
                continue
            r = np.asarray([c[:2] for c in rings[0]], float)
            if np.allclose(r[0], r[-1]):
                r = r[:-1]
            if signed_area(r) < 0:
                r = r[::-1]
            if len(r) >= 3 and abs(signed_area(r)) > 0:
                out.append(r)
    return out


def street_lines(features: list[dict]) -> list[tuple[str, np.ndarray]]:
    out = []
    for f in features:
        g = f.get("geometry") or {}
        kind = (f.get("properties") or {}).get("kind") or "local"
        if g.get("type") == "LineString" and len(g["coordinates"]) >= 2 and kind in STREET_HALF_M:
            out.append((kind, np.asarray([c[:2] for c in g["coordinates"]], float)))
    return out


# --- plane geometry -------------------------------------------------------------------


def signed_area(ring: np.ndarray) -> float:
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def simplify(ring: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker on an open ring; keeps at least a triangle."""
    if len(ring) <= 4:
        return ring
    closed = np.vstack([ring, ring[:1]])
    keep = np.zeros(len(closed), bool)
    keep[0] = keep[-1] = True
    far = int(np.argmax(np.hypot(*(closed - closed[0]).T)))
    keep[far] = True
    stack = [(0, far), (far, len(closed) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        p, q = closed[a], closed[b]
        seg = q - p
        n = math.hypot(*seg)
        pts = closed[a + 1 : b]
        if n == 0:
            d = np.hypot(*(pts - p).T)
        else:
            d = np.abs(seg[0] * (pts[:, 1] - p[1]) - seg[1] * (pts[:, 0] - p[0])) / n
        i = int(np.argmax(d))
        if d[i] > tol:
            k = a + 1 + i
            keep[k] = True
            stack += [(a, k), (k, b)]
    out = closed[keep][:-1]
    return out if len(out) >= 3 else ring


def convex_hull(pts: np.ndarray) -> np.ndarray:
    """Monotone chain; counter-clockwise, open."""
    p = sorted(map(tuple, np.asarray(pts, float)))
    if len(p) <= 2:
        return np.asarray(p)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(p):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.asarray(lower[:-1] + upper[:-1])


def oriented_box(ring: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """(centre, unit long axis, half length, half width) of the minimum-area
    rectangle round the ring (rotating calipers over the hull's edges)."""
    hull = convex_hull(ring)
    best = None
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        n = math.hypot(*e)
        if n == 0:
            continue
        u = e / n
        v = np.array([-u[1], u[0]])
        a, b = hull @ u, hull @ v
        area = (a.max() - a.min()) * (b.max() - b.min())
        if best is None or area < best[0]:
            best = (area, u, v, a, b)
    _, u, v, a, b = best
    centre = u * (a.max() + a.min()) / 2 + v * (b.max() + b.min()) / 2
    half_u, half_v = (a.max() - a.min()) / 2, (b.max() - b.min()) / 2
    if half_v > half_u:
        u, half_u, half_v = v, half_v, half_u
    return centre, u, float(half_u), float(half_v)


def triangulate(ring: np.ndarray) -> list[tuple[int, int, int]]:
    """Ear clipping of a simple counter-clockwise ring; indices into ring.
    A ring it cannot finish (self-touching) falls back to a fan."""
    n = len(ring)
    idx = list(range(n))
    tris: list[tuple[int, int, int]] = []

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    guard = 0
    while len(idx) > 3 and guard < 4 * n * n:
        guard += 1
        m = len(idx)
        for k in range(m):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % m]
            a, b, c = ring[i0], ring[i1], ring[i2]
            if cross(a, b, c) <= 1e-12:
                continue
            ok = True
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = ring[j]
                if cross(a, b, p) >= 0 and cross(b, c, p) >= 0 and cross(c, a, p) >= 0:
                    ok = False
                    break
            if ok:
                tris.append((i0, i1, i2))
                idx.pop(k)
                break
        else:
            break
    if len(idx) == 3:
        tris.append(tuple(idx))
    elif len(idx) > 3:
        tris += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
    return tris


def clip_halfplane(ring: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    """Sutherland-Hodgman: the part of the ring with normal . p >= offset."""
    out = []
    n = len(ring)
    for i in range(n):
        p, q = ring[i], ring[(i + 1) % n]
        dp, dq = p @ normal - offset, q @ normal - offset
        if dp >= 0:
            out.append(p)
        if (dp >= 0) != (dq >= 0):
            t = dp / (dp - dq)
            out.append(p + t * (q - p))
    return np.asarray(out) if out else np.zeros((0, 2))


# --- rasters ---------------------------------------------------------------------------


def _centres(grid: Grid, r0: int, r1: int, c0: int, c1: int):
    xs = grid.x0 + (np.arange(c0, c1) + 0.5) * grid.pixel
    ys = grid.y0 - (np.arange(r0, r1) + 0.5) * grid.pixel
    return np.meshgrid(xs, ys)


def ring_mask(ring: np.ndarray, grid: Grid) -> tuple[tuple[slice, slice], np.ndarray] | None:
    """The cells of ``grid`` whose centre is inside ``ring`` (CRS units), as a
    window and a boolean block; None when the ring misses the grid."""
    c0 = max(0, int(math.floor((ring[:, 0].min() - grid.x0) / grid.pixel)))
    c1 = min(grid.width, int(math.ceil((ring[:, 0].max() - grid.x0) / grid.pixel)) + 1)
    r0 = max(0, int(math.floor((grid.y0 - ring[:, 1].max()) / grid.pixel)))
    r1 = min(grid.height, int(math.ceil((grid.y0 - ring[:, 1].min()) / grid.pixel)) + 1)
    if c1 <= c0 or r1 <= r0:
        return None
    px, py = _centres(grid, r0, r1, c0, c1)
    inside = np.zeros(px.shape, bool)
    closed = np.vstack([ring, ring[:1]])
    for (xi, yi), (xj, yj) in zip(closed[:-1], closed[1:]):
        if yi == yj:
            continue
        crosses = (yi > py) != (yj > py)
        inside ^= crosses & (px < (xj - xi) * (py - yi) / (yj - yi) + xi)
    return (slice(r0, r1), slice(c0, c1)), inside


def label_footprints(rings: list[np.ndarray], grid: Grid) -> np.ndarray:
    """int32 raster: 0 off every footprint, i + 1 on footprint i (a later
    footprint wins where two overlap)."""
    labels = np.zeros(grid.shape, np.int32)
    for i, ring in enumerate(rings):
        hit = ring_mask(ring, grid)
        if hit is None:
            continue
        win, inside = hit
        labels[win][inside] = i + 1
    return labels


def dilate(mask: np.ndarray, cells: int) -> np.ndarray:
    """Grow a boolean mask by ``cells`` (a disc)."""
    if cells <= 0:
        return mask.copy()
    h, w = mask.shape
    padded = np.pad(mask, cells)
    out = np.zeros_like(mask)
    for dr in range(-cells, cells + 1):
        for dc in range(-cells, cells + 1):
            if dr * dr + dc * dc <= cells * cells:
                out |= padded[cells + dr : cells + dr + h, cells + dc : cells + dc + w]
    return out


def erode(mask: np.ndarray, cells: int) -> np.ndarray:
    return ~dilate(~mask, cells)


def _windows(a: np.ndarray, k: int, fill=np.nan) -> np.ndarray:
    """(rows, cols, 2k+1, 2k+1) neighbourhoods, edges padded with ``fill``."""
    from numpy.lib.stride_tricks import sliding_window_view

    return sliding_window_view(np.pad(a, k, constant_values=fill), (2 * k + 1, 2 * k + 1))


def local_spread(a: np.ndarray, k: int = 1) -> np.ndarray:
    """Standard deviation of each cell's (2k+1)^2 neighbourhood, NaN ignored."""
    win = _windows(a.astype(np.float64), k)
    with np.errstate(invalid="ignore"), _quiet():
        return np.nanstd(win, axis=(-1, -2))


class _quiet:
    def __enter__(self):
        import warnings

        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *exc):
        self._w.__exit__(*exc)


# --- buildings -----------------------------------------------------------------------


@dataclass
class Building:
    ring: np.ndarray  # CRS units, CCW, simplified
    base_m: float  # wall foot, metres (the DEM's datum)
    ground_m: float  # median ground under it
    eave_m: float  # top of the walls
    ridge_m: float  # roof top (= eave for a flat roof)
    area_m2: float
    pitched: bool
    on_parcel: bool = False
    tiers: list = field(
        default_factory=list
    )  # [(ring, top_m)]: higher parts of a flat building (a tower on a podium)

    @property
    def height_m(self) -> float:
        return max([self.ridge_m] + [t for _, t in self.tiers]) - self.ground_m


def clip_convex(ring: np.ndarray, hull: np.ndarray) -> np.ndarray:
    """The part of ``ring`` inside the convex counter-clockwise ``hull``."""
    out = ring
    for i in range(len(hull)):
        a, b = hull[i], hull[(i + 1) % len(hull)]
        e = b - a
        normal = np.array([-e[1], e[0]])  # left of the edge is inside
        out = clip_halfplane(out, normal, float(normal @ a))
        if len(out) < 3:
            return np.zeros((0, 2))
    return out


def split_tiers(
    ring: np.ndarray, xy: np.ndarray, h: np.ndarray, unit: float, cell_m2: float, depth: int = TIER_DEPTH
):
    """(podium height, [(ring, top), ...]) of a flat footprint whose roof
    heights ``h`` (metres above ground at cell centres ``xy``) fall into a
    low and a high part: the high part's outline is the footprint clipped to
    the convex hull of its cells (a tower is near enough convex), split
    again up to ``depth`` times. ``h`` at its ROOF_PERCENTILE when it does
    not split."""
    top = float(np.percentile(h, ROOF_PERCENTILE))
    low_p = float(np.percentile(h, 25))
    if depth > 0 and len(h) >= 8 and top - low_p > max(TIER_STEP_M, TIER_SHARE * top):
        cut = (top + low_p) / 2
        high = h >= cut
        if (
            high.sum() * cell_m2 >= TIER_MIN_M2
            and (~high).sum() * cell_m2 >= TIER_MIN_M2
            and len(np.unique(xy[high], axis=0)) >= 3
        ):
            hull = convex_hull(xy[high])
            part = clip_convex(ring, hull) if len(hull) >= 3 else np.zeros((0, 2))
            if len(part) >= 3 and abs(signed_area(part)) * unit * unit >= TIER_MIN_M2:
                podium = float(np.percentile(h[~high], 75))
                sub_top, sub = split_tiers(part, xy[high], h[high], unit, cell_m2, depth - 1)
                return podium, [(part, sub_top)] + sub
    return top, []


def building_heights(
    rings: list[np.ndarray],
    dem: np.ndarray,
    dsm: np.ndarray,
    grid: Grid,
    parcel_mask: np.ndarray | None = None,
) -> list[Building]:
    """One Building per footprint the LiDAR sees standing, heights from the
    DSM and DEM cells inside it."""
    unit = grid.unit_m
    out = []
    for ring in rings:
        hit = ring_mask(ring, grid)
        if hit is None:
            continue
        win, inside = hit
        if inside.sum() < 2:
            continue
        g = dem[win][inside]
        s = dsm[win][inside]
        if not np.isfinite(g).any() or not np.isfinite(s).any():
            continue
        ground = float(np.nanmedian(g))
        roof = float(np.nanpercentile(s, ROOF_PERCENTILE))
        if roof - ground < MIN_BUILDING_M:
            continue
        simple = simplify(ring, SIMPLIFY_M / unit)
        area = abs(signed_area(simple)) * unit * unit
        eave = roof
        pitched = False
        if area < PITCHED_MAX_M2 and roof - ground < PITCHED_MAX_HEIGHT_M:
            _, _, _, half_w = oriented_box(simple)
            rise = roof - float(np.nanpercentile(s, 20))
            rise = min(rise, math.tan(math.radians(MAX_PITCH_DEG)) * half_w * unit)
            rise = min(rise, roof - ground - MIN_EAVE_M)
            if rise >= MIN_RISE_M:
                pitched, eave = True, roof - rise
        on = bool(parcel_mask[win][inside].any()) if parcel_mask is not None else False
        tiers = []
        if not pitched:
            px, py = _centres(grid, win[0].start, win[0].stop, win[1].start, win[1].stop)
            ok = np.isfinite(s) & np.isfinite(g)
            xy = np.column_stack([px[inside][ok], py[inside][ok]])
            podium, tiers = split_tiers(simple, xy, (s - ground)[ok], unit, grid.pixel_m**2)
            tiers = [(r, ground + t) for r, t in tiers]
            if tiers and podium < MIN_BUILDING_M:  # no podium: a plaza round the tower
                (simple, roof), tiers = tiers[0], tiers[1:]
                area = abs(signed_area(simple)) * unit * unit
            elif tiers:
                roof = ground + podium
            eave = roof
        out.append(
            Building(simple, float(np.nanmin(g)) - BASE_SINK_M, ground, eave, roof, area, pitched, on, tiers)
        )
    return out


@dataclass
class Mesh:
    verts: list = field(default_factory=list)  # (x, y, z) scene metres
    faces: list = field(default_factory=list)  # vertex index tuples, CCW seen from outside
    mats: list = field(default_factory=list)  # per face: 0 wall, 1 roof
    height: list = field(default_factory=list)  # per vertex: metres above the building's ground
    eave: list = field(default_factory=list)  # per vertex: the building's eave above its ground
    tone: list = field(default_factory=list)  # per vertex: the building's wall tone, 0-1

    def add(self, pts, h, eave, tone=0.0) -> list[int]:
        start = len(self.verts)
        self.verts.extend(map(tuple, pts))
        self.height.extend(h)
        self.eave.extend([eave] * len(pts))
        self.tone.extend([tone] * len(pts))
        return list(range(start, start + len(pts)))


WALL, ROOF = 0, 1


def _roof_z(b: Building, pts_m: np.ndarray, centre, u, half_w) -> np.ndarray:
    if not b.pitched:
        return np.full(len(pts_m), b.ridge_m)
    v = np.array([-u[1], u[0]])
    d = np.abs((pts_m - centre) @ v)
    return b.ridge_m - (b.ridge_m - b.eave_m) * np.clip(d / max(half_w, 1e-6), 0, 1)


def building_mesh(buildings: list[Building], to_scene) -> Mesh:
    """Walls and roofs of every building in one mesh. ``to_scene`` maps an
    (N, 2) array of CRS coordinates to scene metres."""
    mesh = Mesh()
    for i, b in enumerate(buildings):
        tone = (i * 0.6180339887) % 1.0
        ring = to_scene(b.ring)
        centre, u, _, half_w = oriented_box(ring)
        v = np.array([-u[1], u[0]])
        off = float(centre @ v)
        if b.pitched:
            halves = [clip_halfplane(ring, v, off), clip_halfplane(ring, -v, -off)]
            halves = [h for h in halves if len(h) >= 3 and abs(signed_area(h)) > 1e-6]
            # the outline with the ridge crossings put in, so wall tops follow the gables
            outline = []
            for i in range(len(ring)):
                p, q = ring[i], ring[(i + 1) % len(ring)]
                outline.append(p)
                dp, dq = p @ v - off, q @ v - off
                if dp * dq < 0:
                    outline.append(p + dp / (dp - dq) * (q - p))
            outline = np.asarray(outline)
        else:
            halves, outline = [ring], ring
        top = _roof_z(b, outline, centre, u, half_w)
        g = b.ground_m
        n = len(outline)
        low = mesh.add(
            np.column_stack([outline, np.full(n, b.base_m)]), np.full(n, b.base_m - g), b.eave_m - g, tone
        )
        high = mesh.add(np.column_stack([outline, top]), top - g, b.eave_m - g, tone)
        for i in range(n):
            j = (i + 1) % n
            mesh.faces.append((low[i], low[j], high[j], high[i]))
            mesh.mats.append(WALL)
        for h in halves:
            hz = _roof_z(b, h, centre, u, half_w)
            ids = mesh.add(np.column_stack([h, hz]), hz - g, b.eave_m - g, tone)
            for t in triangulate(h):
                mesh.faces.append(tuple(ids[k] for k in t))
                mesh.mats.append(ROOF)
        for tier_ring, tier_top in b.tiers:
            _prism(mesh, to_scene(tier_ring), b.base_m, tier_top, g, tone)
    return mesh


def _prism(mesh: Mesh, ring: np.ndarray, base: float, top: float, ground: float, tone: float) -> None:
    if signed_area(ring) < 0:
        ring = ring[::-1]
    n = len(ring)
    low = mesh.add(np.column_stack([ring, np.full(n, base)]), np.full(n, base - ground), top - ground, tone)
    high = mesh.add(np.column_stack([ring, np.full(n, top)]), np.full(n, top - ground), top - ground, tone)
    for i in range(n):
        j = (i + 1) % n
        mesh.faces.append((low[i], low[j], high[j], high[i]))
        mesh.mats.append(WALL)
    for t in triangulate(ring):
        mesh.faces.append(tuple(high[k] for k in t))
        mesh.mats.append(ROOF)


# --- trees ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Tree:
    x: float  # CRS units
    y: float
    z: float  # ground, metres
    height_m: float
    crown_m: float  # diameter
    conifer: bool


def vegetation(chm: np.ndarray, footprints: np.ndarray, grid: Grid) -> np.ndarray:
    """Canopy cells: above TREE_MIN_M, clear of every footprint, and rough."""
    clear = int(math.ceil(FOOTPRINT_CLEAR_M / grid.pixel_m))
    with np.errstate(invalid="ignore"):
        tall = chm > TREE_MIN_M
    rough = local_spread(np.where(tall, chm, np.nan), 1) > ROUGH_M
    # a crown is rough as a whole: keep tall cells with enough rough neighbours
    k = max(1, int(round(1.0 / grid.pixel_m)))
    share = np.nanmean(_windows(rough.astype(np.float32), k, 0.0), axis=(-1, -2))
    return tall & (share >= 0.3) & ~dilate(footprints, clear)


def tree_peaks(chm: np.ndarray, veg: np.ndarray, grid: Grid) -> list[tuple[int, int, float]]:
    """(row, col, height) of each tree top: local maxima of the smoothed
    canopy on vegetation, then thinned so no two are closer than
    TREE_SPACING_FACTOR times the taller one's height."""
    c = np.where(veg, chm, np.nan).astype(np.float64)
    with _quiet():
        smooth = np.nanmean(_windows(c, max(1, int(round(1.0 / grid.pixel_m)))), axis=(-1, -2))
        smooth = np.where(veg, smooth, np.nan)
        k = max(1, int(round(1.5 / grid.pixel_m)))
        top = np.nanmax(_windows(smooth, k), axis=(-1, -2))
        raw_top = np.nanmax(_windows(c, max(1, int(round(1.0 / grid.pixel_m)))), axis=(-1, -2))
    with np.errstate(invalid="ignore"):
        peak = veg & (smooth >= top) & np.isfinite(smooth)
    rr, cc = np.nonzero(peak)
    hh = raw_top[rr, cc]  # the crown's top: a cone's tip is sharper than the smoothing
    order = np.argsort(-hh, kind="stable")
    kept: list[tuple[int, int, float]] = []
    cell = 4.0 / grid.pixel_m  # spatial hash, 4 m buckets
    buckets: dict[tuple[int, int], list[int]] = {}
    for i in order:
        r, col, h = int(rr[i]), int(cc[i]), float(hh[i])
        gap = max(MIN_GAP_M, TREE_SPACING_FACTOR * h) / grid.pixel_m
        br, bc = int(r // cell), int(col // cell)
        reach = int(math.ceil(gap / cell))
        near = False
        for dr in range(-reach, reach + 1):
            for dc in range(-reach, reach + 1):
                for j in buckets.get((br + dr, bc + dc), ()):
                    kr, kc, kh = kept[j]
                    if (kr - r) ** 2 + (kc - col) ** 2 < (
                        max(MIN_GAP_M, TREE_SPACING_FACTOR * kh) / grid.pixel_m
                    ) ** 2:
                        near = True
                        break
                if near:
                    break
            if near:
                break
        if not near:
            buckets.setdefault((br, bc), []).append(len(kept))
            kept.append((r, col, h))
    return kept


def crown_diameter(chm: np.ndarray, veg: np.ndarray, peaks, grid: Grid) -> np.ndarray:
    """Per peak: twice the median, over 8 directions, of how far the crown
    reaches (vegetation, below the peak, above half its height), at most
    MAX_CROWN_M."""
    if not peaks:
        return np.zeros(0)
    pr = np.array([p[0] for p in peaks])[:, None]
    pc = np.array([p[1] for p in peaks])[:, None]
    ph = np.array([p[2] for p in peaks])[:, None]
    n_steps = int(MAX_CROWN_M / 2 / grid.pixel_m)
    reach = np.zeros((len(peaks), 8))
    h, w = chm.shape
    for d, ang in enumerate(np.arange(8) * math.pi / 4):
        dr, dc = -math.cos(ang), math.sin(ang)
        alive = np.ones(len(peaks), bool)
        for s in range(1, n_steps + 1):
            r = np.clip(np.rint(pr[:, 0] + dr * s).astype(int), 0, h - 1)
            c = np.clip(np.rint(pc[:, 0] + dc * s).astype(int), 0, w - 1)
            v = chm[r, c]
            with np.errstate(invalid="ignore"):
                ok = veg[r, c] & (v > 0.5 * ph[:, 0]) & (v <= ph[:, 0] + 0.5)
            alive &= ok
            reach[alive, d] = s * grid.pixel_m
            if not alive.any():
                break
    return np.minimum(2 * np.median(reach, axis=1) + grid.pixel_m, MAX_CROWN_M)


def find_trees(
    dem: np.ndarray,
    dsm: np.ndarray,
    footprints: np.ndarray,
    grid: Grid,
    keep_out: list[tuple[float, float, float]] = (),
    centre: tuple[float, float] | None = None,
    max_trees: int = MAX_TREES,
) -> tuple[list[Tree], np.ndarray]:
    """The trees (crowns at least MIN_CROWN_M across), nearest ``centre`` first, at most ``max_trees``, none whose
    trunk is within r metres of a ``keep_out`` (x, y, r) point; and the
    vegetation mask."""
    with np.errstate(invalid="ignore"):
        chm = (dsm - dem).astype(np.float32)
    veg = vegetation(chm, footprints, grid)
    peaks = tree_peaks(chm, veg, grid)
    diam = crown_diameter(chm, veg, peaks, grid)
    trees = []
    per = 1.0 / grid.unit_m
    for (r, c, hgt), dm in zip(peaks, diam):
        if dm < MIN_CROWN_M:  # a speck: a fence post, a wire, a roof edge
            continue
        x, y = grid.center(c, r)
        if any((x - kx) ** 2 + (y - ky) ** 2 < (kr * per) ** 2 for kx, ky, kr in keep_out):
            continue
        z = float(dem[r, c])
        if not math.isfinite(z):
            continue
        conifer = hgt >= CONIFER_MIN_M and hgt / dm >= CONIFER_RATIO
        trees.append(Tree(x, y, z, float(hgt), float(dm), bool(conifer)))
    if centre is not None:
        cx, cy = centre
        trees.sort(key=lambda t: (t.x - cx) ** 2 + (t.y - cy) ** 2)
    return trees[:max_trees], veg


def tree_cover(trees: list[Tree], grid: Grid) -> np.ndarray:
    """Cells within the crown of a tree."""
    out = np.zeros(grid.shape, bool)
    for t in trees:
        rad = t.crown_m / 2 / grid.pixel_m
        c, r = grid.index(t.x, t.y)
        k = int(math.ceil(rad))
        r0, r1, c0, c1 = max(0, r - k), min(grid.height, r + k + 1), max(0, c - k), min(grid.width, c + k + 1)
        if r1 <= r0 or c1 <= c0:
            continue
        yy, xx = np.mgrid[r0:r1, c0:c1]
        out[r0:r1, c0:c1] |= (yy - r) ** 2 + (xx - c) ** 2 <= rad * rad
    return out


def residual(
    dem: np.ndarray, dsm: np.ndarray, footprints: np.ndarray, veg: np.ndarray, trees: list[Tree], grid: Grid
) -> np.ndarray:
    """Tall cells no footprint or crown explains, in blobs big enough to be
    a building the footprint layer missed."""
    with np.errstate(invalid="ignore"):
        tall = (dsm - dem) > TREE_MIN_M
    clear = int(math.ceil(FOOTPRINT_CLEAR_M / grid.pixel_m))
    left = tall & ~dilate(footprints, clear) & ~veg & ~tree_cover(trees, grid)
    k = max(1, int(round(math.sqrt(RESIDUAL_MIN_M2) / 2 / grid.pixel_m)))
    core = erode(left, k)
    return dilate(core, k) & left


# --- ground -----------------------------------------------------------------------------


def _segment_distance(px, py, a, b):
    d = b - a
    n2 = float(d @ d)
    if n2 == 0:
        return np.hypot(px - a[0], py - a[1])
    t = np.clip(((px - a[0]) * d[0] + (py - a[1]) * d[1]) / n2, 0, 1)
    return np.hypot(px - (a[0] + t * d[0]), py - (a[1] + t * d[1]))


def ground_classes(grid: Grid, streets: list[tuple[str, np.ndarray]], footprints: np.ndarray) -> np.ndarray:
    """uint8 per cell: STREET, SIDEWALK, PAVING (round a building) or LAWN."""
    unit = grid.unit_m
    street = np.zeros(grid.shape, bool)
    walk = np.zeros(grid.shape, bool)
    for kind, line in streets:
        half = STREET_HALF_M[kind]
        outer = half + (SIDEWALK_M if kind != "alley" else 0.0)
        pad = outer / unit
        c0 = max(0, int((line[:, 0].min() - pad - grid.x0) / grid.pixel))
        c1 = min(grid.width, int((line[:, 0].max() + pad - grid.x0) / grid.pixel) + 2)
        r0 = max(0, int((grid.y0 - line[:, 1].max() - pad) / grid.pixel))
        r1 = min(grid.height, int((grid.y0 - line[:, 1].min() + pad) / grid.pixel) + 2)
        if c1 <= c0 or r1 <= r0:
            continue
        px, py = _centres(grid, r0, r1, c0, c1)
        d = np.full(px.shape, np.inf)
        for a, b in zip(line[:-1], line[1:]):
            d = np.minimum(d, _segment_distance(px, py, a, b))
        d *= unit
        street[r0:r1, c0:c1] |= d <= half
        walk[r0:r1, c0:c1] |= d <= outer
    apron = dilate(footprints, int(math.ceil(APRON_M / grid.pixel_m)))
    out = np.full(grid.shape, LAWN, np.uint8)
    out[apron] = PAVING
    out[walk] = SIDEWALK
    out[street] = STREET
    return out


def face_classes(classes: np.ndarray) -> np.ndarray:
    """A heightfield quad's class, read from the cell south-east of its
    centre (shape (rows-1, cols-1), as s2s.scene_math.heightfield)."""
    return classes[1:, 1:]


def reduce_mean(band: np.ndarray, grid: Grid, step: int) -> tuple[np.ndarray, Grid]:
    """Coarsen by ``step`` with each block's mean (the ground; NaN ignored)."""
    if step == 1:
        return band, grid
    rows, cols = band.shape[0] // step, band.shape[1] // step
    blocks = band[: rows * step, : cols * step].reshape(rows, step, cols, step).astype(np.float64)
    with _quiet():
        small = np.nanmean(blocks, axis=(1, 3))
    return small.astype(np.float32), Grid(
        x0=grid.x0, y0=grid.y0, width=cols, height=rows, pixel=grid.pixel * step, crs=grid.crs
    )


def cell_values(xs, ys, grid: Grid, values: np.ndarray, fill=0) -> np.ndarray:
    """``values`` (on ``grid``) at points (CRS units); ``fill`` off the grid."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    c = np.floor((xs - grid.x0) / grid.pixel).astype(np.int64)
    r = np.floor((grid.y0 - ys) / grid.pixel).astype(np.int64)
    ok = (c >= 0) & (c < grid.width) & (r >= 0) & (r < grid.height)
    out = np.full(xs.shape, fill, dtype=values.dtype)
    out[ok] = values[r[ok], c[ok]]
    return out


def points_in_ring(xs, ys, ring: np.ndarray) -> np.ndarray:
    """Even-odd test of many points against one open ring."""
    px, py = np.asarray(xs, float), np.asarray(ys, float)
    inside = np.zeros(px.shape, bool)
    closed = np.vstack([ring, ring[:1]])
    for (xi, yi), (xj, yj) in zip(closed[:-1], closed[1:]):
        if yi == yj:
            continue
        crosses = (yi > py) != (yj > py)
        inside ^= crosses & (px < (xj - xi) * (py - yi) / (yj - yi) + xi)
    return inside
