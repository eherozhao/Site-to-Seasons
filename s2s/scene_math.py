"""Geometry for the Blender scene, in numpy and the standard library.

The scene is in metres, +X east and +Y north along the site's CRS grid
(s2s.crs; feet or metres), +Z up
in metres NAVD88 (so the terrain's Z is its real elevation). The horizontal
origin is the centre of the DEM grid; ``SceneFrame`` converts both ways.
Everything here is testable without Blender; scene.py only hands the arrays
to bpy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from s2s.grid import FT_PER_M, M_PER_FT, Grid

LOW_CLUTTER_M = 3.0  # DSM above DEM below this, in the planting, is existing clutter the design replaces
PLANTED_RADIUS_M = 1.2  # how far round a plant counts as the planting
OCCLUDER_THRESHOLD_M = 2.0  # DSM - DEM above this is a tree or a building (spec AC 1)


@dataclass(frozen=True)
class SceneFrame:
    """Scene metres <-> grid coordinates: a translation to (origin_x,
    origin_y) and a scale of ``unit_m`` metres per CRS unit."""

    origin_x: float  # CRS units
    origin_y: float
    unit_m: float = M_PER_FT

    @classmethod
    def centred_on(cls, grid: Grid) -> SceneFrame:
        west, south, east, north = grid.bounds
        return cls((west + east) / 2, (south + north) / 2, grid.unit_m)

    @property
    def per_m(self) -> float:
        return FT_PER_M if self.unit_m == M_PER_FT else 1.0 / self.unit_m

    def to_scene(self, x: float, y: float) -> tuple[float, float]:
        return ((x - self.origin_x) * self.unit_m, (y - self.origin_y) * self.unit_m)

    def to_grid(self, x_m: float, y_m: float) -> tuple[float, float]:
        return (self.origin_x + x_m * self.per_m, self.origin_y + y_m * self.per_m)


def heightfield(
    band: np.ndarray, grid: Grid, frame: SceneFrame, keep_faces: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """A mesh with one vertex at every cell centre and a quad per 2x2 block.

    Returns (vertices (N, 3) float64 in scene metres, quads (M, 4) int32,
    counter-clockwise seen from above). Quads touching a NaN cell, and quads
    where ``keep_faces`` (shape (rows-1, cols-1)) is False, are dropped along
    with vertices no quad uses.
    """
    rows, cols = band.shape
    xs = grid.x0 + (np.arange(cols) + 0.5) * grid.pixel
    ys = grid.y0 - (np.arange(rows) + 0.5) * grid.pixel
    gx, gy = np.meshgrid((xs - frame.origin_x) * frame.unit_m, (ys - frame.origin_y) * frame.unit_m)
    verts = np.column_stack([gx.ravel(), gy.ravel(), band.astype(np.float64).ravel()])

    idx = np.arange(rows * cols).reshape(rows, cols)
    nw, ne = idx[:-1, :-1], idx[:-1, 1:]
    sw, se = idx[1:, :-1], idx[1:, 1:]
    quads = np.stack([sw, se, ne, nw], axis=-1)  # CCW from above: rows run south
    finite = np.isfinite(band)
    keep = finite[:-1, :-1] & finite[:-1, 1:] & finite[1:, :-1] & finite[1:, 1:]
    if keep_faces is not None:
        keep &= keep_faces
    quads = quads[keep]

    used = np.unique(quads)
    remap = np.full(rows * cols, -1, dtype=np.int64)
    remap[used] = np.arange(used.size)
    return verts[used], remap[quads].astype(np.int32)


def low_faces(dsm: np.ndarray, dem: np.ndarray, below_m: float = LOW_CLUTTER_M) -> np.ndarray:
    """Quads of the DSM height field whose every corner stands less than
    ``below_m`` above the ground: planters, kerbs, benches, low hedges."""
    with np.errstate(invalid="ignore"):
        low = ~((dsm - dem) >= below_m)
    return low[:-1, :-1] & low[:-1, 1:] & low[1:, :-1] & low[1:, 1:]


def occluder_faces(dsm: np.ndarray, dem: np.ndarray, threshold_m: float = OCCLUDER_THRESHOLD_M) -> np.ndarray:
    """Quads of the DSM height field with a corner standing ``threshold_m``
    above the ground: the trees and buildings. Shape (rows-1, cols-1)."""
    with np.errstate(invalid="ignore"):
        tall = (dsm - dem) > threshold_m
    return tall[:-1, :-1] | tall[:-1, 1:] | tall[1:, :-1] | tall[1:, 1:]


def outside_of(inner: Grid, outer: Grid) -> np.ndarray:
    """Quads of ``outer``'s height field that are not wholly inside the
    vertex extent of ``inner``'s height field, so a context ring meets the
    inner mesh at its edge. Shape (outer.height-1, outer.width-1)."""
    xs = outer.x0 + (np.arange(outer.width) + 0.5) * outer.pixel
    ys = outer.y0 - (np.arange(outer.height) + 0.5) * outer.pixel
    tol = 1e-6 * inner.pixel
    x_lo, x_hi = inner.x0 + 0.5 * inner.pixel - tol, inner.x0 + (inner.width - 0.5) * inner.pixel + tol
    y_hi, y_lo = inner.y0 - 0.5 * inner.pixel + tol, inner.y0 - (inner.height - 0.5) * inner.pixel - tol
    in_x = (xs >= x_lo) & (xs <= x_hi)
    in_y = (ys <= y_hi) & (ys >= y_lo)
    inside = in_y[:, None] & in_x[None, :]
    wholly = inside[:-1, :-1] & inside[:-1, 1:] & inside[1:, :-1] & inside[1:, 1:]
    return ~wholly


def reduce_max(band: np.ndarray, grid: Grid, step: int) -> tuple[np.ndarray, Grid]:
    """Coarsen by ``step`` keeping each block's maximum (roofs and crowns stay
    tall). Edge blocks that do not fill a whole step are dropped."""
    if step == 1:
        return band, grid
    rows, cols = band.shape[0] // step, band.shape[1] // step
    blocks = band[: rows * step, : cols * step].reshape(rows, step, cols, step)
    with np.errstate(invalid="ignore"):
        small = np.nanmax(blocks, axis=(1, 3)) if np.isnan(blocks).any() else blocks.max(axis=(1, 3))
    return small.astype(np.float32), Grid(x0=grid.x0, y0=grid.y0, width=cols, height=rows, pixel=grid.pixel * step, crs=grid.crs)




def near_points(grid: Grid, xs_ft, ys_ft, radius_m: float) -> np.ndarray:
    """(rows-1, cols-1) mask of the quads of a heightfield on ``grid`` whose
    centre lies within ``radius_m`` of any of the points (CRS units)."""
    rows, cols = grid.height - 1, grid.width - 1
    out = np.zeros((rows, cols), dtype=bool)
    xs, ys = np.asarray(xs_ft, float), np.asarray(ys_ft, float)
    c = np.rint((xs - grid.x0) / grid.pixel - 1).astype(int)
    r = np.rint((grid.y0 - ys) / grid.pixel - 1).astype(int)
    ok = (0 <= r) & (r < rows) & (0 <= c) & (c < cols)
    out[r[ok], c[ok]] = True
    radius = radius_m * (FT_PER_M if grid.unit_m == M_PER_FT else 1.0 / grid.unit_m)
    k = int(math.ceil(radius / grid.pixel))
    padded = np.pad(out, k)
    grown = np.zeros_like(out)
    for dr in range(-k, k + 1):
        for dc in range(-k, k + 1):
            if (dr * dr + dc * dc) * grid.pixel**2 <= radius**2 + 1e-9:
                grown |= padded[k + dr : k + dr + rows, k + dc : k + dc + cols]
    return grown


def parcel_faces(grid: Grid, outline) -> np.ndarray:
    """(rows-1, cols-1) mask of the quads of a heightfield on ``grid`` whose
    centre lies inside the parcel ``outline`` (plan.ParcelOutline)."""
    rows, cols = grid.height - 1, grid.width - 1
    cx = grid.x0 + (np.arange(cols) + 1) * grid.pixel
    cy = grid.y0 - (np.arange(rows) + 1) * grid.pixel
    px, py = (a.ravel() for a in np.meshgrid(cx, cy))
    inside = np.zeros(px.shape, dtype=bool)
    for rings in outline.polygons:
        part = _in_ring(px, py, np.asarray(rings[0], dtype=float))
        for hole in rings[1:]:
            part &= ~_in_ring(px, py, np.asarray(hole, dtype=float))
        inside |= part
    return inside.reshape(rows, cols)


def face_lookup(verts: np.ndarray, faces: np.ndarray, frame: "SceneFrame", grid: Grid, mask: np.ndarray) -> np.ndarray:
    """``mask`` (rows-1, cols-1, on ``grid``) read at each mesh quad's centre."""
    cen = verts[faces][:, :, :2].mean(axis=1)
    x = frame.origin_x + cen[:, 0] * frame.per_m
    y = frame.origin_y + cen[:, 1] * frame.per_m
    c = np.rint((x - grid.x0) / grid.pixel - 1).astype(int)
    r = np.rint((grid.y0 - y) / grid.pixel - 1).astype(int)
    ok = (0 <= r) & (r < mask.shape[0]) & (0 <= c) & (c < mask.shape[1])
    out = np.zeros(len(faces), dtype=bool)
    out[ok] = mask[r[ok], c[ok]]
    return out


GROUND_PAVING = 0  # terrain material indices, in scene.py's material order
GROUND_BED = 1
GROUND_STREET = 2  # The neighbourhood's ground (s2s.neighbourhood)
GROUND_SIDEWALK = 3
GROUND_LAWN = 4


def _in_ring(px: np.ndarray, py: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon for many points against one closed ring."""
    inside = np.zeros(px.shape, dtype=bool)
    xs, ys = ring[:, 0], ring[:, 1]
    for i in range(len(ring) - 1):
        xi, yi, xj, yj = xs[i], ys[i], xs[i + 1], ys[i + 1]
        if yi == yj:
            continue
        crosses = (yi > py) != (yj > py)
        x_at = (xj - xi) * (py - yi) / (yj - yi) + xi
        inside ^= crosses & (px < x_at)
    return inside


def ground_faces(
    verts: np.ndarray,
    faces: np.ndarray,
    beds,
    pits: np.ndarray | None = None,
    pit_radius_m: float = 1.0,
) -> np.ndarray:
    """Material index per terrain quad: GROUND_BED where the quad's centre
    lies inside a bed (a list of rings in scene metres, outer ring first,
    then holes) or within ``pit_radius_m`` of a pit centre (a tree or shrub
    planted on its own), GROUND_PAVING everywhere else."""
    centres = verts[faces][:, :, :2].mean(axis=1)
    cx, cy = centres[:, 0], centres[:, 1]
    bed = np.zeros(len(faces), dtype=bool)
    for rings in beds:
        rings = [np.asarray(r, dtype=float) for r in rings]
        inside = _in_ring(cx, cy, rings[0])
        for hole in rings[1:]:
            inside &= ~_in_ring(cx, cy, hole)
        bed |= inside
    if pits is not None and len(pits):
        pits = np.asarray(pits, dtype=float)
        d2 = (cx[:, None] - pits[None, :, 0]) ** 2 + (cy[:, None] - pits[None, :, 1]) ** 2
        bed |= (d2 < pit_radius_m**2).any(axis=1)
    return np.where(bed, GROUND_BED, GROUND_PAVING).astype(np.int32)


def sample(band: np.ndarray, grid: Grid, x: float, y: float) -> float:
    """Bilinear value between cell centres at grid point (x, y), clamped to
    the raster's edge cells."""
    fc = (x - grid.x0) / grid.pixel - 0.5
    fr = (grid.y0 - y) / grid.pixel - 0.5
    fc = min(max(fc, 0.0), grid.width - 1.0)
    fr = min(max(fr, 0.0), grid.height - 1.0)
    c0, r0 = min(int(fc), grid.width - 2), min(int(fr), grid.height - 2)
    c0, r0 = max(c0, 0), max(r0, 0)
    tc, tr = fc - c0, fr - r0
    c1, r1 = min(c0 + 1, grid.width - 1), min(r0 + 1, grid.height - 1)
    top = band[r0, c0] * (1 - tc) + band[r0, c1] * tc
    bottom = band[r1, c0] * (1 - tc) + band[r1, c1] * tc
    return float(top * (1 - tr) + bottom * tr)


def _euler_xyz(m: np.ndarray) -> tuple[float, float, float]:
    """XYZ Euler angles (Blender's default order, R = Rz Ry Rx) of a rotation."""
    sy = -m[2, 0]
    y = math.asin(max(-1.0, min(1.0, sy)))
    if abs(sy) < 1 - 1e-12:
        x = math.atan2(m[2, 1], m[2, 2])
        z = math.atan2(m[1, 0], m[0, 0])
    else:  # gimbal lock: fold z into x
        x = math.atan2(-m[1, 2], m[1, 1])
        z = 0.0
    return (x, y, z)


def _frame(forward: np.ndarray) -> np.ndarray:
    """Rotation whose local -Z is ``forward`` and local +X is horizontal."""
    f = forward / np.linalg.norm(forward)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(f, up)
    if np.linalg.norm(right) < 1e-9:  # looking straight up or down
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    true_up = np.cross(right, f)
    return np.column_stack([right, true_up, -f])


def look_at_euler(eye, target) -> tuple[float, float, float]:
    """Camera rotation: looks from ``eye`` at ``target`` with no roll."""
    return _euler_xyz(_frame(np.subtract(target, eye, dtype=float)))


def sun_euler(azimuth_deg: float, elevation_deg: float) -> tuple[float, float, float]:
    """Sun lamp rotation for a sun at ``azimuth_deg`` clockwise from scene
    north (+Y) and ``elevation_deg`` above the horizon. A sun lamp shines
    along its local -Z, i.e. away from the sun."""
    a, e = math.radians(azimuth_deg), math.radians(elevation_deg)
    toward_sun = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
    return _euler_xyz(_frame(-toward_sun))


# --- Hardscape -------------------------------------------------------------

PLANK_THICK_M = 0.05
POST_M, RAIL_M = 0.05, 0.045
HARDSCAPE_OBJECTS = {"path": "Walk", "steps": "Walk", "deck": "Walk", "bench": "Benches", "railing": "Railing",
                     "boulder": "Stones"}
FLAG_M = (0.42, 0.62)  # flagstone size range
FLAG_THICK_M = 0.06
GRAVEL_LIFT_M = 0.012


def _quad_box(corners, z0, z1):
    """A slab over an arbitrary (convex) four-corner outline."""
    verts = [(x, y, z0) for x, y in corners] + [(x, y, z1) for x, y in corners]
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return verts, quads


def _boulder(c, size, z, rng, n=5):
    """A quad-sphere boulder ``size`` across, flattened, sunk a third into the ground."""
    verts, quads, index = [], [], {}
    axes = [(0, 1, 2), (0, 2, 1), (1, 2, 0)]
    for a, b, k in axes:
        for sign in (-1, 1):
            grid = {}
            for i in range(n + 1):
                for j in range(n + 1):
                    p = [0.0, 0.0, 0.0]
                    p[a], p[b], p[k] = -1 + 2 * i / n, -1 + 2 * j / n, sign
                    key = tuple(round(v, 6) for v in p)
                    if key not in index:
                        index[key] = len(verts)
                        verts.append(key)
                    grid[i, j] = index[key]
            for i in range(n):
                for j in range(n):
                    q = (grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1])
                    quads.append(q if sign > 0 else q[::-1])
    v = np.array(verts, dtype=float)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    lumps = rng.normal(size=(4, 3))
    bump = 1 + 0.12 * sum(np.cos(v @ l * 2.5 + rng.uniform(0, 6)) for l in lumps) / 4
    v *= bump[:, None]
    v *= np.array([size / 2, size / 2 * rng.uniform(0.7, 0.95), size / 2 * 0.62])
    ang = rng.uniform(0, 2 * math.pi)
    rot = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1]])
    v = v @ rot.T
    v[:, 2] += z + size * 0.31 * 0.62 - size * 0.62 / 3
    v[:, :2] += c
    return [tuple(p) for p in v], quads
DECK_BOARD_M, DECK_GAP_M = 0.14, 0.012


def _box(c, along, length, width, z0, z1):
    """Eight corners and six outward quads of a box centred on ``c`` (x, y),
    ``length`` along the unit vector ``along``, ``width`` across it."""
    ax, ay = along
    bx, by = -ay, ax
    hl, hw = length / 2, width / 2
    corners = [(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)]
    ring = [(c[0] + u * ax + v * bx, c[1] + u * ay + v * by) for u, v in corners]
    verts = [(x, y, z0) for x, y in ring] + [(x, y, z1) for x, y in ring]
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return verts, quads


def _walk_polyline(pts, step):
    """Points every ``step`` along a polyline with the unit tangent there."""
    pts = np.asarray(pts, dtype=float)
    seg = np.diff(pts, axis=0)
    lens = np.hypot(seg[:, 0], seg[:, 1])
    total = lens.sum()
    out = []
    s = step / 2
    while s < total:
        i = min(int(np.searchsorted(np.cumsum(lens), s, side="right")), len(lens) - 1)
        s0 = lens[:i].sum()
        t = (s - s0) / lens[i]
        p = pts[i] + seg[i] * t
        # The tangent eases between segments so planks fan round a bend.
        d = seg[i] / lens[i]
        if t > 0.7 and i + 1 < len(seg):
            d = d + (seg[i + 1] / lens[i + 1]) * (t - 0.7) / 0.6
        elif t < 0.3 and i > 0:
            d = d + (seg[i - 1] / lens[i - 1]) * (0.3 - t) / 0.6
        out.append((p, d / np.hypot(*d)))
        s += step
    return out


def walk_points(pts, step: float) -> np.ndarray:
    """Points every ``step`` metres along a polyline (scene metres)."""
    return np.array([p for p, _ in _walk_polyline(pts, step)])


def hardscape_meshes(items, ground, to_scene, per_m: float = FT_PER_M):
    """Box meshes for the plan's hardscape, in scene metres: ``{object name:
    (verts (N, 3), quads (M, 4), rand (M,))}``, ``rand`` one value per board
    or block for the material's tone variation. ``ground(x, y)`` is the
    terrain height at a grid point, ``to_scene`` the SceneFrame conversion
    and ``per_m`` the grid units per metre. Railings that stand on a deck
    start at its top."""
    rng = np.random.default_rng(2926)
    out: dict[str, tuple[list, list, list]] = {}
    decks = []
    for h in items:
        if h.element == "deck":
            ring = np.array([to_scene(*p) for p in h.coordinates[0]])
            z = min(ground(*p) for p in h.coordinates[0])
            decks.append((ring, z + h.size["height_m"]))

    def base(x_ft, y_ft):
        z = ground(x_ft, y_ft)
        x, y = to_scene(x_ft, y_ft)
        for ring, top in decks:
            if _in_ring(np.array([x]), np.array([y]), ring)[0]:
                z = max(z, top)
        return z

    def add(name, verts, quads, r):
        v, q, rr = out.setdefault(name, ([], [], []))
        n = len(v)
        v.extend(verts)
        q.extend(tuple(n + i for i in quad) for quad in quads)
        rr.extend([r] * len(quads))

    for h in items:
        name = HARDSCAPE_OBJECTS[h.element]
        if h.element == "path" and h.surface in ("flagstone", "gravel"):
            pts_ft = h.coordinates
            pts = [to_scene(*p) for p in pts_ft]
            w = h.size["width_m"]
            # The gravel bed: a ribbon a little above the ground.
            rib = _walk_polyline(pts, 0.25)
            for p, d in rib:
                gx, gy = _from_scene(p, pts, pts_ft, per_m)
                z = ground(gx, gy)
                add("Gravel", *_box(p, d, 0.26, w + 0.15, z - 0.02, z + GRAVEL_LIFT_M), 0.5)
            if h.surface == "flagstone":
                step = sum(FLAG_M) / 2 + 0.1
                for p, d in _walk_polyline(pts, step):
                    across = 2 if w >= 1.15 else 1
                    for k in range(across):
                        off = (k - (across - 1) / 2) * (w / across) + rng.uniform(-0.05, 0.05)
                        size = rng.uniform(*FLAG_M) * (0.8 if across == 2 else 1.0)
                        c = p + np.array([-d[1], d[0]]) * off + d * rng.uniform(-0.05, 0.05)
                        a = rng.uniform(0, math.pi)
                        corners = []
                        for t in range(4):
                            th = a + t * math.pi / 2 + rng.uniform(-0.3, 0.3)
                            r = size / 2 * rng.uniform(0.75, 1.05) * math.sqrt(2) * 0.75
                            corners.append((c[0] + r * math.cos(th), c[1] + r * math.sin(th)))
                        gx, gy = _from_scene(c, pts, pts_ft, per_m)
                        z = ground(gx, gy) + GRAVEL_LIFT_M
                        add("Stones", *_quad_box(corners, z - FLAG_THICK_M, z + 0.02), float(rng.random()))
        elif h.element == "boulder":
            c = np.array(to_scene(*h.coordinates[0]))
            add("Stones", *_boulder(c, h.size["size_m"], ground(*h.coordinates[0]), rng), float(rng.random()))
        elif h.element == "path":
            pts_ft = h.coordinates
            pts = [to_scene(*p) for p in pts_ft]
            step = h.size["plank_m"] + h.size["gap_m"]
            for p, d in _walk_polyline(pts, step):
                gx, gy = _from_scene(p, pts, pts_ft, per_m)
                z = ground(gx, gy)
                add(name, *_box(p, d, h.size["plank_m"], h.size["width_m"], z - 0.01, z + PLANK_THICK_M - 0.01),
                    float(rng.random()))
        elif h.element == "steps":
            a, b = (np.array(to_scene(*p)) for p in h.coordinates[:2])
            d = (b - a) / np.linalg.norm(b - a)
            n = h.size["count"]
            run = np.linalg.norm(b - a) / n
            z0 = ground(*h.coordinates[0])
            for i in range(n):
                c = a + d * run * (i + 0.5)
                add(name, *_box(c, d, run, h.size["width_m"], z0 - 0.02, z0 + h.size["height_m"] * (i + 1) / n),
                    float(rng.random()))
        elif h.element == "deck":
            ring = [np.array(to_scene(*p)) for p in h.coordinates[0]]
            o, u_end, v_end = ring[0], ring[1], ring[3]
            u, v = u_end - o, v_end - o
            lu, lv = np.linalg.norm(u), np.linalg.norm(v)
            u, v = u / lu, v / lv
            z0 = min(ground(*p) for p in h.coordinates[0])
            top = z0 + h.size["height_m"]
            off = DECK_BOARD_M / 2
            while off < lv:
                w = min(DECK_BOARD_M, lv - off + DECK_BOARD_M / 2)
                c = o + u * lu / 2 + v * off
                add(name, *_box(c, u, lu, w - DECK_GAP_M, z0 - 0.02, top), float(rng.random()))
                off += DECK_BOARD_M
        elif h.element == "bench":
            a, b = (np.array(to_scene(*p)) for p in h.coordinates[:2])
            d = (b - a) / np.linalg.norm(b - a)
            z0 = min(base(*p) for p in h.coordinates[:2])
            obj = "Cedar" if h.surface == "cedar" else name
            add(obj, *_box((a + b) / 2, d, np.linalg.norm(b - a), h.size["width_m"], z0 - 0.02, z0 + h.size["height_m"]),
                float(rng.random()))
        elif h.element == "railing":
            pts_ft = h.coordinates
            top_h = h.size["height_m"]
            for p_ft, q_ft in zip(pts_ft[:-1], pts_ft[1:]):
                a, b = np.array(to_scene(*p_ft)), np.array(to_scene(*q_ft))
                seg = np.linalg.norm(b - a)
                d = (b - a) / seg
                n_posts = max(1, int(math.ceil(seg / h.size["post_spacing_m"])))
                z_a, z_b = base(*p_ft), base(*q_ft)
                for i in range(n_posts + 1):
                    t = i / n_posts
                    c = a + (b - a) * t
                    z = z_a + (z_b - z_a) * t
                    add(name, *_box(c, d, POST_M, POST_M, z, z + top_h), 0.5)
                zr = min(z_a, z_b)
                for frac, size in ((1.0, RAIL_M), (0.5, RAIL_M * 0.5)):
                    zc = zr + top_h * frac
                    add(name, *_box((a + b) / 2, d, seg + POST_M, size, zc - size, zc), 0.5)
    return {k: (np.array(v, dtype=np.float64), np.array(q, dtype=np.int32), np.array(r)) for k, (v, q, r) in out.items()}


def _from_scene(p, pts_scene, pts_ft, per_m=FT_PER_M):
    """Grid coordinates of scene point ``p``, from a pair of matching points
    (the frame is a translation and a scale of ``per_m`` units per metre)."""
    (sx0, sy0), (gx0, gy0) = pts_scene[0], pts_ft[0]
    return gx0 + (p[0] - sx0) * per_m, gy0 + (p[1] - sy0) * per_m
