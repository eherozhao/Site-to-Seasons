"""How open a view is: visible sky and the nearest wall.

The visitor's camera (35 mm lens on a 36 mm sensor, 16:9, 1.6 m above the
ground) should look across the planting toward the most open view, not
into a wall a few metres away. For an eye and a heading this module casts
a fan of rays over the occluder surface (``dsm_occluders.tif``, the same
surface the shade pass uses; nothing here changes it) and reports:

* ``sky``: the share of the frame that sees sky, from each ray's horizon
  angle against the frame's vertical field of view;
* ``wall_m``: how far the middle third of the fan runs at eye height
  before something taller than the eye stands in the way (a wall, a
  trunk, a hedge), at most MAX_RANGE_M.

``score`` combines them with the share of the planting a view sees in
frame: views facing a wall closer than WALL_MIN_M lose to every view that
does not, a view whose level frame (the direction, before the camera pitches down)
has under SKY_MIN sky loses SKY_MIN_PENALTY, then sky
(worth at most SKY_CAP) plus PLANTING_WEIGHT times the planting share wins; a view whose planting fills less than MIN_COVER of
the lower half of the frame (``planting_cover``) loses COVER_PENALTY.
``pitch_for`` tilts the camera down (to at most
MIN_PITCH_DEG) so the planting fills the lower part of the frame, and
``min_visible_m`` is the nearest ground a pitched camera sees.

The camera check adds the **near-wall share**: the share of the frame (a ROWS x FAN
sample of camera rays) that meets, within NEAR_WALL_M, something standing
WALL_HEIGHT_M or more above the visitor's ground. ``score`` takes it: a view
over NEAR_WALL_MAX loses NEAR_WALL_PENALTY. When no eye-level view keeps it
under NEAR_WALL_MAX, ``overhead_view`` puts the camera higher (OVERHEAD_EYES_M)
and steeper (OVERHEAD_PITCH_DEG) over the parcel. ``view_surface`` is the
surface the render draws: the LiDAR occluders raised to each footprint
building's eave, since a footprint wall the LiDAR misses still fills the render.
``assess`` turns a site's geometry into the verdict the address bar shows
before any render (``ok``, ``tight``, ``little_garden``, ``mostly_building``).

numpy and the standard library only (s2s.plangen, scene.py and s2s.serve use it).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from s2s.grid import Grid

EYE_HEIGHT_M = 1.6
LENS_MM, SENSOR_MM, ASPECT = 35.0, 36.0, 16 / 9
HALF_H_DEG = math.degrees(math.atan(SENSOR_MM / 2 / LENS_MM))  # 27.2
HALF_V_DEG = math.degrees(math.atan(SENSOR_MM / ASPECT / 2 / LENS_MM))  # 16.1
FAN = 9  # rays across the frame
MAX_RANGE_M = 300.0  # the occluder extent
WALL_MIN_M = 5.0
PLANTING_WEIGHT = 1.0
SKY_CAP = 0.25  # sky beyond this share of the frame earns nothing more: the planting is the subject
SKY_MIN = 0.10  # a view with less sky than this is boxed in: it loses SKY_MIN_PENALTY
SKY_MIN_PENALTY = 0.5
MIN_PLANTING_SHARE = 0.5  # of the best view's planting
MIN_PITCH_DEG = -10.0  # the most the visitor looks down
MIN_COVER = 0.25  # planting must fill at least this share of the frame's lower half
COVER_PENALTY = 0.5
PLANTING_FRAME = 0.5  # the planting's mean distance sits this far down the lower half of the frame
# The near-wall share and the overhead fallback
NEAR_WALL_M = 8.0  # a wall closer than this (horizontally) counts
WALL_HEIGHT_M = 1.0  # a surface this far above the visitor's ground is a wall (a fence, a house)
NEAR_WALL_MAX = 0.35  # the most of the frame a near wall may fill in a chosen view
NEAR_WALL_PENALTY = 50.0
ROWS, COLS = 9, 16  # camera rays for the near-wall share, at the centres of a 16 x 9 grid over the frame
OVERHEAD_EYES_M = (4.5, 6.5, 9.0, 12.0)  # eye heights tried, lowest first, when no eye-level view works
OVERHEAD_PITCH_DEG = -35.0  # the first pitch tried
OVERHEAD_PITCHES_DEG = (OVERHEAD_PITCH_DEG, -50.0, -65.0)  # steeper for a small, enclosed yard
LITTLE_GARDEN_M2 = 100.0  # plantable ground under this (above the mostly-building rule): a small garden
GARDEN_MIN_M2, GARDEN_MIN_SHARE = 20.0, 0.05  # s2s.batch's mostly-building rule


def distances(pixel_m: float, max_m: float = MAX_RANGE_M) -> np.ndarray:
    """Sample distances along a ray: every pixel for the first 20 m, then
    growing by 4% a step out to ``max_m``."""
    near = np.arange(pixel_m, 20.0, pixel_m)
    far = [20.0]
    while far[-1] < max_m:
        far.append(far[-1] * 1.04)
    return np.concatenate([near, np.minimum(far, max_m)])


def view_openness(
    surface: np.ndarray,
    grid: Grid,
    eyes_xy: np.ndarray,
    eyes_z: np.ndarray,
    headings_deg: np.ndarray,
    pitch_deg=0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """(sky, wall_m), each (eyes, headings), for eyes (E, 2) in CRS units at
    absolute heights eyes_z (E,) metres, headings clockwise from grid north,
    the camera pitched ``pitch_deg`` (a number or an (E, H) array)."""
    eyes_xy = np.asarray(eyes_xy, float).reshape(-1, 2)
    eyes_z = np.asarray(eyes_z, float).reshape(-1)
    heads = np.radians(np.asarray(headings_deg, float))
    fan = np.radians(np.linspace(-HALF_H_DEG, HALF_H_DEG, FAN))
    ang = heads[:, None] + fan[None, :]  # (H, F)
    d = distances(grid.pixel_m)  # (S,) metres
    per = 1.0 / grid.unit_m
    dx = np.sin(ang)[None, :, :, None] * d * per  # (1, H, F, S)
    dy = np.cos(ang)[None, :, :, None] * d * per
    x = eyes_xy[:, 0, None, None, None] + dx
    y = eyes_xy[:, 1, None, None, None] + dy
    c = np.floor((x - grid.x0) / grid.pixel).astype(np.int64)
    r = np.floor((grid.y0 - y) / grid.pixel).astype(np.int64)
    inside = (c >= 0) & (c < grid.width) & (r >= 0) & (r < grid.height)
    z = surface[np.clip(r, 0, grid.height - 1), np.clip(c, 0, grid.width - 1)]
    z = np.where(inside & np.isfinite(z), z, -np.inf)
    rise = z - eyes_z[:, None, None, None]  # (E, H, F, S)
    horizon = np.degrees(np.arctan2(rise, d).max(axis=-1))  # (E, H, F)
    pitch = np.broadcast_to(np.asarray(pitch_deg, float), horizon.shape[:2])[..., None]
    lo, hi = pitch - HALF_V_DEG, pitch + HALF_V_DEG
    sky = np.clip((hi - horizon) / (hi - lo), 0.0, 1.0).mean(axis=-1)
    third = slice(FAN // 3, FAN - FAN // 3)
    blocked = rise[:, :, third, :] > 0
    first = np.where(blocked.any(-1), d[np.argmax(blocked, axis=-1)], MAX_RANGE_M)
    return sky, first.min(axis=-1)


def near_wall_share(surface: np.ndarray, grid: Grid, eyes_xy, eyes_z, ground_z, headings_deg, pitch_deg=0.0,
                    rows: int = ROWS, near_m: float = NEAR_WALL_M, cols: int = COLS) -> np.ndarray:
    """(eyes, headings): the share of a ``cols`` x ``rows`` sample of the frame
    whose camera ray, before it has run ``near_m`` horizontally, meets the
    surface where it stands WALL_HEIGHT_M or more above ``ground_z`` (the
    visitor's ground, (E,) metres). Rays that meet low ground first, or
    nothing, are not wall. ``pitch_deg``: a number or (E, H)."""
    eyes_xy = np.asarray(eyes_xy, float).reshape(-1, 2)
    eyes_z = np.asarray(eyes_z, float).reshape(-1)
    ground_z = np.broadcast_to(np.asarray(ground_z, float), eyes_z.shape)
    heads = np.radians(np.asarray(headings_deg, float))
    # pixel-centre rays of a pinhole camera: screen offsets u (across) and w (up), on the image plane at 1
    u = ((np.arange(cols) + 0.5) / cols * 2 - 1) * math.tan(math.radians(HALF_H_DEG))
    w = ((np.arange(rows) + 0.5) / rows * 2 - 1) * math.tan(math.radians(HALF_V_DEG))
    pitch = np.radians(np.broadcast_to(np.asarray(pitch_deg, float), (len(eyes_xy), len(heads))))
    cp, sp = np.cos(pitch)[..., None, None], np.sin(pitch)[..., None, None]
    fwd = cp - w[None, None, None, :] * sp  # horizontal component along the heading: (E, H, 1, R)
    up = sp + w[None, None, None, :] * cp
    fan = np.arctan2(u[None, None, :, None], fwd)  # (E, H, C, R) horizontal angle off the heading
    elev = np.arctan2(up, np.hypot(fwd, u[None, None, :, None]))
    fan = fan.mean(axis=(0, 1, 3))  # the horizontal angle barely depends on the row: one per column
    d = np.arange(0.5 * grid.pixel_m, near_m + 1e-9, grid.pixel_m)  # (S,) horizontal metres, a sample a cell
    ang = heads[:, None] + fan[None, :]  # (H, F)
    per = 1.0 / grid.unit_m
    x = eyes_xy[:, 0, None, None, None] + (np.sin(ang)[None, :, :, None] * d) * per  # (E, H, F, S)
    y = eyes_xy[:, 1, None, None, None] + (np.cos(ang)[None, :, :, None] * d) * per
    c = np.floor((x - grid.x0) / grid.pixel).astype(np.int64)
    r = np.floor((grid.y0 - y) / grid.pixel).astype(np.int64)
    inside = (c >= 0) & (c < grid.width) & (r >= 0) & (r < grid.height)
    z = surface[np.clip(r, 0, grid.height - 1), np.clip(c, 0, grid.width - 1)]
    z = np.where(inside & np.isfinite(z), z, -np.inf)  # (E, H, F, S)
    ray = eyes_z[:, None, None, None, None] + np.tan(elev)[..., None] * d  # (E, H, F, R, S)
    hit = z[:, :, :, None, :] >= ray
    first = np.argmax(hit, axis=-1)  # (E, H, F, R)
    any_hit = hit.any(axis=-1)
    zf = np.take_along_axis(np.broadcast_to(z[:, :, :, None, :], hit.shape), first[..., None], axis=-1)[..., 0]
    wall = any_hit & (zf - ground_z[:, None, None, None] >= WALL_HEIGHT_M)
    return wall.mean(axis=(-1, -2))


def view_surface(surface: np.ndarray, grid: Grid, dem: np.ndarray, rings) -> np.ndarray:
    """The walls the render draws, as a surface: the ground (``dem``,
    dem_occluders.tif), each footprint building of ``rings`` (CRS rings, as
    s2s.neighbourhood reads them) raised to its eave, and the LiDAR
    ``surface`` only where scene.py keeps it (tall blobs no footprint or tree
    crown explains, s2s.neighbourhood.residual). Trees are left out: the
    render draws them as trees, which a camera may look through or past."""
    from s2s import neighbourhood as nb

    rings = list(rings)
    out = np.array(dem, np.float64, copy=True)
    footprints = nb.label_footprints(rings, grid) > 0
    with np.errstate(invalid="ignore"):
        veg = nb.vegetation(surface - dem, footprints, grid)
    left = nb.residual(dem, surface, footprints, veg, [], grid)
    out[left] = surface[left]
    for b in nb.building_heights(rings, dem, surface, grid):
        hit = nb.ring_mask(b.ring, grid)
        if hit is None:
            continue
        win, ins = hit
        sub_ = out[win]
        sub_[ins] = np.fmax(sub_[ins], b.eave_m)
        out[win] = sub_
    return out


def overhead_view(surface: np.ndarray, sgrid: Grid, ground: np.ndarray, grid: Grid, cells, planting: np.ndarray,
                  headings: int = 24) -> dict:
    """The fallback camera over the parcel: for each eye height of
    OVERHEAD_EYES_M (lowest first) and pitch of OVERHEAD_PITCHES_DEG, every
    eye cell of ``cells`` ((N, 2) rows and columns on ``grid``) and heading;
    the view seeing the most ``planting`` with the near wall under
    NEAR_WALL_MAX at the lowest height that has one with planting in frame
    (at least MIN_COVER), else the best seen."""
    cells = np.asarray(cells, np.int64).reshape(-1, 2)
    exy = np.array([grid.center(int(c), int(r)) for r, c in cells])
    gz = ground[cells[:, 0], cells[:, 1]].astype(float)
    az = np.arange(headings) * 360.0 / headings
    best, best_rank = None, -np.inf
    for h in OVERHEAD_EYES_M:
        for p in OVERHEAD_PITCHES_DEG:
            nws = near_wall_share(surface, sgrid, exy, gz + h, gz, az, p)
            cover = planting_cover(planting, grid, exy, az, p, eye_h=h)
            rank = np.where(nws <= NEAR_WALL_MAX, cover, cover - 10.0 - nws)
            i, k = np.unravel_index(int(np.argmax(rank)), rank.shape)
            if rank[i, k] > best_rank:
                best_rank = float(rank[i, k])
                best = {"eye": tuple(map(float, exy[i])), "heading_deg": float(az[k]), "eye_height_m": float(h),
                        "pitch_deg": float(p), "near_wall_share": float(nws[i, k]), "cover": float(cover[i, k])}
        if best_rank >= MIN_COVER:  # clear of walls with planting in frame: no need to go higher
            break
    return best


def pitch_for(planting_m) -> np.ndarray:
    """Camera pitch (degrees, down is negative) that puts ground at the
    planting's mean distance ``planting_m`` PLANTING_FRAME down the lower
    half of the frame, between MIN_PITCH_DEG and level."""
    d = np.maximum(np.asarray(planting_m, float), 0.5)
    below = np.degrees(np.arctan(EYE_HEIGHT_M / d))
    return np.clip(PLANTING_FRAME * HALF_V_DEG - below, MIN_PITCH_DEG, 0.0)


def planting_cover(planting: np.ndarray, grid: Grid, eyes_xy, headings_deg, pitch_deg=0.0,
                   rows: int = 6, eye_h: float = EYE_HEIGHT_M) -> np.ndarray:
    """(eyes, headings): the share of the lower half of the frame whose
    pixels, cast onto level ground ``eye_h`` below the eye, land on
    ``planting`` (a boolean mask on ``grid``). A sample of ``rows`` x FAN
    rays; rays at or above the horizon count as not planting."""
    eyes_xy = np.asarray(eyes_xy, float).reshape(-1, 2)
    heads = np.radians(np.asarray(headings_deg, float))
    fan = np.radians(np.linspace(-HALF_H_DEG, HALF_H_DEG, FAN))
    pitch = np.broadcast_to(np.asarray(pitch_deg, float), (len(eyes_xy), len(heads)))
    v = (np.arange(rows) + 0.5) / rows * HALF_V_DEG  # degrees below the frame centre
    below = v[None, None, :] - pitch[..., None]  # below the horizon: (E, H, R)
    d = np.where(below > 0.1, eye_h / np.tan(np.radians(np.maximum(below, 0.1))), np.inf)
    d = d[..., None] / np.cos(fan)  # along each fan ray: (E, H, R, F)
    ang = heads[None, :, None, None] + fan
    per = 1.0 / grid.unit_m
    x = eyes_xy[:, 0, None, None, None] + np.sin(ang) * np.where(np.isfinite(d), d, 0) * per
    y = eyes_xy[:, 1, None, None, None] + np.cos(ang) * np.where(np.isfinite(d), d, 0) * per
    c = np.floor((x - grid.x0) / grid.pixel).astype(np.int64)
    r = np.floor((grid.y0 - y) / grid.pixel).astype(np.int64)
    ok = np.isfinite(d) & (c >= 0) & (c < grid.width) & (r >= 0) & (r < grid.height)
    hit = ok & planting[np.clip(r, 0, grid.height - 1), np.clip(c, 0, grid.width - 1)]
    return hit.mean(axis=(-1, -2))


def min_visible_m(pitch_deg) -> np.ndarray:
    """The nearest flat ground a camera pitched ``pitch_deg`` sees."""
    return EYE_HEIGHT_M / np.tan(np.radians(HALF_V_DEG - np.asarray(pitch_deg, float)))


def score(sky: np.ndarray, wall_m: np.ndarray, planting: np.ndarray | None = None,
          cover: np.ndarray | None = None, level_sky: np.ndarray | None = None,
          near_wall: np.ndarray | None = None) -> np.ndarray:
    """One number per view, higher is better; ``planting`` is the count of
    planting cells each view sees in frame (None: sky and walls only);
    ``level_sky``, when given, is the sky of the level frame in each
    direction, which the sky terms use instead of the pitched frame's."""
    open_ = np.asarray(sky if level_sky is None else level_sky, float)  # how open the direction is
    s = np.minimum(open_, SKY_CAP if planting is not None else 1.0)
    if planting is not None:
        p = np.asarray(planting, float)
        share = p / p.max() if p.max() > 0 else np.zeros_like(p)
        s = s + PLANTING_WEIGHT * share
        s = np.where(share >= MIN_PLANTING_SHARE, s, s - 10.0)  # must look across the planting
        s = np.where(open_ >= SKY_MIN, s, s - SKY_MIN_PENALTY)
    if cover is not None:  # the planting must fill the lower part of the frame
        s = np.where(np.asarray(cover, float) >= MIN_COVER, s, s - COVER_PENALTY)
    if near_wall is not None:  # A near wall must not fill the frame
        s = np.where(np.asarray(near_wall, float) <= NEAR_WALL_MAX, s, s - NEAR_WALL_PENALTY)
    return np.where(np.asarray(wall_m) >= WALL_MIN_M, s, s - 100.0)


def rate(terrain_dir, eye_xy, target_xy, headings: int = 24, target_height_m: float | None = None,
         planting: np.ndarray | None = None) -> dict:
    """The sky and wall test of one camera (eye -> target, CRS units) over a
    site's terrain (dem.tif, dsm_occluders.tif), and of every heading from
    the same eye, for a report. Needs rasterio (not for Blender)."""
    from pathlib import Path

    from s2s import geotiff

    t = Path(terrain_dir)
    occ, dem = geotiff.read(t / "dsm_occluders.tif"), geotiff.read(t / "dem.tif")
    from s2s import scene_math as sm

    z = sm.sample(dem.masked(), dem.grid, *eye_xy) + EYE_HEIGHT_M
    heading = math.degrees(math.atan2(target_xy[0] - eye_xy[0], target_xy[1] - eye_xy[1])) % 360
    heads = np.concatenate([[heading], np.arange(headings) * 360.0 / headings])
    pitch = 0.0
    if target_height_m is not None:  # over level ground
        d = math.dist(eye_xy, target_xy) * dem.grid.unit_m
        pitch = math.degrees(math.atan2(target_height_m - EYE_HEIGHT_M, d))
    sky, wall = view_openness(occ.masked(), occ.grid, np.array([eye_xy]), np.array([z]), heads, pitch)
    s = score(sky[0], wall[0])
    best = 1 + int(np.argmax(s[1:]))
    return {
        "heading_deg": round(heading, 1),
        "pitch_deg": round(pitch, 1),
        "cover": None if planting is None else round(float(
            planting_cover(planting, dem.grid, [eye_xy], [heading], pitch)[0, 0]), 3),
        "sky": round(float(sky[0, 0]), 3),
        "wall_m": round(float(wall[0, 0]), 1),
        "best_heading_deg": round(float(heads[best]), 1),
        "best_sky": round(float(sky[0, best]), 3),
        "best_wall_m": round(float(wall[0, best]), 1),
    }


def plan_mask(doc: dict, terrain_dir) -> np.ndarray:
    """The plan's planting on the DEM grid: beds, and a 0.6 m disc round
    each single plant."""
    from pathlib import Path

    from s2s import geotiff

    grid = geotiff.read(Path(terrain_dir) / "dem.tif").grid
    return plan_mask_arrays(doc, grid)


# --- The lot verdict, before any render -------------------------------------

VERDICTS = ("ok", "tight", "little_garden", "mostly_building")
BADGES = {"ok": None, "tight": "Tight lot", "little_garden": "Small garden", "mostly_building": "Mostly building"}
ASSESS_PITCH_DEG = -7.0  # the eye-level search's pitch when there is no plan camera (pitch_for of 6 m)


@dataclass
class SiteGeometry:
    """What the fast phase has built for a site, on numpy arrays."""

    surface: np.ndarray  # the render's walls (view_surface) over the occluder grid
    surface_grid: Grid
    ground: np.ndarray  # DEM, metres, on ``grid``
    grid: Grid
    open: np.ndarray  # DSM - DEM under 0.5 m, on ``grid``
    parcel: np.ndarray  # cells of ``grid`` inside the parcel
    area_m2: float
    plantable_m2: float | None = None  # plangen.plantable_m2 when known; else the open parcel cells
    plan: dict | None = None  # the plan GeoJSON, when drawn
    occluders: np.ndarray | None = None  # dsm_occluders.tif, for the sky and wall test (view_openness)


def load_site(terrain_dir, parcel_path, plan_path=None, plantable_m2: float | None = None,
              buildings_path=None) -> SiteGeometry:
    """SiteGeometry from a site's files: terrain (dem.tif, dsm.tif,
    dsm_occluders.tif, dem_occluders.tif), parcel.geojson, its
    buildings.geojson (default: beside the parcel) and the plan."""
    import json
    from pathlib import Path

    from s2s import geotiff
    from s2s import neighbourhood as nb
    from s2s import plan as plan_mod

    t = Path(terrain_dir)
    dem, dsm, occ = geotiff.read(t / "dem.tif"), geotiff.read(t / "dsm.tif"), geotiff.read(t / "dsm_occluders.tif")
    surface = occ.masked()
    occluders = surface
    b = Path(buildings_path) if buildings_path else Path(parcel_path).parent / "buildings.geojson"
    if b.is_file() and (t / "dem_occluders.tif").is_file():
        surface = view_surface(surface, occ.grid, geotiff.read(t / "dem_occluders.tif").masked(),
                               nb.footprint_rings(nb.load_features(b)))
    g = dem.grid
    with np.errstate(invalid="ignore"):
        is_open = (dsm.masked() - dem.masked()) < 0.5
    outline = plan_mod.load_parcel_outline(parcel_path)
    parcel = np.zeros(g.shape, bool)
    area = 0.0
    for rings in outline.polygons:
        ring = np.asarray(rings[0], float)
        hit = nb.ring_mask(ring, g)
        if hit is not None:
            parcel[hit[0]] |= hit[1]
        area += abs(nb.signed_area(ring)) * g.unit_m ** 2
    plan = json.loads(Path(plan_path).read_text()) if plan_path and Path(plan_path).is_file() else None
    return SiteGeometry(surface, occ.grid, dem.masked(), g, is_open & np.isfinite(dem.masked()), parcel, area,
                        plantable_m2, plan, occluders)


def _plan_camera(doc: dict):
    for f in (doc or {}).get("features", []):
        p = f.get("properties") or {}
        if p.get("kind") == "viewpoint":
            (ex, ey), (tx, ty) = f["geometry"]["coordinates"][:2]
            return (ex, ey), (tx, ty), p
    return None


def _sample(a: np.ndarray, grid: Grid, x: float, y: float) -> float:
    c = min(max(int((x - grid.x0) // grid.pixel), 0), grid.width - 1)
    r = min(max(int((grid.y0 - y) // grid.pixel), 0), grid.height - 1)
    return float(a[r, c])


def camera_near_wall(site: SiteGeometry, eye, target, eye_h: float, target_h: float,
                     near_m: float = NEAR_WALL_M) -> float:
    """The near-wall share of one camera (the plan's ``persp``)."""
    gz = _sample(site.ground, site.grid, *eye)
    tz = _sample(site.ground, site.grid, *target)
    heading = math.degrees(math.atan2(target[0] - eye[0], target[1] - eye[1])) % 360
    d = math.dist(eye, target) * site.grid.unit_m
    pitch = math.degrees(math.atan2(tz + target_h - gz - eye_h, max(d, 1e-6)))
    return float(near_wall_share(site.surface, site.surface_grid, [eye], [gz + eye_h], [gz], [heading], pitch,
                                 near_m=near_m)[0, 0])


def best_level_view(site: SiteGeometry, planting: np.ndarray, headings: int = 24, max_eyes: int = 150) -> dict:
    """The eye-level view (EYE_HEIGHT_M, ASSESS_PITCH_DEG) from the open
    parcel ground that plangen would accept: no wall within WALL_MIN_M ahead
    (view_openness), near walls under NEAR_WALL_MAX, then the most planting
    (at least MIN_COVER preferred). Else the least near wall."""
    cells = np.argwhere(site.open & site.parcel)
    if not len(cells):
        return {"near_wall_share": None, "cover": None}
    cells = cells[:: max(1, len(cells) // max_eyes)]
    exy = np.array([site.grid.center(int(c), int(r)) for r, c in cells])
    gz = site.ground[cells[:, 0], cells[:, 1]].astype(float)
    az = np.arange(headings) * 360.0 / headings
    nws = near_wall_share(site.surface, site.surface_grid, exy, gz + EYE_HEIGHT_M, gz, az, ASSESS_PITCH_DEG)
    occ = site.surface if site.occluders is None else site.occluders
    _, wall = view_openness(occ, site.surface_grid, exy, gz + EYE_HEIGHT_M, az)
    cover = planting_cover(planting, site.grid, exy, az, ASSESS_PITCH_DEG)
    clear = (nws <= NEAR_WALL_MAX) & (wall >= WALL_MIN_M)
    rank = np.where(clear, np.where(cover >= MIN_COVER, 10 + cover, 5 + cover), -nws - (wall < WALL_MIN_M))
    i, k = np.unravel_index(int(np.argmax(rank)), rank.shape)
    nw = float(nws[i, k]) if clear[i, k] else max(float(nws[i, k]), NEAR_WALL_MAX + 1e-3)  # boxed in either way
    return {"near_wall_share": nw, "cover": float(cover[i, k])}


def assess(site: SiteGeometry, garden_min_m2: float = GARDEN_MIN_M2, garden_min_share: float = GARDEN_MIN_SHARE,
           little_m2: float = LITTLE_GARDEN_M2, mostly_building_note: str = "Mostly building — no garden to design"
           ) -> dict:
    """The lot's verdict from its geometry, before any render: ``mostly_building``
    (s2s.batch's rule: under ``garden_min_m2`` or ``garden_min_share`` of the
    parcel), ``tight`` (no eye-level view keeps near walls under
    NEAR_WALL_MAX, so the camera goes overhead), ``little_garden`` (under
    ``little_m2`` plantable) or ``ok``, with the numbers behind it and a
    plain-English ``reason``. A plan drawn by the camera check's plangen records its
    camera's mode and shares, which win; else the eye-level views are
    searched here. ``viewClear`` is False when even the overhead camera
    has near walls over NEAR_WALL_MAX; the reason then says so. Holds no IDs, paths or credentials."""
    cell_m2 = site.grid.pixel_m ** 2
    plantable = site.plantable_m2
    if plantable is None:
        plantable = float((site.open & site.parcel).sum()) * cell_m2
    share = plantable / site.area_m2 if site.area_m2 else 0.0
    out = {"verdict": None, "badge": None, "reason": "", "viewClear": None, "plantableM2": round(plantable, 1),
           "plantableShare": round(share, 3), "areaM2": round(site.area_m2, 1), "cameraMode": None,
           "levelNearWallShare": None, "levelPlantingShare": None, "planCameraNearWallShare": None,
           "source": None,
           "thresholds": {"nearWallMax": NEAR_WALL_MAX, "nearWallM": NEAR_WALL_M, "littleGardenM2": little_m2,
                          "gardenMinM2": garden_min_m2, "gardenMinShare": garden_min_share}}
    if plantable < garden_min_m2 or (site.area_m2 and plantable < garden_min_share * site.area_m2):
        out.update(verdict="mostly_building", reason=f"{mostly_building_note}: only {plantable:.0f} m² of open "
                   f"ground on a {site.area_m2:,.0f} m² lot, so there is nothing to plant or render.")
        out["badge"] = BADGES["mostly_building"]
        return out
    cam = _plan_camera(site.plan)
    rec = cam[2] if cam else {}
    if cam:
        out["planCameraNearWallShare"] = round(camera_near_wall(
            site, cam[0], cam[1], float(rec.get("eye_height_m", EYE_HEIGHT_M)),
            float(rec.get("target_height_m", EYE_HEIGHT_M))), 3)
    planting = None
    if rec.get("mode") in ("eye_level", "overhead") and rec.get("level_near_wall_share") is not None:
        mode, lvl, cov, src = rec["mode"], rec["level_near_wall_share"], rec.get("level_planting_share"), "plan"
        view_nw = rec.get("near_wall_share")
    else:
        planting = plan_mask_arrays(site.plan, site.grid) if site.plan else site.open & site.parcel
        best = best_level_view(site, planting)
        lvl, cov, src = best["near_wall_share"], best["cover"], "search"
        mode = "overhead" if lvl is None or lvl > NEAR_WALL_MAX else "eye_level"
        view_nw = lvl
        if mode == "overhead":  # would the fallback clear the walls?
            cells = np.argwhere(site.open & site.parcel)
            if len(cells):
                o = overhead_view(site.surface, site.surface_grid, site.ground, site.grid,
                                  cells[:: max(1, len(cells) // 60)], planting)
                view_nw = o["near_wall_share"]
    clear = view_nw is None or float(view_nw) <= NEAR_WALL_MAX
    out["viewClear"] = bool(clear)
    out.update(cameraMode=mode, levelNearWallShare=None if lvl is None else round(float(lvl), 3),
               levelPlantingShare=None if cov is None else round(float(cov), 3), source=src)
    if mode == "overhead" and clear:
        out.update(verdict="tight", reason="This lot is tightly enclosed by buildings, so we'll show your garden "
                   "from above instead of at eye level.")
    elif mode == "overhead":  # honest: no camera found clears the walls
        out.update(verdict="tight", reason="This lot is tightly enclosed by buildings. We'll show your garden from "
                   "above, but nearby walls will still fill much of the picture.")
    elif plantable < little_m2:
        out.update(verdict="little_garden", reason=f"Only {plantable:.0f} m² is open ground: expect a small "
                   "courtyard planting.")
    else:
        out.update(verdict="ok", reason="There is room for an eye-level view across the planting.")
    out["badge"] = BADGES[out["verdict"]]
    return out


def plan_mask_arrays(doc: dict, grid: Grid) -> np.ndarray:
    """plan_mask on a known grid (no file read): each bed is tested only on
    its bounding box."""
    from s2s import neighbourhood as nb

    out = np.zeros(grid.shape, bool)
    r = 0.6 / grid.unit_m
    for f in doc.get("features", []):
        if (f.get("properties") or {}).get("kind") != "planting":
            continue
        g = f["geometry"]
        if g["type"] == "Point":
            x, y = g["coordinates"][:2]
            pts = np.array([[x - r, y - r], [x + r, y + r]])
        elif g["type"] == "Polygon":
            rings = [np.asarray(ring, float)[:, :2] for ring in g["coordinates"]]
            pts = rings[0]
        else:
            continue
        c0 = max(int((pts[:, 0].min() - grid.x0) // grid.pixel), 0)
        c1 = min(int((pts[:, 0].max() - grid.x0) // grid.pixel) + 1, grid.width)
        r0 = max(int((grid.y0 - pts[:, 1].max()) // grid.pixel), 0)
        r1 = min(int((grid.y0 - pts[:, 1].min()) // grid.pixel) + 1, grid.height)
        if c0 >= c1 or r0 >= r1:
            continue
        px, py = np.meshgrid(grid.x0 + (np.arange(c0, c1) + 0.5) * grid.pixel,
                             grid.y0 - (np.arange(r0, r1) + 0.5) * grid.pixel)
        if g["type"] == "Point":
            inside = (px - x) ** 2 + (py - y) ** 2 <= r * r
        else:
            inside = nb.points_in_ring(px, py, rings[0])
            for hole in rings[1:]:
                inside &= ~nb.points_in_ring(px, py, hole)
        out[r0:r1, c0:c1] |= inside
    return out


def main(argv=None) -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Rate a plan's persp camera: visible sky and the nearest wall.")
    ap.add_argument(
        "--terrain", required=True, help="the site's terrain directory (dem.tif, dsm_occluders.tif)"
    )
    ap.add_argument("--plan", required=True)
    a = ap.parse_args(argv)
    doc = json.loads(open(a.plan).read())
    vp = next(f for f in doc["features"] if (f.get("properties") or {}).get("kind") == "viewpoint")
    eye, target = vp["geometry"]["coordinates"][:2]
    th = vp["properties"].get("target_height_m")
    print(json.dumps(rate(a.terrain, tuple(eye), tuple(target), target_height_m=th,
                          planting=plan_mask(doc, a.terrain))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
