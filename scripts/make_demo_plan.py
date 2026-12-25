"""Lay out plans/demo.geojson from the parcel's sun, in a planting style.

    python scripts/make_demo_plan.py [--style pnw_woodland|meadow]

The planting plan's sun-led planting for the Spheres block (parcel 0660000220). The
style (STYLES; default ``pnw_woodland``, the Seattle garden) picks the
palette, the hardscape and, through the plan's top-level ``style``, the
render look. Inputs are the test fixtures, so the plan can be rebuilt
without data/raw or output/:

* tests/fixtures/parcel_spheres.geojson: the parcel;
* tests/fixtures/spheres_open.tif: open ground (DSM - DEM < 0.5 m);
* tests/fixtures/spheres_sun_growing.tif: April-September mean sun hours
  (scripts/make_sun_fixture.py, from the shade step's rasters).

The open ground is split into shade, part sun and the brighter part sun
(s2s.zones), a path winds from the visitor's feet along the plaza, and the
ground either side is cut into long drifts (a Voronoi diagram stretched
along the walk). Each drift is planted from its own measured sun with a
choice from the style's palette that fits its zone rule; canopy trees go
where their summer shadows miss the sunniest of the beds that need sun.
Writes plans/demo.geojson, plans/demo_design.md and plans/demo_zones.png.
Deterministic: same inputs and style, same files.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
from rasterio.features import shapes
from rasterio.transform import from_origin
from shapely import voronoi_polygons
from shapely.affinity import affine_transform
from shapely.geometry import LineString, MultiPoint, Point, Polygon, shape
from shapely.ops import unary_union

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from s2s import geotiff, plants, zones  # noqa: E402
from s2s.grid import FT_PER_M  # noqa: E402
from s2s.parcel import load_parcel  # noqa: E402
from s2s.plan import DEFAULT_STYLE, STYLES  # noqa: E402
from s2s.styles import load_style  # noqa: E402

FIX = REPO / "tests" / "fixtures"
OUT_PLAN = REPO / "plans" / "demo.geojson"
OUT_NOTE = REPO / "plans" / "demo_design.md"
OUT_MAP = REPO / "plans" / "demo_zones.png"
SEED = 2026
YEAR = 2026  # the year of the sun data and of the shadow check

# The visitor (The first scene's camera): the west corner of the plaza, looking
# north-east along it.
EYE = (1268895.84, 228294.43)
TARGET = (1268982.74, 228340.64)
TARGET_HEIGHT_M = 3.7

M = FT_PER_M
BRIGHT_H = 4.5  # part sun above this is the brighter part sun ("sun" tier)
CLEAR_OF_EYE_M = 4.0  # no large shrub this close to the visitor: it would fill the frame
PATH_EDGE_M = 1.2  # beds closer than this to the path take the low edging plants
BENCH_LEN_M, BENCH_W_M, BENCH_H_M = 1.8, 0.5, 0.45

# The path's centre line in the view frame: (metres along the view axis,
# metres to the left of it). It starts at the visitor's feet and swings
# left and right along the plaza.
PATH_SL = [(0.6, 0.0), (3.5, 0.4), (7.0, 0.4), (9.5, -0.4), (12.0, -1.1), (15.0, -1.8),
           (18.5, 0.4), (21.5, 1.8), (24.0, 0.9), (25.6, 0.0)]
CANOPY = [(5.0, 6.5), (15.0, 8.5), (9.0, -5.2), (26.0, -10.0), (31.0, 6.0)]
UNDERSTORY = [(2.5, -4.0), (15.0, -5.0), (21.0, -8.0), (27.5, 5.0), (22.0, 5.5), (33.0, -4.0)]


# --- styles --------------------------------------------------------------------
#
# A palette entry: key -> (category, habit, spacing_m, {tier: species}, role).
# Tiers are "shade" (under 3 h), "part" (3-4.5 h) and "sun" (4.5 h and more);
# an entry without a species for a tier uses its first one. ``pick`` lists
# candidates per (tier, near the path or not); s2s.zones has the last word,
# so a candidate whose rule does not fit the bed's measured sun is skipped.

def _p(cat, habit, spacing, species, role):
    return (cat, habit, spacing, species, role)


# The Spheres layout per style: where the benches and boulders go, how far
# the path runs and any extra trees. Everything else about a style (palette,
# sun picks, trees, path surface, bench material, look) is in
# plants/styles/<style>.yaml (s2s.styles).
SPHERES_LAYOUT = {
    "pnw_woodland": {
        # Two more conifers at the far end, to screen the towers there.
        "canopy_extra": [(33.0, -11.0), (30.5, -2.5)],
        "path": {"end_s": 27.6},
        "benches": [((8.0, 0.0), 1.5, "Cedar bench beside the path, under the canopy"),
                    ((28.6, 0.0), 0.0, "Cedar bench at the end of the path, facing back down it")],
        "boulders": [((11.5, 1.6), 0.9), ((26.4, -1.9), 1.1), ((27.0, 2.1), 0.7)],
        "extras": False,
        "canopy_role": "a dark evergreen backdrop that also screens the towers",
    },
    "meadow": {
        "path": {"end_s": 25.6},
        "benches": [((8.0, 0.0), 1.6, "A low bench block beside the walk, in the meadow"),
                    ((18.5, 0.4), -1.6, "A low bench block beside the walk, in the meadow")],
        "boulders": [],
        "extras": True,  # steps, deck and railing at the end of the walk
        "canopy_role": "frames the view",
    },
}


def _style_def(name: str) -> dict:
    """The style file's palette and picks with the Spheres layout, in the
    shape make() reads."""
    st = load_style(name)
    lay = SPHERES_LAYOUT[name]
    tiers = ("shade", "part", "sun")
    return {
        "title": st.title,
        "palette": {k: _p(p.category, p.habit, p.spacing_m, p.species, p.role) for k, p in st.palette.items()},
        "pick": {(t, edge): list(st.pick[t + ("_edge" if edge else "")]) for t in tiers for edge in (True, False)},
        "fallback": list(st.fallback),
        "canopy_extra": lay.get("canopy_extra", []),
        "canopy": {"habit": st.canopy.trees[0][0], "species": [s for _, s in st.canopy.trees],
                   "role": lay["canopy_role"]},
        "understory": {"species": [s for _, s in st.understory.trees], "role": st.understory.role},
        "path": {**{k: st.hardscape["path"][k] for k in ("surface", "width_m", "name", "reason")}, **lay["path"]},
        "benches": lay["benches"],
        "bench_material": st.hardscape["bench"]["material"],
        "boulders": lay["boulders"],
        "extras": lay["extras"],
    }


STYLES_DEF = {name: _style_def(name) for name in SPHERES_LAYOUT}
assert set(STYLES_DEF) <= set(STYLES)


# --- frame -------------------------------------------------------------------

_E = np.array(EYE)
_U = (np.array(TARGET) - _E) / np.linalg.norm(np.array(TARGET) - _E)
_N = np.array([-_U[1], _U[0]])  # to the left of the view


def xy(s_m: float, lat_m: float) -> tuple[float, float]:
    p = _E + _U * s_m * M + _N * lat_m * M
    return (round(float(p[0]), 2), round(float(p[1]), 2))


def sl(x: float, y: float) -> tuple[float, float]:
    d = np.array([x, y]) - _E
    return float(d @ _U) / M, float(d @ _N) / M


# --- inputs --------------------------------------------------------------------

def _raster_polygons(mask: np.ndarray, grid) -> Polygon:
    t = from_origin(grid.x0, grid.y0, grid.pixel, grid.pixel)
    polys = [shape(g) for g, v in shapes(mask.astype(np.uint8), mask=mask, transform=t) if v == 1]
    return unary_union(polys)


def load_site():
    parcel = load_parcel(FIX / "parcel_spheres.geojson").geometry
    open_r = geotiff.read(FIX / "spheres_open.tif")
    sun_r = geotiff.read(FIX / "spheres_sun_growing.tif")
    if open_r.grid != sun_r.grid:
        raise SystemExit("spheres_open.tif and spheres_sun_growing.tif are not on the same grid")
    is_open = open_r.array == 1
    open_poly = _raster_polygons(is_open, open_r.grid).intersection(parcel)
    # An opening (shrink, then grow by the same amount) stays inside the
    # open ground and drops slivers too narrow to plant.
    plantable = open_poly.buffer(-0.3 * M, join_style=2).buffer(0.3 * M, join_style=2).intersection(open_poly)
    hours = sun_r.masked().astype(np.float64)
    # Zones from a 3 x 3 mean over open cells, so beds do not follow single cells.
    h = np.where(is_open, hours, 0.0)
    w = is_open.astype(np.float64)
    pad_h, pad_w = np.pad(h, 1), np.pad(w, 1)
    num = sum(pad_h[1 + dr : 1 + dr + h.shape[0], 1 + dc : 1 + dc + h.shape[1]] for dr in (-1, 0, 1) for dc in (-1, 0, 1))
    den = sum(pad_w[1 + dr : 1 + dr + h.shape[0], 1 + dc : 1 + dc + h.shape[1]] for dr in (-1, 0, 1) for dc in (-1, 0, 1))
    smooth = np.where(den > 0, num / np.maximum(den, 1), 0.0)
    classes = {
        "shade": is_open & (smooth < zones.PART_SUN_H),
        "part": is_open & (smooth >= zones.PART_SUN_H) & (smooth < BRIGHT_H),
        "sun": is_open & (smooth >= BRIGHT_H),
    }
    class_polys = {k: _raster_polygons(v, open_r.grid) for k, v in classes.items()}
    return parcel, open_r, sun_r, open_poly, plantable, class_polys


# --- hardscape -----------------------------------------------------------------

def _path_sl(style):
    end = style["path"]["end_s"]
    pts = list(PATH_SL)
    if end > pts[-1][0]:
        pts.append((end, 0.0))
    return pts


def _beside(path_sl, s, lat, side):
    """The two ends of a bench parallel to the path at (s, lat), ``side`` m to its left."""
    j = min(range(len(path_sl) - 1), key=lambda k: abs(path_sl[k][0] - s))
    (sa, la), (sb, lb) = path_sl[j], path_sl[j + 1]
    ds, dl = sb - sa, lb - la
    n = math.hypot(ds, dl)
    ds, dl = ds / n, dl / n
    c = (s - dl * side, lat + ds * side)
    return (xy(c[0] - ds * BENCH_LEN_M / 2, c[1] - dl * BENCH_LEN_M / 2),
            xy(c[0] + ds * BENCH_LEN_M / 2, c[1] + dl * BENCH_LEN_M / 2))


def hardscape(style):
    """(element, geometry, coordinates, numbers, name, reason, extra props)."""
    feats = []
    p = style["path"]
    path_sl = _path_sl(style)
    size = {"width_m": p["width_m"]}
    if p["surface"] == "plank":
        size.update(plank_m=0.16, gap_m=0.025)
    feats.append(("path", "LineString", [xy(s, lat) for s, lat in path_sl], size, p["name"], p["reason"],
                  {"surface": p["surface"]}))
    deck = None
    if style["extras"]:
        feats.append(("steps", "LineString", [xy(25.6, 0.0), xy(27.4, 0.0)],
                      {"width_m": 1.6, "height_m": 0.45, "count": 3}, "Steps", "Three low risers up to the deck", {}))
        (s0, s1), (l0, l1) = (27.4, 29.7), (-1.8, 1.6)
        deck = (s0, l0)
        ring = [xy(s0, l0), xy(s1, l0), xy(s1, l1), xy(s0, l1), xy(s0, l0)]
        feats.append(("deck", "Polygon", [ring], {"height_m": 0.45}, "Deck",
                      "A low timber deck at the end of the walk, a place to stop and look back", {}))
        feats.append(("railing", "LineString", [xy(s0 + 0.15, l1 - 0.1), xy(s1 - 0.1, l1 - 0.1), xy(s1 - 0.1, l0 + 0.1)],
                      {"height_m": 1.0, "post_spacing_m": 1.6}, "Railing", "A light railing along the back of the deck", {}))
    benches = list(style["benches"])
    if deck:
        benches.append(((27.9, 0.0), 0.0, "A bench block on the deck"))
    for i, ((s, lat), side, why) in enumerate(benches, 1):
        if side == 0.0:  # across the end of the path, or along the deck's front edge
            if deck:
                a, b = xy(deck[0] + 0.5, deck[1] + 0.5), xy(deck[0] + 0.5, deck[1] + 0.5 + BENCH_LEN_M)
            else:
                a, b = xy(s, lat - BENCH_LEN_M / 2), xy(s, lat + BENCH_LEN_M / 2)
        else:
            a, b = _beside(path_sl, s, lat, side)
        feats.append(("bench", "LineString", [a, b], {"width_m": BENCH_W_M, "height_m": BENCH_H_M}, f"Bench {i}", why,
                      {"material": style["bench_material"]}))
    for i, ((s, lat), size_m) in enumerate(style["boulders"], 1):
        feats.append(("boulder", "Point", [xy(s, lat)], {"size_m": size_m}, f"Boulder {i}",
                      "A mossy boulder at the edge of the path", {}))
    return feats


def footprint(geom_type, coords, size):
    if geom_type == "Polygon":
        return Polygon(coords[0])
    if geom_type == "Point":
        return Point(coords[0]).buffer(size["size_m"] / 2 * M)
    return LineString(coords).buffer(size.get("width_m", 0.1) / 2 * M, cap_style=2)


# --- drifts ------------------------------------------------------------------

def drifts(region, rng):
    """Cut ``region`` into long drifts: a Voronoi diagram of jittered seeds
    in a frame stretched 2.5 times along the view axis."""
    stretch = 2.5
    a, b = _U / M / stretch, _N / M
    to_v = [a[0], a[1], b[0], b[1], -float(_E @ a), -float(_E @ b)]
    m = np.array([[a[0], a[1]], [b[0], b[1]]])
    inv = np.linalg.inv(m)
    off = inv @ np.array([float(_E @ a), float(_E @ b)])
    from_v = [inv[0, 0], inv[0, 1], inv[1, 0], inv[1, 1], off[0], off[1]]
    rv = affine_transform(region, to_v)
    minx, miny, maxx, maxy = rv.bounds
    step = 1.7
    seeds = []
    y = miny
    row = 0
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
            if isinstance(p, Polygon) and p.area > 0.5 * M * M:
                out.append(p)
    return out


def _polys(g):
    return [p for p in getattr(g, "geoms", [g]) if isinstance(p, Polygon) and not p.is_empty]


def _ring_coords(p: Polygon):
    # Simplify, but never past the drift's own edge (simplify can cut corners
    # outward on a concave edge).
    q = p.simplify(0.1 * M, preserve_topology=True).intersection(p)
    parts = _polys(q)
    if not parts:
        return None
    p = max(parts, key=lambda g: g.area)
    return [[[round(x, 2), round(y, 2)] for x, y in r.coords] for r in [p.exterior, *p.interiors]]


def _species(entry, tier):
    sp = entry[3]
    return sp.get(tier) or sp.get("part") or next(iter(sp.values()))


# --- the plan ------------------------------------------------------------------

def make(style_name: str):
    style = STYLES_DEF[style_name]
    palette = style["palette"]
    rng = random.Random(SEED)
    cats = plants.load_categories(style=style_name)
    for key, (cat, habit, *_rest) in palette.items():
        cats[cat].habit(habit)  # the palette names real habits
    parcel, open_r, sun_r, open_poly, plantable, class_polys = load_site()

    hard = hardscape(style)
    # Boulders sit where they fit: the nearest spot to their target that is
    # open ground and clear of the path and benches.
    others = unary_union([footprint(t, c, sz) for el, t, c, sz, *_ in hard if el not in ("railing", "boulder")])
    for i, f in enumerate(hard):
        el, t, c, sz, name, why, extra = f
        if el != "boulder":
            continue
        s0, l0 = sl(*c[0])
        for r in np.arange(0, 3.01, 0.2):
            hits = [(s0 + r * math.cos(a), l0 + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
            hits = [q for q in hits if open_poly.contains(footprint("Point", [xy(*q)], sz).buffer(0.05 * M))
                    and footprint("Point", [xy(*q)], sz).distance(others) > 0.15 * M]
            if hits:
                hard[i] = (el, t, [xy(*hits[0])], sz, name, why, extra)
                break
        else:
            raise SystemExit(f"{name}: no open ground near {c[0]}")
        others = others.union(footprint("Point", hard[i][2], sz))
    hard_fp = unary_union([footprint(t, c, sz) for el, t, c, sz, *_ in hard if el != "railing"])
    for el, t, c, sz, name, *_ in hard:
        fp = footprint(t, c, sz)
        if not open_poly.contains(fp):
            bad = fp.difference(open_poly).area / M / M
            raise SystemExit(f"{name}: {bad:.2f} m2 of its footprint is off open ground; move it")
    path_line = LineString([xy(s, lat) for s, lat in _path_sl(style)])
    # 5 cm in from the parcel line and the open-ground edge, so coordinate
    # rounding never puts a vertex outside.
    region = plantable.buffer(-0.05 * M, join_style=2).difference(hard_fp.buffer(0.08 * M))

    def snap(target, category, habit, min_gap_m, taken, min_path_m=1.4):
        tx, ty = xy(*target)
        for r in np.arange(0, 4.01, 0.25):
            n = max(1, int(2 * math.pi * r / 0.25))
            for k in range(n):
                a = 2 * math.pi * k / n
                x, y = tx + r * M * math.cos(a), ty + r * M * math.sin(a)
                p = Point(x, y)
                if not plantable.buffer(-0.3 * M).contains(p) or path_line.distance(p) < min_path_m * M:
                    continue
                if hard_fp.buffer(1.0 * M).contains(p):
                    continue
                if any(math.dist((x, y), q) < min_gap_m * M for q in taken):
                    continue
                h = zones.hours_at(sun_r, x, y)
                if math.isfinite(h) and zones.fits(category, habit, h):
                    return round(x, 2), round(y, 2), h
        raise SystemExit(f"no spot for the {category} near {target}")

    beds = []
    for piece in drifts(region, rng):
        for tier, cpoly in class_polys.items():
            for p in _polys(piece.intersection(cpoly)):
                if p.area >= 0.5 * M * M:
                    beds.append((tier, p))

    placed, out_beds = [], []
    for tier, p in sorted(beds, key=lambda b: sl(*b[1].centroid.coords[0])):
        rings = _ring_coords(p)
        if rings is None:
            continue
        h = zones.mean_hours(sun_r, rings, open_r)
        if not math.isfinite(h):
            continue
        tier = "shade" if h < zones.PART_SUN_H else ("sun" if h >= BRIGHT_H else "part")
        d_path = path_line.distance(p) / M
        near = {k for q, k in placed if q.distance(p) < 0.05 * M}

        def ok(k):
            cat, habit, spacing, *_ = palette[k]
            if not zones.fits(cat, habit, h):
                return False
            if cat == "large_shrub" and (d_path < 1.4 or p.area < 2 * M * M
                                         or p.distance(Point(EYE)) < CLEAR_OF_EYE_M * M):
                return False  # tall shrubs stand back from the path and the visitor, in beds big enough
            return True

        pool = [k for k in style["pick"][(tier, d_path < PATH_EDGE_M)] if ok(k)]
        pool = [k for k in pool if k not in near] or pool or [k for k in style["fallback"] if ok(k)]
        if not pool:
            raise SystemExit(f"no {style_name} plant fits a bed with {h:.1f} h of sun")
        choice = rng.choice(pool)
        placed.append((p, choice))
        out_beds.append((choice, rings, h, p, tier))

    # The sunniest beds of plants that need sun, for the canopy shadow check.
    needy = [b for b in out_beds if "shade" not in zones.allowed(*palette[b[0]][:2])]
    sunniest = sorted(needy, key=lambda b: -b[2])[:3]
    canopy_cat = cats["canopy_tree"]

    def shades_sunniest(x, y):
        for cx, cy, r in zones.crown_shadows(x, y, canopy_cat.height_m(10), canopy_cat.spread_m(10), YEAR):
            sh = Point(cx, cy).buffer(r)
            if any(sh.intersection(b[3]).area / b[3].area >= 0.08 for b in sunniest):
                return True
        return False

    trees, taken = [], []
    canopy_habit = style["canopy"]["habit"]
    extra = style.get("canopy_extra", [])
    i = 0
    for n, t in enumerate(CANOPY + extra):
        spot = None
        for attempt in range(12):
            tgt = (t[0] + attempt * 0.8 * (1 if attempt % 2 else -1), t[1] + (0.6 * attempt if t[1] > 0 else -0.6 * attempt))
            try:
                x, y, h = snap(tgt, "canopy_tree", canopy_habit, 7.0, taken)
            except SystemExit:
                continue
            if not shades_sunniest(x, y):
                spot = (x, y, h)
                break
        if spot is None:
            if n >= len(CANOPY):  # an optional extra: leave it out
                continue
            raise SystemExit(f"canopy tree {n + 1}: every spot near {t} shades the sunniest beds")
        x, y, h = spot
        i += 1
        taken.append((x, y))
        trees.append(("canopy_tree", canopy_habit, f"Canopy tree {i}", x, y, h,
                      style["canopy"]["species"][(i - 1) % len(style["canopy"]["species"])], style["canopy"]["role"]))
    for i, t in enumerate(UNDERSTORY, 1):
        x, y, h = snap(t, "understory_tree", None, 3.5, taken, min_path_m=1.3)
        taken.append((x, y))
        trees.append(("understory_tree", None, f"Understory tree {i}", x, y, h,
                      style["understory"]["species"][(i - 1) % len(style["understory"]["species"])],
                      style["understory"]["role"]))

    features = [{
        "type": "Feature",
        "properties": {
            "kind": "viewpoint", "name": "persp", "eye_height_m": 1.6, "lens_mm": 35,
            "target_height_m": TARGET_HEIGHT_M,
            "note": "Visitor at the west corner of the plaza (7th Ave and Lenora St), at the start of the path, "
                    "looking north-east along it: the planting either side, trees framing the view, the path's end "
                    "in the distance. 30 m to the target, about 4 degrees up.",
        },
        "geometry": {"type": "LineString", "coordinates": [list(EYE), list(TARGET)]},
    }]
    for el, t, c, sz, name, why, extra in hard:
        coords = (list(c[0]) if t == "Point" else [list(p) for p in c] if t == "LineString"
                  else [[list(p) for p in r] for r in c])
        features.append({"type": "Feature",
                         "properties": {"kind": "hardscape", "element": el, "name": name, **sz, **extra, "reason": why},
                         "geometry": {"type": t, "coordinates": coords}})

    rows = []
    for cat, habit, name, x, y, h, species, role in trees:
        z = zones.zone(h)
        why = f"{h:.1f} h of sun ({z.replace('_', ' ')}); {role}"
        if cat == "canopy_tree":
            why += "; its summer shadow misses the sunniest beds"
        props = {"kind": "planting", "category": cat, "name": name, "species": species, "sun_hours": round(h, 2),
                 "reason": why}
        if habit:
            props["habit"] = habit
        features.append({"type": "Feature", "properties": props, "geometry": {"type": "Point", "coordinates": [x, y]}})
        rows.append((name, cat, habit, species, h, why))

    counter = {}
    for choice, rings, h, p, tier in out_beds:
        cat, habit, spacing, _, role = palette[choice]
        prefix = {"shade": "W", "part": "P", "sun": "S"}[tier]
        counter[prefix] = counter.get(prefix, 0) + 1
        name = f"{prefix}{counter[prefix]:02d}"
        species = _species(palette[choice], tier)
        why = f"{h:.1f} h of sun ({zones.zone(h).replace('_', ' ')}); {role}"
        props = {"kind": "planting", "category": cat, "name": name, "species": species, "sun_hours": round(h, 2),
                 "spacing_m": spacing, "reason": why}
        if habit:
            props["habit"] = habit
        features.append({"type": "Feature", "properties": props, "geometry": {"type": "Polygon", "coordinates": rings}})
        rows.append((name, cat, habit, species, h, why))

    doc = {
        "type": "FeatureCollection",
        "name": "demo",
        "description": f"{style['title']} for the Spheres block parcel 0660000220 (2111 7th Ave), laid out by "
                       "scripts/make_demo_plan.py from the April-September sun hours. EPSG:2926 US survey feet. "
                       "kind=planting: Point = one plant, Polygon = bed at spacing_m, with habit, species (a label "
                       "only), sun_hours and reason; kind=hardscape: path, benches, boulders (and steps, deck, "
                       "railing in some styles); kind=viewpoint: LineString eye -> target, the first is the persp "
                       "camera. Every plant stands on open ground of the parcel (LiDAR DSM - DEM < 0.5 m).",
        "style": style_name,
        "seed": SEED,
        "crs": {"type": "name", "properties": {"name": "EPSG:2926"}},
        "features": features,
    }
    return doc, rows, out_beds, trees, hard, (parcel, open_r, sun_r)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--style", choices=sorted(SPHERES_LAYOUT), default=DEFAULT_STYLE)
    a = ap.parse_args(argv)
    doc, rows, out_beds, trees, hard, (parcel, open_r, sun_r) = make(a.style)
    OUT_PLAN.write_text(json.dumps(doc, indent=1) + "\n")
    write_map(open_r, sun_r, parcel, out_beds, trees, hard)
    write_note(a.style, rows, out_beds, open_r, sun_r, parcel, trees, hard)
    n = sum(1 for f in doc["features"] if f["properties"]["kind"] == "planting")
    print(f"{OUT_PLAN.relative_to(REPO)}: style {a.style}, {n} plantings, {len(hard)} hardscape features")
    return 0


# --- the design note and zone map --------------------------------------------

ZONE_RGB = {"full_sun": (236, 196, 92), "part_sun": (214, 222, 150), "shade": (120, 150, 150)}
HARD_CHAR = {"path": "=", "steps": "^", "deck": "D", "bench": "b", "railing": "|", "boulder": "o"}


def _png(path: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[r].astype(np.uint8).tobytes() for r in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def _cell_centres(grid):
    cx = grid.x0 + (np.arange(grid.width) + 0.5) * grid.pixel
    cy = grid.y0 - (np.arange(grid.height) + 0.5) * grid.pixel
    return np.meshgrid(cx, cy)


def write_map(open_r, sun_r, parcel, out_beds, trees, hard, scale=4):
    from shapely import contains_xy

    g = open_r.grid
    px, py = _cell_centres(g)
    hours = sun_r.masked()
    rgb = np.full((g.height, g.width, 3), 255, dtype=np.uint8)
    inside = contains_xy(parcel, px, py)
    rgb[inside] = (150, 150, 150)  # trees and buildings
    is_open = (open_r.array == 1) & inside
    for z, col in ZONE_RGB.items():
        lo, hi = {"shade": (0, 3), "part_sun": (3, 6), "full_sun": (6, 99)}[z]
        rgb[is_open & (hours >= lo) & (hours < hi)] = col
    for el, t, c, sz, *_ in hard:
        rgb[contains_xy(footprint(t, c, sz), px, py)] = (150, 110, 70) if el != "railing" else (90, 90, 90)
    big = rgb.repeat(scale, 0).repeat(scale, 1)
    yy, xx = np.ogrid[: big.shape[0], : big.shape[1]]
    for cat, _, _, x, y, *_ in trees:
        c, r = (x - g.x0) / g.pixel * scale, (g.y0 - y) / g.pixel * scale
        rad = 7 if cat == "canopy_tree" else 4
        big[(xx - c) ** 2 + (yy - r) ** 2 <= rad * rad] = (40, 90, 50) if cat == "canopy_tree" else (90, 130, 70)
    for _, rings, *_ in out_beds:
        ring = np.array(rings[0])
        for (x0, y0), (x1, y1) in zip(ring[:-1], ring[1:]):
            n = int(max(abs(x1 - x0), abs(y1 - y0)) / g.pixel * scale) + 1
            for t in np.linspace(0, 1, n):
                c = int(((x0 + (x1 - x0) * t) - g.x0) / g.pixel * scale)
                r = int((g.y0 - (y0 + (y1 - y0) * t)) / g.pixel * scale)
                if 0 <= r < big.shape[0] and 0 <= c < big.shape[1]:
                    big[r, c] = (70, 70, 60)
    _png(OUT_MAP, big)


def _ascii_map(open_r, sun_r, parcel, trees, hard):
    from shapely import contains_xy

    g = open_r.grid
    hours = sun_r.masked()
    lines = []
    fps = [(el, footprint(t, c, sz)) for el, t, c, sz, *_ in hard]
    tree_cells = {(int((g.y0 - y) // g.pixel) // 2, int((x - g.x0) // g.pixel) // 2): ("T" if cat == "canopy_tree" else "t")
                  for cat, _, _, x, y, *_ in trees}
    for r in range(0, g.height, 2):
        row = ""
        for c in range(0, g.width, 2):
            x, y = g.x0 + (c + 1) * g.pixel, g.y0 - (r + 1) * g.pixel
            if (r // 2, c // 2) in tree_cells:
                row += tree_cells[(r // 2, c // 2)]
                continue
            if not contains_xy(parcel, x, y):
                row += " "
                continue
            hit = next((el for el, fp in fps if fp.contains(Point(x, y))), None)
            if hit:
                row += HARD_CHAR[hit]
            elif open_r.array[r, c] != 1:
                row += "#"
            else:
                row += {"full_sun": "F", "part_sun": "p", "shade": "."}[zones.zone(float(hours[r, c]))]
        lines.append(row.rstrip())
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


CONCEPT = {
    "pnw_woodland": """The planting is a Pacific Northwest woodland garden, the typical Seattle
garden, and it suits the light: woodland plants are happy with half a day of
sun or less. A flagstone path set in gravel winds from the corner of 7th Ave
and Lenora St through layered planting to a cedar bench at its end, with a
second cedar bench under the canopy and mossy boulders at the path's edge.

Douglas fir and western red cedar stand at the edges as a dark evergreen
backdrop and screen the towers; each canopy tree stands where its crown's
shadow on 21 June, 10:00 to 16:00, at year 10, misses the three sunniest
beds of blossom shrubs. Multi-stem vine maples are the small trees, with
their fall colour over the ferns. In the shade toward the Spheres the ground
is sword fern, salal, evergreen huckleberry, and carpets of Oregon oxalis and
wild ginger. On the part-sun ground along the middle of the plaza an
evergreen Carex sedge matrix stands in for meadow grass, with deer fern and
Oregon grape; the brighter part sun (4.5 h and more) holds the spring
blossom, red-flowering currant and Pacific rhododendron, which need some sun
to flower. Low plants (sedge, deer fern, oxalis, Oregon grape) edge the path;
the large shrubs stand at least 1.4 m back from it.

Through the year: currant and rhododendron blossom in spring, deep green in
summer, vine maple colour in fall, and in winter the conifers, ferns, salal,
huckleberry, rhododendron and sedge stay green, so the garden never looks
bare.""",
    "meadow": """The planting is a New Perennial meadow walk in the manner of Oudolf. A
timber plank walk winds through a matrix of grasses with drifts of flowers
to three low steps and a deck with a light railing. Grasses and perennials
take the part-sun ground; ferns, groundcover and an evergreen shrub screen
take the shade; canopy trees frame the view where their summer shadows miss
the sunniest beds.""",
}


def write_note(style_name, rows, out_beds, open_r, sun_r, parcel, trees, hard):
    from shapely import contains_xy

    style = STYLES_DEF[style_name]
    cats = plants.load_categories(style=style_name)
    g = open_r.grid
    px, py = _cell_centres(g)
    is_open = (open_r.array == 1) & contains_xy(parcel, px, py)
    hours = sun_r.masked()[is_open]
    cell_m2 = (g.pixel / M) ** 2
    full = float((hours >= 6).sum() * cell_m2)
    part = float(((hours >= 3) & (hours < 6)).sum() * cell_m2)
    shade = float((hours < 3).sum() * cell_m2)
    total = full + part + shade
    planted = sum(b[3].area for b in out_beds) / M / M

    def label(cat, habit):
        return cats[cat].habit(habit).label

    table = ["| Bed | Category | Habit | Example species | Sun h/day (Apr-Sep) | Zone | Reason |",
             "|---|---|---|---|---|---|---|"]
    for name, cat, habit, species, h, why in rows:
        table.append(f"| {name} | {cat} | {label(cat, habit) if habit else '-'} | {species} | {h:.1f} | "
                     f"{zones.zone(h).replace('_', ' ')} | {why} |")
    used = sorted({(r[1], r[2]) for r in rows}, key=lambda t: (plants.CATEGORY_KEYS.index(t[0]), t[1] or ""))
    rules = "\n".join(f"| {cat} | {label(cat, habit) if habit else '-'} | "
                      f"{', '.join(z.replace('_', ' ') for z in zones.ZONES if z in zones.allowed(cat, habit))} |"
                      for cat, habit in used)
    text = f"""# Demo planting: {style['title'].lower()}

Generated by `scripts/make_demo_plan.py --style {style_name}` with
`plans/demo.geojson` and `plans/demo_zones.png`; edit the script and rerun
it, not this file. Styles: {', '.join(f'`{s}`' for s in SPHERES_LAYOUT)} (default
`{DEFAULT_STYLE}`, the Seattle garden).

## The site's sun

The Spheres block plaza (parcel 0660000220, 2111 7th Ave) sits among towers.
The shade step's shade budget says how much that costs: of the parcel's
{total:.0f} m2 of open ground, averaged April to September, **{full:.0f} m2 is
full sun** (6 h or more of direct sun a day), **{part:.0f} m2 is part sun**
(3-6 h) and **{shade:.0f} m2 is shade** (under 3 h). There is almost no full
sun.

## Concept

{CONCEPT[style_name]}

The species are example labels for the practitioner, not render inputs:
the render draws the six categories of `plants/categories.yaml` and their
habits. {len(rows)} plantings cover {planted:.0f} m2 of beds.

## Sun rule per category and habit

| Category | Habit | Planted in |
|---|---|---|
{rules}

Every bed's sun is the mean growing-season sun hours of its open cells
(`s2s.zones.mean_hours`), a tree's the cell under its trunk.
`tests/test_plan.py` checks each against the rule.

## Zone map

![zones](demo_zones.png)

North is up, one character is 1 m: `F` full sun, `p` part sun, `.` shade,
`#` trees and buildings (not plantable), `=` path, `b` benches, `o`
boulders, `^` steps, `D` deck, `|` railing, `T` canopy tree, `t`
understory tree. In the PNG, yellow is full sun, pale green part sun,
blue-grey shade, with bed outlines.

```
{_ascii_map(open_r, sun_r, parcel, trees, hard)}
```

## Beds and trees

Bed names: `S` brighter part sun (4.5 h and more), `P` part sun, `W`
shade.

{chr(10).join(table)}
"""
    OUT_NOTE.write_text(text)


if __name__ == "__main__":
    raise SystemExit(main())
