"""The real-time 3D view of the demo site (Kerry Park).

    python -m s2s.export3d --site seattle/1731800300            # Blender in the background, then stage
    python -m s2s.export3d --site seattle/1731800300 --reuse    # restage from the last Blender export

Exports the site's ``site.blend`` (``build/sites/<city>/<PIN>/``, the scene
its renders came from) with Blender's glTF exporter
(``s2s/export3d_blender.py``) and stages the 3D view into the site's viewer
folder (``output/sites/<city>/<PIN>/3d/``):

* ``scene.glb``: the neighbourhood (ground beyond the DEM, buildings as their
  extruded boxes, LiDAR blobs), the hardscape and rocks, flat colours;
* ``forms/*.glb``: one small mesh per plant form and piece (wood, four leaf
  quarters, accent), white, unit size: the viewer instances them;
* ``plants.bin``: every plant (the plan's and the neighbours' trees) sorted
  by form, with its position, turn, spread and height at years 0, 3 and 10,
  its look (seasonal colours, leaf cover, height factor) and tint: the same
  formula as the Geometry Nodes tree (``plant_stage``), so every season and
  growth year is one file;
* ``ground.bin``: the DEM ground at 1 m with texture coordinates of the
  sun-hours rasters, which the viewer drapes on it;
* ``view3d.json``: the geographic origin, the frame, the files, their sizes,
  the parcel outline on the ground and the sun of each season.

Coordinates are metres east, north and up of the scene origin (the DEM
centre, ``origin.lon``/``origin.lat``), turned by the meridian convergence so
+Y is true north and lowered by ``z0`` so the ground at the origin is at 0.

Any batch site exports (The batch removed the 3D export's Kerry-only allowlist):
``--site <city>/<PIN>`` one site, ``--all`` every site with a scene. The
scene is ``build/sites/<site>/site.blend`` or, when the pipeline built it, the
gathered ``output/sites/<site>/prepare/site.blend``. The size budget
(``--budget-mb``, 10 MB) is checked before staging; over it, nothing is
staged, an older 3D tab of the site is removed, and ``--site`` exits 1 while
``--all`` goes on and lists the site in ``build/export3d/summary.json``.
Large outputs stay out of git (build/ and output/ are ignored).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from s2s import geo
from s2s.plants import SEASONS

REPO = Path(__file__).resolve().parents[1]
BLENDER_SCRIPT = REPO / "s2s" / "export3d_blender.py"
DEFAULT_SITE = "seattle/1731800300"  # Kerry Park, 211 W Highland Dr (batch/sites.txt)
CITIES = ("seattle", "austin", "vancouver")  # s2s/sources.py
YEARS = (0, 3, 10)
BUDGET_MB = 10.0
VIEW3D_DIR = "3d"
VIEW3D_JSON = f"{VIEW3D_DIR}/view3d.json"  # s2s.viewer.VIEW3D
GROUND_STEP = 2  # DEM vertices per ground vertex: 0.5 m -> 1 m
PARCEL_LIFT_M = 0.3  # the outline sits this far above the ground
VERSION = 1

# Faces kept per form piece (quads). The leaf budget thins the cards evenly
# across the crown and scales each kept card up to hold the cover; wood is
# collapse-decimated. Small forms keep everything under their budget.
BUDGETS = {
    "tree": {"wood": 90, "leaf": 260, "accent": 60},
    "small_tree": {"wood": 90, "leaf": 220, "accent": 60},
    "conifer": {"wood": 50, "leaf": 300, "accent": 60},
    "mound": {"wood": 6, "leaf": 44, "accent": 16},
    "tuft": {"wood": 4, "leaf": 14, "accent": 8},
    "mat": {"wood": 4, "leaf": 20, "accent": 8},
    "flower": {"wood": 4, "leaf": 10, "accent": 10},
    "fern": {"wood": 4, "leaf": 32, "accent": 12},
    "default": {"wood": 30, "leaf": 80, "accent": 30},
}
# Decimation of the ground beyond the DEM: with angle_deg, faces within it of
# coplanar merge first (never across ground classes); then a collapse to
# ratio. Context has no planar step, which ran over 10 minutes on
# Republic Square's flat 468k-face context (the collapse alone takes 8 s).
# "Rock*" matches every name with that prefix: Austin's Sand3D rocks (up to
# 70 of 3,000 faces) would otherwise put Republic Square at 12 MB.
DECIMATE = {"Context": {"ratio": 0.03}, "Rock*": {"ratio": 0.2}}


def decimate_for(name: str, decimate: dict) -> dict | None:
    """The decimation of a static object: its own entry, else a "Prefix*" one."""
    if name in decimate:
        return decimate[name]
    return next((v for k, v in decimate.items() if k.endswith("*") and name.startswith(k[:-1])), None)

# Material name -> look key (plants/styles/<style>.yaml or scene.NEIGHBOUR_LOOK).
MATERIAL_LOOK = {
    "S2S Mulch": "bed_ground", "S2S Street": "asphalt", "S2S Sidewalk": "sidewalk", "S2S Lawn": "lawn",
    "S2S Walls": "walls", "S2S Roofs": "roofs", "S2S Timber": "timber", "S2S Bench": "bench",
    "S2S Railing": "railing", "S2S Cedar": "cedar", "S2S Stone": "flagstone", "S2S Gravel": "gravel",
    "S2S Bark": "bark", "S2S Limestone": "limestone",
}


FALLBACK_COLOUR = [0.45, 0.45, 0.45]  # linear grey for a material MATERIAL_LOOK does not name


class ExportError(RuntimeError):
    pass


class OverBudget(ExportError):
    """The staged 3D view would be over the size budget: no 3D tab, not broken."""


# --- colours ---------------------------------------------------------------------


def hex_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def linear_to_srgb(c: float) -> float:
    c = min(1.0, max(0.0, float(c)))
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def _first(v):
    """A look entry's colour: a hex string, or the first of a pair (or of a pair of pairs)."""
    while isinstance(v, (list, tuple)):
        v = v[0]
    return v


def material_colours(style: str) -> dict[str, list[float]]:
    """The flat colour (linear RGB, glTF's baseColorFactor) of every scene
    material, from the style's look: the first tone of each pair."""
    from s2s import scene

    look = scene.style_look(style)
    nl = scene.neighbour_look(look)
    out = {name: hex_rgb(_first(look.get(key, nl.get(key))))
           for name, key in MATERIAL_LOOK.items() if look.get(key, nl.get(key)) is not None}
    out["S2S Paving"] = hex_rgb(scene.PAVING[0])
    out["S2S Occluder"] = hex_rgb(_first(look["towers"]))
    return {k: [round(srgb_to_linear(c), 4) for c in v] for k, v in out.items()}


def settings() -> dict:
    """What export3d_blender.py reads (``--settings``); it takes the colours
    from the scene's own style (``material_colours``)."""
    return {"budgets": BUDGETS, "decimate": DECIMATE}


# --- plants ----------------------------------------------------------------------


def plant_stage(attrs: dict, years: float, season: str) -> dict:
    """Spread and height (metres) of every plant at ``years`` in ``season``:
    the Geometry Nodes tree of scene._plant_nodes, f = f0 + (1 - f0) *
    min(1, years / T) ** k, height = f * vigor * h_mature * hf[season] * hs,
    spread = f * vigor * s_mature * ss."""
    i = SEASONS.index(season)
    T = np.asarray(attrs["s2s_T"], np.float64)
    progress = np.minimum(np.divide(years, T, out=np.ones_like(T), where=T > 0), 1.0)
    f0 = np.asarray(attrs["s2s_f0"], np.float64)
    frac = f0 + (1.0 - f0) * progress ** np.asarray(attrs["s2s_k"], np.float64)
    size = frac * attrs["s2s_vigor"]
    height = size * attrs["s2s_h_mature"] * attrs[f"s2s_hf_{i}"] * attrs["s2s_hs"]
    spread = size * attrs["s2s_s_mature"] * attrs["s2s_ss"]
    return {"height": height, "spread": spread}


def looks(attrs: dict) -> tuple[list[dict], np.ndarray]:
    """The distinct seasonal looks (colour and accent as sRGB 0-255, leaf
    cover, height factor, per season) and each plant's look index."""
    n = len(attrs["position"])
    cols = []
    for i in range(4):
        cols += [np.asarray(attrs[f"s2s_col_{i}"]).reshape(n, 3), np.asarray(attrs[f"s2s_acc_{i}"]).reshape(n, 3),
                 np.asarray(attrs[f"s2s_fol_{i}"]).reshape(n, 1), np.asarray(attrs[f"s2s_hf_{i}"]).reshape(n, 1)]
    table = np.round(np.concatenate(cols, axis=1).astype(np.float64), 4)
    uniq, inverse = np.unique(table, axis=0, return_inverse=True)
    out = []
    for row in uniq:
        k = 0
        look = {"color": [], "accent": [], "foliage": [], "heightFactor": []}
        for _ in range(4):
            look["color"].append([round(255 * linear_to_srgb(c)) for c in row[k:k + 3]])
            look["accent"].append([round(255 * linear_to_srgb(c)) for c in row[k + 3:k + 6]])
            look["foliage"].append(round(float(row[k + 6]), 3))
            look["heightFactor"].append(round(float(row[k + 7]), 3))
            k += 8
        out.append(look)
    return out, inverse.reshape(-1).astype(np.uint16)


def rotate_xy(xy: np.ndarray, deg: float) -> np.ndarray:
    """Turn points counterclockwise by ``deg`` about the origin."""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    x, y = xy[..., 0], xy[..., 1]
    return np.stack([c * x - s * y, s * x + c * y], axis=-1)


def plants_binary(attrs: dict, frame: dict) -> tuple[bytes, dict]:
    """plants.bin and its layout for view3d.json: the plants sorted by form
    slot; float32 position (east, north, up; metres), yaw (degrees,
    counterclockwise from the model's +X), spread and height at each of
    YEARS before the season's height factor; uint16 look; uint8 tint."""
    pos = np.asarray(attrs["position"], np.float64)
    slot = np.asarray(attrs["s2s_form"], np.int64)
    order = np.argsort(slot, kind="stable")
    n = len(pos)
    enu = np.empty((n, 3), np.float64)
    enu[:, :2] = rotate_xy(pos[:, :2], frame["rotation_deg"])
    enu[:, 2] = pos[:, 2] - frame["z0"]
    yaw = np.degrees(np.asarray(attrs["s2s_rot"], np.float64)) + frame["rotation_deg"]
    no_hf = dict(attrs)
    for i in range(4):
        no_hf[f"s2s_hf_{i}"] = np.ones(n)
    stages = [plant_stage(no_hf, y, SEASONS[0]) for y in YEARS]
    spread = np.stack([s["spread"] for s in stages], axis=1)
    height = np.stack([s["height"] for s in stages], axis=1)
    table, look = looks(attrs)
    tint = np.clip(np.asarray(attrs["s2s_tint"], np.float64) * 255, 0, 255).astype(np.uint8)

    parts, layout, offset = [], {}, 0
    for name, arr, size in (("position", enu[order].astype("<f4"), 3), ("yaw", yaw[order].astype("<f4"), 1),
                            ("spread", spread[order].astype("<f4"), len(YEARS)),
                            ("height", height[order].astype("<f4"), len(YEARS)),
                            ("look", look[order].astype("<u2"), 1), ("tint", tint[order], 1)):
        b = np.ascontiguousarray(arr).tobytes()
        layout[name] = {"offset": offset, "type": {1: "u8", 2: "u16", 4: "f32"}[arr.dtype.itemsize], "size": size}
        parts.append(b)
        offset += len(b)
        offset += (-offset) % 4  # keep every array 4-byte aligned
        parts.append(b"\0" * ((-len(b)) % 4))
    counts = np.bincount(slot[order], minlength=int(slot.max()) + 1 if n else 0)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]) if n else []
    ranges = {int(s): {"start": int(starts[s]), "count": int(counts[s])} for s in range(len(counts)) if counts[s]}
    return b"".join(parts), {"count": int(n), "years": list(YEARS), "arrays": layout, "looks": table,
                             "ranges": ranges}


# --- ground ----------------------------------------------------------------------


def ground_binary(terrain: dict, frame: dict, raster: dict | None, step: int = GROUND_STEP) -> tuple[bytes, dict]:
    """ground.bin: the DEM ground every ``step`` vertices (plus the last row
    and column, so the edge meets the neighbourhood's ground), float32
    positions, normals and sun-raster texture coordinates, uint32 indices.
    The sun-hours rasters are on the DEM grid (s2s.shade), so pixel (row,
    col) is vertex (ny - 1 - row, col); u and v are pixel centres, v down
    from the image's top (north) row."""
    x, y, z = (np.asarray(terrain[k], np.float64) for k in ("x", "y", "z"))
    ny, nx = z.shape
    if raster is not None and (raster["width"], raster["height"]) != (nx, ny):
        raise ExportError(f"sun-hours raster is {raster['width']} x {raster['height']}, the terrain {nx} x {ny}")
    cols = np.unique(np.r_[np.arange(0, nx, step), nx - 1])
    rows = np.unique(np.r_[np.arange(0, ny, step), ny - 1])
    zz = z[np.ix_(rows, cols)]
    if np.isnan(zz).any():
        zz = np.where(np.isnan(zz), np.nanmedian(z), zz)
    gx, gy = np.meshgrid(x[cols], y[rows])
    xy = rotate_xy(np.stack([gx, gy], -1), frame["rotation_deg"])
    pos = np.stack([xy[..., 0], xy[..., 1], zz - frame["z0"]], -1)
    # normals from the grid's slopes (in the grid's own axes, then turned)
    dzdx = np.gradient(zz, x[cols], axis=1)
    dzdy = np.gradient(zz, y[rows], axis=0)
    nrm = np.stack([-dzdx, -dzdy, np.ones_like(zz)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm[..., :2] = rotate_xy(nrm[..., :2], frame["rotation_deg"])
    u = (cols + 0.5) / nx
    v = (ny - 1 - rows + 0.5) / ny
    uu, vv = np.meshgrid(u, v)
    tex = np.stack([uu, vv], -1)
    h, w = len(rows), len(cols)
    idx = np.arange(h * w, dtype=np.uint32).reshape(h, w)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    tris = np.stack([a, b, c, a, c, d], -1).reshape(-1)
    parts = [pos.astype("<f4").tobytes(), nrm.astype("<f4").tobytes(), tex.astype("<f4").tobytes(),
             tris.astype("<u4").tobytes()]
    layout, offset = {}, 0
    for name, p, size, t in zip(("position", "normal", "texCoord", "indices"), parts, (3, 3, 2, 1),
                                ("f32", "f32", "f32", "u32")):
        layout[name] = {"offset": offset, "type": t, "size": size}
        offset += len(p)
    return b"".join(parts), {"vertices": int(h * w), "triangles": int(len(tris) // 3), "arrays": layout,
                             "draped": raster is not None}


def ground_height(terrain: dict, x: float, y: float) -> float:
    """Bilinear height of the DEM ground at scene (grid) point (x, y)."""
    xs, ys, z = (np.asarray(terrain[k], np.float64) for k in ("x", "y", "z"))
    fx = np.clip(np.interp(x, xs, np.arange(len(xs))), 0, len(xs) - 1.001)
    fy = np.clip(np.interp(y, ys, np.arange(len(ys))), 0, len(ys) - 1.001)
    i, j = int(fy), int(fx)
    ty, tx = fy - i, fx - j
    q = z[i:i + 2, j:j + 2]
    if np.isnan(q).any():
        return float(np.nanmedian(z))
    return float((q[0, 0] * (1 - tx) + q[0, 1] * tx) * (1 - ty) + (q[1, 0] * (1 - tx) + q[1, 1] * tx) * ty)


def parcel_outline(parcel_lonlat: dict, meta: dict, terrain: dict, frame: dict) -> list[list[list[float]]]:
    """The parcel's rings (lon/lat GeoJSON, the viewer's parcel.geojson) in
    the view frame, each vertex on the ground plus PARCEL_LIFT_M. Edges are
    split every 2 m so the outline follows the slope."""
    from s2s import crs as crs_mod

    crs = meta.get("s2s_crs", "EPSG:2926")
    unit = crs_mod.get(crs).unit_m
    rings = []
    for feat in parcel_lonlat.get("features", [parcel_lonlat]):
        g = feat.get("geometry", feat)
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            for ring in poly[:1]:
                pts = []
                xy = [geo.from_lonlat(lon, lat, crs) for lon, lat in ring]
                xy = [((px - meta["s2s_origin_x"]) * unit, (py - meta["s2s_origin_y"]) * unit) for px, py in xy]
                for (x0, y0), (x1, y1) in zip(xy, xy[1:] + xy[:1]):
                    n = max(1, int(math.hypot(x1 - x0, y1 - y0) / 2.0))
                    for k in range(n):
                        t = k / n
                        pts.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
                pts.append(pts[0])
                arr = np.array(pts)
                enu = rotate_xy(arr, frame["rotation_deg"])
                rings.append([[round(float(e[0]), 2), round(float(e[1]), 2),
                               round(ground_height(terrain, p[0], p[1]) - frame["z0"] + PARCEL_LIFT_M, 2)]
                              for e, p in zip(enu, arr)])
    return rings


def season_suns(meta: dict, year: int) -> dict:
    """The renders' sun (14:00 local on each season date, D6) as a true
    azimuth and an elevation, for the viewer's light."""
    from s2s import render_task

    crs = meta.get("s2s_crs", "EPSG:2926")
    x, y = meta["s2s_origin_x"], meta["s2s_origin_y"]
    out = {}
    for s in SEASONS:
        a = render_task.sun_angles(s, year, x, y, crs, meta.get("s2s_timezone"))
        true_az = (a.grid_azimuth - geo.convergence_deg(x, y, crs)) % 360.0
        out[s] = {"azimuth": round(true_az, 2), "elevation": round(a.elevation, 2)}
    return out


# --- the command -----------------------------------------------------------------


@dataclass(frozen=True)
class Paths:
    site: str  # "<city>/<PIN>"
    blend: Path
    viewer: Path  # the site's staged viewer folder
    work: Path  # Blender's export, before staging


def site_paths(site: str, root: Path = REPO, blend: Path | None = None, viewer: Path | None = None,
               work: Path | None = None) -> Paths:
    site = site.strip().strip("/")
    city, _, pin = site.partition("/")
    if city not in CITIES or not pin.isalnum():
        raise ExportError(f"{site!r}: --site takes <city>/<PIN>, a city of {', '.join(CITIES)} and a parcel number")
    root = Path(root)
    if blend is None:
        blend = root / "build" / "sites" / site / "site.blend"
        built = root / "output" / "sites" / site / "prepare" / "site.blend"  # built by the pipeline
        if not blend.is_file() and built.is_file():
            blend = built
    return Paths(site, Path(blend),
                 Path(viewer) if viewer else root / "output" / "sites" / site,
                 Path(work) if work else root / "build" / "export3d" / site)


def run_blender(blender: str, p: Paths, settings_path: Path, log=print) -> None:
    cmd = [blender, "-b", str(p.blend), "-P", str(BLENDER_SCRIPT), "--", "--out-dir", str(p.work),
           "--settings", str(settings_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-20:])
        raise ExportError(f"blender failed ({proc.returncode}):\n{tail}")
    for line in proc.stdout.splitlines():
        if line.startswith("s2s "):
            log(f"  {line}")


def build(work: Path, viewer: Path, budget_mb: float = BUDGET_MB, year: int | None = None) -> dict:
    """Turn Blender's export in ``work`` into the staged files under
    ``work/stage``, check the budget and return view3d.json."""
    work = Path(work)
    summary = json.loads((work / "export.json").read_text())
    meta, frame = summary["meta"], summary["frame"]
    attrs = dict(np.load(work / "plants.npz"))
    terrain = dict(np.load(work / "terrain.npz"))
    sun_json = viewer / "sun_hours" / "sun_hours.json"
    raster = json.loads(sun_json.read_text()) if sun_json.is_file() else None
    parcel_file = viewer / "parcel.geojson"
    stage = work / "stage"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "forms").mkdir(parents=True)

    plants_bin, plants_meta = plants_binary(attrs, frame)
    (stage / "plants.bin").write_bytes(plants_bin)
    ground_bin, ground_meta = ground_binary(terrain, frame, raster)
    (stage / "ground.bin").write_bytes(ground_bin)
    shutil.copyfile(work / "scene.glb", stage / "scene.glb")
    slots = []
    for s in summary["slots"]:
        if str(s["slot"]) not in {str(k) for k in plants_meta["ranges"]}:
            continue
        pieces = {}
        for piece, info in s["pieces"].items():
            shutil.copyfile(work / info["file"], stage / info["file"])
            pieces[piece] = {"file": info["file"], "faces": info["faces"]}
        slots.append({"slot": s["slot"], "form": s["form"], "pieces": pieces, **plants_meta["ranges"][s["slot"]]})
    colours = material_colours(meta.get("s2s_style") or "pnw_woodland")
    if year is None:
        year = int(raster["year"]) if raster and str(raster.get("year", "")).isdigit() else datetime.date.today().year
    view = {
        "version": VERSION,
        "site": {"pin": meta.get("s2s_pin"), "address": meta.get("s2s_address"), "style": meta.get("s2s_style")},
        "origin": {"lon": meta["s2s_lon"], "lat": meta["s2s_lat"], "crs": meta.get("s2s_crs"),
                   "x": meta["s2s_origin_x"], "y": meta["s2s_origin_y"]},
        "frame": {"rotationDeg": round(frame["rotation_deg"], 4), "z0": frame["z0"],
                  "note": "metres east, north, up of origin; scene grid turned by rotationDeg (ccw), z - z0"},
        "scene": "scene.glb",
        "groundColour": [round(255 * linear_to_srgb(c)) for c in colours["S2S Mulch"]] + [255],
        "plants": {"file": "plants.bin", **{k: v for k, v in plants_meta.items() if k != "ranges"},
                   "bark": [round(255 * linear_to_srgb(c)) for c in colours["S2S Bark"]],
                   "slots": slots},
        "ground": {"file": "ground.bin", **ground_meta},
        "parcel": parcel_outline(json.loads(parcel_file.read_text()), meta, terrain, frame)
        if parcel_file.is_file() else [],
        "sun": season_suns(meta, year),
        "year": year,
        "seasons": list(SEASONS),
        "staticFaces": summary["static"],
    }
    sizes = {str(f.relative_to(stage)): f.stat().st_size for f in sorted(stage.rglob("*")) if f.is_file()}
    view["sizes"] = sizes
    view["totalBytes"] = sum(sizes.values())
    view["budgetBytes"] = int(budget_mb * 1e6)
    (stage / "view3d.json").write_text(json.dumps(view, indent=1) + "\n")
    view["totalBytes"] += (stage / "view3d.json").stat().st_size
    if view["totalBytes"] > view["budgetBytes"]:
        raise OverBudget(f"the 3D view is {view['totalBytes'] / 1e6:.2f} MB, over the {budget_mb:g} MB budget; "
                          "nothing staged (lower BUDGETS or DECIMATE in s2s/export3d.py)")
    return view


def stage(work: Path, viewer: Path) -> Path:
    """Replace ``viewer/3d`` with ``work/stage`` and add it to viewer.json."""
    dest = Path(viewer) / VIEW3D_DIR
    tmp = Path(viewer) / (VIEW3D_DIR + ".new")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(Path(work) / "stage", tmp)
    if dest.exists():
        shutil.rmtree(dest)
    tmp.rename(dest)
    index = Path(viewer) / "viewer.json"
    if index.is_file():
        data = json.loads(index.read_text())
        data["view3d"] = VIEW3D_JSON
        index.write_text(json.dumps(data, indent=1) + "\n")
    return dest / "view3d.json"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m s2s.export3d", description=__doc__.split("\n\n")[0])
    ap.add_argument("--site", default=DEFAULT_SITE, help=f"<city>/<PIN> (default {DEFAULT_SITE}, Kerry Park)")
    ap.add_argument("--all", action="store_true", help="every batch site with a scene (build/batch/state.json)")
    ap.add_argument("--root", type=Path, default=REPO, help="repository root holding build/ and output/")
    ap.add_argument("--blend", type=Path, help="site.blend (default <root>/build/sites/<site>/site.blend)")
    ap.add_argument("--viewer-dir", type=Path, help="the site's viewer (default <root>/output/sites/<site>)")
    ap.add_argument("--work-dir", type=Path, help="Blender's export (default <root>/build/export3d/<site>)")
    ap.add_argument("--blender", default=os.environ.get("S2S_BLENDER", "blender"), help="Blender 4.2 executable")
    ap.add_argument("--budget-mb", type=float, default=BUDGET_MB, help="size budget of the staged 3D view")
    ap.add_argument("--year", type=int, help="calendar year of the season suns (default: the sun-hours year)")
    ap.add_argument("--reuse", action="store_true", help="skip Blender; restage the last export in --work-dir")
    return ap.parse_args(argv)


def export_site(p: Paths, blender: str, budget_mb: float = BUDGET_MB, year: int | None = None,
                reuse: bool = False) -> dict:
    """Export, check the budget and stage one site. Over the budget
    (OverBudget) nothing is staged and an older 3D tab is removed."""
    if not (p.viewer / "viewer.json").is_file():
        raise ExportError(f"{p.viewer} has no viewer.json: stage the site first (python -m s2s.batch stage)")
    if not reuse:
        if not p.blend.is_file():
            raise ExportError(f"{p.blend} not found: build the site's scene first (python -m s2s.batch prepare)")
        p.work.mkdir(parents=True, exist_ok=True)
        sp = p.work / "settings.json"
        sp.write_text(json.dumps(settings(), indent=1))
        print(f"s2s export3d: {p.blend} -> {p.work}", flush=True)
        run_blender(blender, p, sp)
    elif not (p.work / "export.json").is_file():
        raise ExportError(f"--reuse: {p.work} has no export.json")
    try:
        view = build(p.work, p.viewer, budget_mb, year)
    except OverBudget:
        unstage(p.viewer)
        raise
    stage(p.work, p.viewer)
    return view


def unstage(viewer: Path) -> None:
    """Remove a site's 3D tab: its 3d/ folder and viewer.json's view3d."""
    if (Path(viewer) / VIEW3D_DIR).exists():
        shutil.rmtree(Path(viewer) / VIEW3D_DIR)
    index = Path(viewer) / "viewer.json"
    if index.is_file():
        data = json.loads(index.read_text())
        if data.get("view3d"):
            data["view3d"] = None
            index.write_text(json.dumps(data, indent=1) + "\n")


SUMMARY = Path("build") / "export3d" / "summary.json"


def batch_sites(root: Path = REPO) -> list[str]:
    """Every site of build/batch/state.json with a garden (not mostly building)."""
    state = Path(root) / "build" / "batch" / "state.json"
    sites = json.loads(state.read_text())["sites"].values() if state.is_file() else []
    return sorted(e["dir"] for e in sites if e.get("dir") and e.get("status") not in ("no_garden", "dropped", "error"))


def export_all(sites: list[str], root: Path, blender: str, budget_mb: float = BUDGET_MB, year: int | None = None,
               log=print) -> dict:
    """Export every site in turn; one site's failure or budget never stops
    the others. Writes and returns the summary (bytes per exported site,
    the reason per site over budget or failed)."""
    summary: dict = {"budgetBytes": int(budget_mb * 1e6), "exported": {}, "overBudget": {}, "failed": {}}
    for site in sites:
        try:
            view = export_site(site_paths(site, root), blender, budget_mb, year)
            summary["exported"][site] = view["totalBytes"]
            log(f"s2s export3d: {site} {view['totalBytes'] / 1e6:.2f} MB")
        except OverBudget as e:
            summary["overBudget"][site] = str(e)
            log(f"s2s export3d: {site} no 3D tab: {e}")
        except ExportError as e:
            summary["failed"][site] = str(e)
            log(f"s2s export3d: {site} failed: {e}")
    out = Path(root) / SUMMARY
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    if a.all:
        s = export_all(batch_sites(a.root), a.root, a.blender, a.budget_mb, a.year)
        print(f"s2s export3d: {len(s['exported'])} exported, {len(s['overBudget'])} over budget "
              f"({', '.join(s['overBudget']) or 'none'}), {len(s['failed'])} failed -> {a.root / SUMMARY}")
        return 1 if s["failed"] else 0
    try:
        p = site_paths(a.site, a.root, a.blend, a.viewer_dir, a.work_dir)
        view = export_site(p, a.blender, a.budget_mb, a.year, a.reuse)
        out = p.viewer / VIEW3D_JSON
    except ExportError as e:
        print(f"s2s export3d: {e}", file=sys.stderr)
        return 1
    for name, size in view["sizes"].items():
        print(f"  {size / 1e6:7.3f} MB  {name}")
    print(f"s2s export3d: {view['totalBytes'] / 1e6:.2f} MB of {a.budget_mb:g} MB, {view['plants']['count']} plants "
          f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
