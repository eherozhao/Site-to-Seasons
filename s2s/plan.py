"""The planting plan: plans/demo.geojson.

A GeoJSON FeatureCollection in the site's CRS (s2s.crs: EPSG:2926 or
EPSG:2277 in US survey feet, EPSG:26910 in metres). Each feature has a
``kind`` property:

* ``planting`` with ``category`` (one of plants/categories.yaml) and an
  optional ``habit`` of that category. A Point is one plant; a Polygon is a
  bed filled at ``spacing_m`` metres. Documentation the renderer ignores:
  ``name``, ``species`` (an example species label), ``sun_hours`` (growing
  season, from s2s.zones) and ``reason``.
* ``hardscape`` with ``element``: ``path`` (LineString centre line,
  ``width_m``, optional ``surface`` ``plank`` (default; ``plank_m``,
  ``gap_m``), ``flagstone`` (stepping stones set in gravel) or ``gravel``),
  ``boulder`` (Point, ``size_m`` across, optional ``rock``: ``boulder``,
  ``outcrop`` or ``rubble``, the limestone kind of the Sand3D step), ``steps``
  (LineString from the foot to the top, ``width_m``, ``height_m``,
  ``count``), ``deck`` (Polygon platform, ``height_m``), ``bench``
  (LineString along the seat, ``width_m``, ``height_m``) or ``railing``
  (LineString, ``height_m``).
* ``viewpoint`` with ``name``, ``eye_height_m``, ``lens_mm`` and optional
  ``target_height_m``: a LineString from where the visitor stands to where
  they look. The first viewpoint must be ``persp``, the human-eye camera.

An optional top-level ``seed`` makes the bed scatter repeatable, and
``style`` (STYLES, default ``pnw_woodland``) names the planting style the
plan was drawn in; scene.py picks its look from it. Runs inside
Blender, so it uses only the standard library.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

from s2s import crs as crs_mod
from s2s import styles as styles_mod
from s2s.grid import CRS

REPO = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = REPO / "plans" / "demo.geojson"
CAMERA_NAME = "persp"
DEFAULT_TARGET_HEIGHT_M = 1.2
JITTER = 0.35  # of the spacing; keeps beds from looking like a grid
VARIANTS = 3  # shapes per form, picked per plant
STYLES = styles_mod.names() or ("pnw_woodland", "meadow")  # plants/styles/*.yaml; scene.py picks its look by style
DEFAULT_STYLE = "pnw_woodland"  # the Seattle default


class PlanError(ValueError):
    """The plan file is malformed."""


@dataclass(frozen=True)
class Planting:
    category: str
    geometry: str  # "Point" or "Polygon"
    coordinates: tuple  # Point: (x, y); Polygon: rings of (x, y)
    spacing_m: float | None = None
    habit: str | None = None
    name: str = ""
    species: str = ""
    sun_hours: float | None = None
    reason: str = ""


HARDSCAPE = {
    # element: (geometry, required numbers, optional numbers with defaults)
    "path": ("LineString", ("width_m",), {"plank_m": 0.16, "gap_m": 0.025}),
    "steps": ("LineString", ("width_m", "height_m", "count"), {}),
    "deck": ("Polygon", ("height_m",), {}),
    "bench": ("LineString", ("width_m", "height_m"), {}),
    "railing": ("LineString", ("height_m",), {"post_spacing_m": 1.6}),
    "boulder": ("Point", ("size_m",), {}),
}
SURFACES = ("plank", "flagstone", "gravel")
ROCKS = ("boulder", "outcrop", "rubble", "mossy_boulder")  # The Sand3D step (mossy_boulder: The camera check): a boulder's optional ``rock`` (s2s.sand3d rocks)
BENCH_MATERIALS = ("stone", "cedar")


@dataclass(frozen=True)
class Hardscape:
    element: str
    geometry: str
    coordinates: tuple  # LineString: (x, y) points; Polygon: rings of (x, y)
    size: dict  # the element's numbers, metres (count is a count)
    name: str = ""
    reason: str = ""
    surface: str = ""  # path: plank, flagstone or gravel; bench: stone or cedar; boulder: its rock (ROCKS) or ""


@dataclass(frozen=True)
class Viewpoint:
    name: str
    eye: tuple[float, float]  # CRS units
    target: tuple[float, float]
    eye_height_m: float
    target_height_m: float
    lens_mm: float


@dataclass(frozen=True)
class PlantPoint:
    category: str
    x: float  # CRS units
    y: float
    rotation: float  # radians about the vertical
    vigor: float  # per-plant size multiplier, 0.8-1.2
    habit: str | None = None
    variant: int = 0  # which of the form's VARIANTS shapes
    species: str = ""  # the planting's example species


@dataclass(frozen=True)
class PlantingPlan:
    plantings: tuple[Planting, ...]
    viewpoints: tuple[Viewpoint, ...]
    seed: int = 0
    hardscape: tuple[Hardscape, ...] = ()
    style: str = DEFAULT_STYLE
    crs: str = CRS

    @property
    def camera(self) -> Viewpoint:
        return self.viewpoints[0]

    def scatter(self, seed: int | None = None) -> list[PlantPoint]:
        """Every plant: points as they are, beds filled on a jittered
        triangular lattice at their spacing. Same seed, same plants."""
        rng = random.Random(self.seed if seed is None else seed)
        out: list[PlantPoint] = []
        for p in self.plantings:
            if p.geometry == "Point":
                xy = [p.coordinates]
            else:
                xy = _fill(p.coordinates, p.spacing_m * crs_mod.per_m(self.crs), rng)
            for x, y in xy:
                rot, vigor = rng.uniform(0, 2 * math.pi), rng.uniform(0.85, 1.15)
                out.append(PlantPoint(p.category, x, y, rot, vigor, p.habit, rng.randrange(VARIANTS), p.species))
        return out


def _inside(x: float, y: float, ring) -> bool:
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def _in_polygon(x: float, y: float, rings) -> bool:
    return _inside(x, y, rings[0]) and not any(_inside(x, y, hole) for hole in rings[1:])


def _fill(rings, spacing: float, rng: random.Random) -> list[tuple[float, float]]:
    xs = [p[0] for p in rings[0]]
    ys = [p[1] for p in rings[0]]
    row_h = spacing * math.sqrt(3) / 2
    pts = []
    y = min(ys) + row_h / 2
    row = 0
    while y < max(ys):
        x = min(xs) + spacing * (0.25 if row % 2 else 0.75)
        while x < max(xs):
            jx = x + rng.uniform(-JITTER, JITTER) * spacing
            jy = y + rng.uniform(-JITTER, JITTER) * row_h
            if _in_polygon(jx, jy, rings):
                pts.append((jx, jy))
            x += spacing
        y += row_h
        row += 1
    return pts


def _crs_of(doc: dict) -> str | None:
    """The document's CRS when s2s.crs supports it, else None."""
    name = ((doc.get("crs") or {}).get("properties") or {}).get("name") or ""
    return crs_mod.normalize(name) if crs_mod.is_supported(name) else None


def _xy(c, where: str) -> tuple[float, float]:
    try:
        x, y = float(c[0]), float(c[1])
    except (TypeError, ValueError, IndexError):
        raise PlanError(f"{where}: bad coordinate {c!r}") from None
    return (x, y)


def _number(props: dict, name: str, where: str, default: float | None = None) -> float:
    v = props.get(name, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
        raise PlanError(f"{where}: {name} must be a positive number, got {v!r}")
    return float(v)


def _viewpoint(props: dict, geom: dict, where: str) -> Viewpoint:
    coords = geom.get("coordinates") or []
    if geom.get("type") != "LineString" or len(coords) != 2:
        raise PlanError(f"{where}: a viewpoint is a LineString from eye to target")
    eye, target = _xy(coords[0], where), _xy(coords[1], where)
    if math.dist(eye, target) < 1.0:
        raise PlanError(f"{where}: the target must be away from the eye")
    return Viewpoint(
        name=str(props.get("name") or ""),
        eye=eye,
        target=target,
        eye_height_m=_number(props, "eye_height_m", where),
        target_height_m=_number(props, "target_height_m", where, DEFAULT_TARGET_HEIGHT_M),
        lens_mm=_number(props, "lens_mm", where),
    )


def _rings(geom: dict, where: str) -> tuple:
    rings = tuple(tuple(_xy(c, where) for c in ring) for ring in geom.get("coordinates") or [])
    if not rings or len(rings[0]) < 4:
        raise PlanError(f"{where}: polygon needs a closed outer ring")
    return rings


def _planting(props: dict, geom: dict, where: str, categories) -> Planting:
    cat = props.get("category")
    if categories is not None and cat not in categories:
        raise PlanError(f"{where}: unknown category {cat!r}; one of {sorted(categories)}")
    habit = props.get("habit")
    if habit is not None and categories is not None:
        try:
            categories[cat].habit(habit)
        except ValueError as e:
            raise PlanError(f"{where}: {e}") from None
    sun = props.get("sun_hours")
    if sun is not None and (isinstance(sun, bool) or not isinstance(sun, (int, float)) or sun < 0):
        raise PlanError(f"{where}: sun_hours must be a number >= 0, got {sun!r}")
    doc = dict(
        habit=habit,
        name=str(props.get("name") or ""),
        species=str(props.get("species") or ""),
        sun_hours=None if sun is None else float(sun),
        reason=str(props.get("reason") or ""),
    )
    kind = geom.get("type")
    if kind == "Point":
        return Planting(cat, "Point", _xy(geom.get("coordinates"), where), **doc)
    if kind == "Polygon":
        return Planting(cat, "Polygon", _rings(geom, where), _number(props, "spacing_m", where), **doc)
    raise PlanError(f"{where}: plantings are Points or Polygons, got {kind!r}")


def _hardscape(props: dict, geom: dict, where: str) -> Hardscape:
    element = props.get("element")
    if element not in HARDSCAPE:
        raise PlanError(f"{where}: hardscape element must be one of {sorted(HARDSCAPE)}, got {element!r}")
    want, required, optional = HARDSCAPE[element]
    if geom.get("type") != want:
        raise PlanError(f"{where}: a {element} is a {want}, got {geom.get('type')!r}")
    if want == "Polygon":
        coords = _rings(geom, where)
    elif want == "Point":
        coords = (_xy(geom.get("coordinates"), where),)
    else:
        coords = tuple(_xy(c, where) for c in geom.get("coordinates") or [])
        if len(coords) < 2:
            raise PlanError(f"{where}: a {element} needs at least two points")
    size = {k: _number(props, k, where) for k in required}
    size.update({k: _number(props, k, where, v) for k, v in optional.items()})
    if "count" in size:
        size["count"] = int(size["count"])
    surface = ""
    if element == "path":
        surface = props.get("surface", "plank")
        if surface not in SURFACES:
            raise PlanError(f"{where}: path surface must be one of {SURFACES}, got {surface!r}")
    elif element == "bench":
        surface = props.get("material", "stone")
        if surface not in BENCH_MATERIALS:
            raise PlanError(f"{where}: bench material must be one of {BENCH_MATERIALS}, got {surface!r}")
    elif element == "boulder" and "rock" in props:
        surface = props["rock"]
        if surface not in ROCKS:
            raise PlanError(f"{where}: boulder rock must be one of {ROCKS}, got {surface!r}")
    return Hardscape(element, want, coords, size, str(props.get("name") or ""), str(props.get("reason") or ""), surface)


def load_plan(path: str | Path = DEFAULT_PLAN, categories=None) -> PlantingPlan:
    """Read and check a plan. ``categories`` (from s2s.plants.load_categories)
    makes unknown category names an error."""
    path = Path(path)
    doc = json.loads(path.read_text())
    plan_crs = _crs_of(doc)
    if plan_crs is None:
        raise PlanError(f"{path}: plan must be in one of {crs_mod.SUPPORTED} (crs.properties.name)")
    plantings, viewpoints, hardscape = [], [], []
    for i, f in enumerate(doc.get("features") or []):
        props = f.get("properties") or {}
        geom = f.get("geometry") or {}
        where = f"{path.name} feature {i}"
        kind = props.get("kind")
        if kind == "viewpoint":
            viewpoints.append(_viewpoint(props, geom, where))
        elif kind == "planting":
            plantings.append(_planting(props, geom, where, categories))
        elif kind == "hardscape":
            hardscape.append(_hardscape(props, geom, where))
        else:
            raise PlanError(f"{where}: kind must be 'planting', 'hardscape' or 'viewpoint', got {kind!r}")
    if not viewpoints:
        raise PlanError(f"{path}: no viewpoint; add the '{CAMERA_NAME}' LineString")
    if viewpoints[0].name != CAMERA_NAME:
        raise PlanError(f"{path}: the first viewpoint must be named '{CAMERA_NAME}', got {viewpoints[0].name!r}")
    seed = doc.get("seed", 0)
    style = doc.get("style", DEFAULT_STYLE)
    if style not in STYLES:
        raise PlanError(f"{path}: style must be one of {STYLES}, got {style!r}")
    return PlantingPlan(tuple(plantings), tuple(viewpoints), int(seed), tuple(hardscape), style, plan_crs)


# --- Is the plan on this site? ---------------------------------------------------

@dataclass(frozen=True)
class ParcelOutline:
    """A parcel polygon read without shapely, for the on-site check in Blender."""

    pin: str
    address: str | None
    polygons: tuple  # each: rings of (x, y) in CRS units, outer ring first
    crs: str = CRS


def load_parcel_outline(path: str | Path) -> ParcelOutline:
    """The first feature of a parcel GeoJSON (s2s.lookup or fetch_data.py)."""
    path = Path(path)
    doc = json.loads(path.read_text())
    parcel_crs = _crs_of(doc)
    if parcel_crs is None:
        raise PlanError(f"{path}: parcel must be in one of {crs_mod.SUPPORTED}")
    feats = doc.get("features") or []
    if not feats:
        raise PlanError(f"{path}: no parcel feature")
    props = feats[0].get("properties") or {}
    geom = feats[0].get("geometry") or {}
    if geom.get("type") == "Polygon":
        polys = [geom["coordinates"]]
    elif geom.get("type") == "MultiPolygon":
        polys = geom["coordinates"]
    else:
        raise PlanError(f"{path}: parcel geometry must be a Polygon or MultiPolygon")
    polygons = tuple(tuple(tuple((float(c[0]), float(c[1])) for c in ring) for ring in poly) for poly in polys)
    return ParcelOutline(str(props.get("PIN", "")), props.get("address"), polygons, parcel_crs)


def count_on_parcel(points: list[PlantPoint], outline: ParcelOutline) -> int:
    """How many of ``points`` stand inside the parcel."""
    return sum(1 for p in points if any(_in_polygon(p.x, p.y, rings) for rings in outline.polygons))


def check_on_site(
    plan: PlantingPlan,
    points: list[PlantPoint],
    bounds: tuple[float, float, float, float],
    plan_path: str | Path,
    outline: ParcelOutline | None = None,
) -> list[str]:
    """Fail (PlanError) rather than build an empty scene when the plan was
    drawn for another site: no plant on the terrain ``bounds`` (west, south,
    east, north, CRS units), the camera eye off the terrain, or, with a parcel,
    no plant on the parcel. Returns warnings for a partial fit."""
    name = Path(plan_path).name
    west, south, east, north = bounds

    def on_terrain(x: float, y: float) -> bool:
        return west <= x <= east and south <= y <= north

    if outline is not None and outline.crs != plan.crs:
        raise PlanError(f"{name}: the plan is in {plan.crs} but the parcel is in {outline.crs}; "
                        "the plan was drawn for another site. Draw a plan for this parcel")
    if plan.plantings and not any(on_terrain(p.x, p.y) for p in points):
        raise PlanError(
            f"{name}: every plant is outside the terrain ({west:.0f}, {south:.0f}) - ({east:.0f}, {north:.0f}) "
            f"{plan.crs}; the plan was drawn for another site. Draw a plan for this parcel"
        )
    if not on_terrain(*plan.camera.eye):
        raise PlanError(f"{name}: the '{plan.camera.name}' eye {plan.camera.eye} is outside the terrain")
    warnings = []
    if outline is not None and plan.plantings:
        on = count_on_parcel(points, outline)
        where = f"parcel {outline.pin}" + (f" ({outline.address})" if outline.address else "")
        if on == 0:
            raise PlanError(
                f"{name}: no plant of {len(points)} stands on {where}; the plan was drawn for another "
                "site. Draw a plan for this parcel or pass the parcel the plan was drawn for"
            )
        if on < len(points):
            warnings.append(f"{name}: {len(points) - on} of {len(points)} plants stand outside {where}")
    return warnings
