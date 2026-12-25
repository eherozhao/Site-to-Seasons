"""Build site.blend: terrain, occluders, planting, hardscape and the human-eye camera.

    blender -b -P s2s/scene.py -- --dem build/terrain/dem.tif --dsm build/terrain/dsm.tif \\
        [--occluders build/terrain/dsm_occluders.tif] [--parcel data/raw/parcel.geojson] \\
        --plan plans/demo.geojson --categories plants/categories.yaml --out build/site.blend

What goes in (the planting plan):

* ``Terrain``: the DEM as a height field, one vertex per 0.5 m cell.
* ``Occluders``: the DSM where it stands more than 2 m above the DEM (trees
  and buildings on and around the parcel, parcel + 30 m).
* ``Context``: with ``--occluders``, the parcel + 300 m surface outside the
  DEM's extent, coarsened to ``--occluder-step`` cells, so the towers that
  shade the site are in view and cast shadows.
* With ``--buildings`` (The neighbourhood files; needs ``--occluders`` and
  ``--dem-occluders``, and ``--streets`` for streets): the neighbourhood is
  drawn as separate things instead (s2s.neighbourhood). ``Buildings`` are
  the footprints extruded to their DSM roof height, with gable roofs on
  houses and window rows; the neighbours' trees join ``Plants`` at their
  LiDAR height and crown, and never grow; ``Context`` becomes the ground
  (street, sidewalk, paving, lawn) and ``Occluders`` keeps only the tall
  LiDAR no footprint or crown explains. The shade pass is unchanged.
* ``Plants``: one point per plant from the plan, instanced by a Geometry
  Nodes tree whose inputs ``growth_years`` and ``season`` are set at render
  time by render_task.py; nothing is baked. The instanced shapes are the
  procedural forms of s2s.forms (branching multi-stem trees with leaf
  cards, grass blade clumps, flower stems and heads, ferns, a groundcover
  carpet), three variants each; a plant's habit picks the form and its
  seasonal looks, so winter grasses are straw and winter trees bare.
* ``Walk``, ``Benches``, ``Railing``: the plan's hardscape (a plank walk,
  steps, a deck, bench blocks and a light railing) as boxes.
* With ``--parcel``, the plan must put at least one plant on that parcel,
  and in any case at least one plant and the camera eye on the terrain;
  otherwise scene.py fails naming the plan and the parcel rather than build
  an empty scene for a site the plan was not drawn for.
* ``persp``: a 35 mm perspective camera 1.6 m above the ground at the plan's
  viewpoint, looking at its target.
* ``Sun`` (soft, a 3 degree disc) and a pale sky fill.

The look follows the plan's style, from the ``look`` section of
plants/styles/<style>.yaml: ``pnw_woodland``, the Seattle and
Vancouver default, is a lush woodland garden with dappled daylight, a cool
sky, saturated moist greens and a light haze; ``meadow`` is the pale, misty
New Perennial look; ``hill_country`` (Austin) is warm, hard light under a
clear sky. Both use Cycles, a sky seen by the camera, mist that
fades the towers, a gentle Kuwahara pass and a soft glow. No ink: Freestyle
is off and there is one view layer.

Coordinates are metres, +X east and +Y north along the site's CRS grid, Z in
metres (NAVD88 or CGVD2013), origin at the centre of the DEM (scene custom properties
``s2s_*`` record the origin and the site's latitude and longitude).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

if __package__ in (None, ""):  # run by Blender as a script: make `s2s` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from s2s import calendar, geo, geotiff  # noqa: E402
from s2s import forms as forms_mod  # noqa: E402
from s2s import neighbourhood as nb  # noqa: E402
from s2s import plan as plan_mod  # noqa: E402
from s2s import plants as plants_mod  # noqa: E402
from s2s import sand3d as sand3d_mod  # noqa: E402
from s2s import scene_math as sm  # noqa: E402
from s2s import styles as styles_mod  # noqa: E402
from s2s.blender_cli import run_script, script_args  # noqa: E402
from s2s.grid import GridMismatch  # noqa: E402

DEFAULT_OCCLUDER_STEP = 2  # 1 m cells for the context ring
DEFAULT_SEASON = "summer"
DEFAULT_YEARS = 10.0
RESOLUTION = (1920, 1080)
DEFAULT_SAMPLES = 64
VIEW_LAYER = "S2S Paint"
CONTEXT_COLLECTION = "S2S Context"
FORMS_COLLECTION = "S2S Plant Forms"
ASSETS = Path(__file__).resolve().parents[1] / "assets" / "plants"
# Tree models (scripts/make_tree_assets.py, Sapling Tree Gen) per form
# variant: airy birches and maples frame the view, vine maples sit in the
# matrix. A model is 1 m across and 1 m tall like every form.
TREE_ASSETS = {
    ("tree", 0): "birch", ("tree", 1): "maple", ("tree", 2): "birch",
    ("small_tree", 0): "vine_maple", ("small_tree", 1): "vine_maple_b", ("small_tree", 2): "vine_maple",
    ("conifer", 0): "douglas_fir", ("conifer", 1): "douglas_fir", ("conifer", 2): "douglas_fir",
}
DROP_PLANTED_SHARE = 0.25  # A parcel footprint this much under the planting is not drawn
PARCEL_CLUTTER_M = 2.5  # with --parcel: occluder faces lower than this inside the parcel are not drawn
KUWAHARA_SIZE = 2  # px at 1920; a light painterly smoothing, not a smear

# Palette (sRGB).
PAVING = ("#d6d0c4", "#cac3b4")  # two paver tones
MORTAR = "#b7ae9e"
PAVER_M = (0.6, 0.3)  # paver length and row height
PIT_RADIUS_M = 1.0  # bed ground round a tree or shrub planted on its own
TOWER_FLATNESS = 0.45  # share of a tower's colour that ignores the light
# The look per planting style (sky, light, haze, grade and the hardscape and
# ground colours) is the ``look`` section of plants/styles/<style>.yaml.


def style_look(style: str) -> dict:
    look = dict(styles_mod.load_style(style).look)
    for k in ("bed_ground", "timber", "bench", "cedar", "flagstone", "gravel", "bark", "limestone"):
        if k in look:
            look[k] = tuple(look[k])
    look["towers"] = tuple(tuple(t) for t in look["towers"])
    return look


LEAF_TRANSLUCENCY = 0.3
# The foliage grade. Dense crowns render darker and more saturated
# than their style colour (the leaves shade each other; Austin's live oak
# #3d5530, HSV 99 deg / 0.44 / 0.33, rendered 89 deg / 0.63 / 0.11), which
# reads as saturated mid-green, not olive. The compositor pulls dark foliage
# pixels (material pass FOLIAGE_PASS_INDEX) back toward the style's
# saturation and hue: fully at value FOLIAGE_DARK_V[0] and below, not at all
# from FOLIAGE_DARK_V[1]; lit leaves and grasses already read near their colour.
FOLIAGE_PASS_INDEX = 7
FOLIAGE_DARK_V = (0.015, 0.06)  # scene-linear value where the correction is full / ends
FOLIAGE_DARK_SAT = 0.75  # saturation multiplier at full correction
FOLIAGE_DARK_VALUE = 1.25  # value multiplier at full correction (a little light back into the crown)
FOLIAGE_HUE_SHIFT = 0.02  # turns toward green at full correction (the render drifts toward yellow)


@dataclass(frozen=True)
class SceneArgs:
    dem: Path
    dsm: Path
    plan: Path
    categories: Path
    out: Path
    occluders: Path | None = None
    occluder_step: int = DEFAULT_OCCLUDER_STEP
    parcel: Path | None = None
    dem_occluders: Path | None = None
    buildings: Path | None = None
    streets: Path | None = None
    sand3d_cache: Path | None = None  # Baked Sand3D models (s2s.sand3d); None: none used


@dataclass
class SceneInputs:
    """Everything scene.py hands to Blender, computed without bpy."""

    frame: sm.SceneFrame
    terrain: tuple[np.ndarray, np.ndarray]
    occluders: tuple[np.ndarray, np.ndarray]
    context: tuple[np.ndarray, np.ndarray] | None
    plants: list[dict]
    camera: dict
    categories: dict
    metadata: dict = field(default_factory=dict)
    ground: np.ndarray | None = None  # sm.GROUND_* per terrain quad
    hardscape: dict = field(default_factory=dict)  # object name -> (verts, quads, rand)
    style: str = plan_mod.DEFAULT_STYLE
    # The neighbourhood files, with --buildings: the neighbourhood as buildings, trees and ground
    buildings: nb.Mesh | None = None
    neighbour_trees: list[dict] = field(default_factory=list)  # instanced with the plants, never grow
    context_ground: np.ndarray | None = None  # sm.GROUND_* per context quad
    # The Sand3D models the plan's species pick (plants/sand3d.yaml),
    # instanced after every form's variants, and the limestone rocks.
    s3d_keys: list = field(default_factory=list)
    s3d_rock_keys: list = field(default_factory=list)
    rocks: list = field(default_factory=list)  # {key, x, y, z, size_m, rotation}
    sand3d_cache: Path | None = None


def parse_args(argv: list[str]) -> SceneArgs:
    ap = argparse.ArgumentParser(prog="scene.py", description="Build site.blend from the DEM, DSM and plan.")
    ap.add_argument("--dem", type=Path, required=True)
    ap.add_argument("--dsm", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--categories", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--occluders", type=Path, default=None, help="dsm_occluders.tif (parcel + 300 m)")
    ap.add_argument("--occluder-step", type=int, default=DEFAULT_OCCLUDER_STEP, help="context cells per mesh cell")
    ap.add_argument("--parcel", type=Path, default=None, help="the site's parcel.geojson; the plan must stand on it")
    ap.add_argument("--dem-occluders", type=Path, default=None, help="dem_occluders.tif (parcel + 300 m)")
    ap.add_argument("--buildings", type=Path, default=None,
                    help="buildings.geojson (s2s.footprints): draw the neighbours as buildings, trees and streets")
    ap.add_argument("--streets", type=Path, default=None, help="streets.geojson (s2s.footprints)")
    ap.add_argument("--sand3d-cache", type=Path, default=None,
                    help="the Sand3D cache (python -m s2s.sand3d fetch, bake); default $S2S_SAND3D_CACHE or ~/.cache/s2s")
    a = ap.parse_args(script_args(argv))
    if a.buildings is not None and (a.occluders is None or a.dem_occluders is None):
        ap.error("--buildings needs --occluders and --dem-occluders")
    return SceneArgs(a.dem, a.dsm, a.plan, a.categories, a.out, a.occluders, a.occluder_step, a.parcel,
                     a.dem_occluders, a.buildings, a.streets, a.sand3d_cache or sand3d_mod.cache_dir())


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _read(path: Path) -> geotiff.Raster:
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path}: no such raster")
    return geotiff.read(path)


def form_slot(form: str, variant: int) -> int:
    """Instance index of a form variant: the order of the form objects in
    FORMS_COLLECTION (Collection Info sorts them by name)."""
    return plants_mod.FORMS.index(form) * plan_mod.VARIANTS + variant


def form_object_name(form: str, variant: int) -> str:
    return f"Form{form_slot(form, variant):02d}_{form}_{variant}"


def s3d_slot(inputs, key: str) -> int:
    """Instance index of a Sand3D model: after every form's variants, in
    ``inputs.s3d_keys`` order (the names sort the same way)."""
    return len(plants_mod.FORMS) * plan_mod.VARIANTS + inputs.s3d_keys.index(key)


def s3d_object_name(inputs, key: str) -> str:
    return f"Form{s3d_slot(inputs, key):02d}_s3d_{key}"


def build_inputs(args: SceneArgs) -> SceneInputs:
    for p in (args.plan, args.categories):
        if not Path(p).is_file():
            raise FileNotFoundError(f"{p}: no such file")
    dem_r, dsm_r = _read(args.dem), _read(args.dsm)
    if dem_r.grid != dsm_r.grid:
        raise GridMismatch(f"{args.dem} and {args.dsm} are not on the same grid")
    dem, dsm, grid = dem_r.masked(), dsm_r.masked(), dem_r.grid
    frame = sm.SceneFrame.centred_on(grid)

    terrain = sm.heightfield(dem, grid, frame)

    context = None
    if args.occluders is not None:
        occ_r = _read(args.occluders)
        grid.offset_in(occ_r.grid)  # raises GridMismatch unless pixel-aligned (D1)
        band, cgrid = sm.reduce_max(occ_r.masked(), occ_r.grid, args.occluder_step)
        context = sm.heightfield(band, cgrid, frame, keep_faces=sm.outside_of(grid, cgrid))

    style = plan_mod.load_plan(args.plan).style  # its habits join the categories
    categories = plants_mod.load_categories(args.categories, style)
    plan = plan_mod.load_plan(args.plan, categories)
    if plan.crs != grid.crs:
        raise GridMismatch(f"{args.plan} is in {plan.crs} but {args.dem} is in {grid.crs}; draw the plan for this site")
    outline = None
    if args.parcel is not None:
        if not Path(args.parcel).is_file():
            raise FileNotFoundError(f"{args.parcel}: no such file")
        outline = plan_mod.load_parcel_outline(args.parcel)
    scattered = plan.scatter()
    # The planting replaces what stands low on the ground where it goes:
    # planters, kerbs and benches the LiDAR saw (under LOW_CLUTTER_M) are left
    # out of the occluder mesh within PLANTED_RADIUS_M of a plant, so they do
    # not show as pale slabs in the beds. The shade pass still sees them.
    planted = sm.near_points(grid, [p.x for p in scattered], [p.y for p in scattered], sm.PLANTED_RADIUS_M)
    clutter = planted & sm.low_faces(dsm, dem)
    if outline is not None:
        # The design replaces everything low on the parcel (review
        # c0ef6568): drop it all, planted or not, under PARCEL_CLUTTER_M.
        clutter |= sm.parcel_faces(grid, outline) & sm.low_faces(dsm, dem, PARCEL_CLUTTER_M)
    occluders = sm.heightfield(dsm, grid, frame, keep_faces=sm.occluder_faces(dsm, dem) & ~clutter)
    for warning in plan_mod.check_on_site(plan, scattered, grid.bounds, args.plan, outline):
        print(f"s2s scene: warning: {warning}", file=sys.stderr, flush=True)
    lib = sand3d_mod.load() if args.sand3d_cache is not None else None
    points = []
    for p in scattered:
        x, y = frame.to_scene(p.x, p.y)
        z = sm.sample(dem, grid, p.x, p.y)
        points.append({
            "category": p.category, "x": x, "y": y, "z": z, "rotation": p.rotation, "vigor": p.vigor,
            "habit": p.habit, "variant": p.variant,
            "s3d": lib.asset_for(p.species, p.variant, args.sand3d_cache) if lib else None,
        })

    beds, pits = [], []
    for p in plan.plantings:
        if p.geometry == "Polygon":
            beds.append([np.array([frame.to_scene(x, y) for x, y in ring]) for ring in p.coordinates])
        else:
            pits.append(frame.to_scene(*p.coordinates))
    ground = sm.ground_faces(*terrain, beds=beds, pits=np.array(pits) if pits else None, pit_radius_m=PIT_RADIUS_M)
    # Every gap in the planting (cells the beds left out because something
    # stood there) is bed ground too, not bare paving.
    ground = np.where(sm.face_lookup(*terrain, frame, grid, planted), sm.GROUND_BED, ground).astype(np.int32)
    # The ground along the walk is bed ground too, so no strip of paving
    # shows between the boards and the planting.
    for h in plan.hardscape:
        if h.element == "path":
            line = np.array([frame.to_scene(x, y) for x, y in h.coordinates])
            along = sm.walk_points(line, 0.3)
            edge = sm.ground_faces(*terrain, beds=[], pits=along, pit_radius_m=h.size["width_m"] / 2 + 0.6)
            ground = np.maximum(ground, edge)
    # A boulder with a rock kind whose Sand3D model is baked is an
    # instanced limestone rock; else it stays the procedural boulder.
    rocks, procedural = [], []
    rng_rock = np.random.default_rng(2027)
    for h in plan.hardscape:
        key = lib.rock_for(h.surface, len(rocks), args.sand3d_cache) if lib and h.element == "boulder" and h.surface else None
        if key is None:
            procedural.append(h)
            continue
        x, y = frame.to_scene(*h.coordinates[0])
        rocks.append({"key": key, "x": x, "y": y, "z": sm.sample(dem, grid, *h.coordinates[0]),
                      "size_m": float(h.size["size_m"]), "rotation": float(rng_rock.uniform(0, 2 * np.pi))})
    hardscape = sm.hardscape_meshes(procedural, ground=lambda x, y: sm.sample(dem, grid, x, y), to_scene=frame.to_scene,
                                    per_m=frame.per_m)

    vp = plan.camera
    ex, ey = frame.to_scene(*vp.eye)
    tx, ty = frame.to_scene(*vp.target)
    camera = {
        "name": vp.name,
        "eye": (ex, ey, sm.sample(dem, grid, *vp.eye) + vp.eye_height_m),
        "target": (tx, ty, sm.sample(dem, grid, *vp.target) + vp.target_height_m),
        "lens_mm": vp.lens_mm,
    }
    lon, lat = geo.to_lonlat(frame.origin_x, frame.origin_y, grid.crs)
    metadata = {
        "s2s_crs": grid.crs,
        "s2s_origin_x": frame.origin_x,
        "s2s_origin_y": frame.origin_y,
        "s2s_lat": lat,
        "s2s_lon": lon,
        "s2s_timezone": dem_r.metadata.get("TIMEZONE") or calendar.TIMEZONE,
        "s2s_dem": str(args.dem),
        "s2s_plan": str(args.plan),
    }
    if outline is not None:
        metadata.update(
            {"s2s_parcel": str(args.parcel), "s2s_pin": outline.pin, "s2s_address": outline.address or ""}
        )
    metadata["s2s_style"] = plan.style
    inputs = SceneInputs(frame, terrain, occluders, context, points, camera, categories, metadata, ground, hardscape,
                         plan.style)
    inputs.rocks = rocks
    inputs.sand3d_cache = args.sand3d_cache
    if args.buildings is not None:
        add_neighbourhood(inputs, args, grid, outline, scattered, vp.eye, lib)
    inputs.s3d_keys = sorted({p["s3d"] for p in inputs.plants + inputs.neighbour_trees if p.get("s3d")})
    inputs.s3d_rock_keys = sorted({r["key"] for r in rocks})
    if inputs.s3d_keys or inputs.s3d_rock_keys:
        inputs.metadata["s2s_sand3d"] = ",".join(inputs.s3d_keys + inputs.s3d_rock_keys)
    return inputs


def _neighbour_asset(lib, style: str, conifer: bool, i: int, broad_species: str, cache) -> str | None:
    """The Sand3D model of the ``i``-th neighbour tree. A style with a
    ``neighbours`` entry in plants/sand3d.yaml cycles its species; else (Unit
    2f) broadleaf trees take the style's first broadleaf canopy species and
    conifers keep the Sapling model."""
    sp = lib.neighbour_species(style, conifer, i)
    if sp is None:
        sp = None if conifer else broad_species
    return lib.asset_for(sp, i % plan_mod.VARIANTS, cache) if sp else None


def _neighbour_habits(style: str, categories: dict) -> tuple[str | None, str]:
    """(broadleaf, conifer) habits of canopy_tree for the neighbours' trees:
    the style's first broadleaf canopy tree (else the category's own
    deciduous tree) and its conifer."""
    canopy = categories["canopy_tree"]
    broad = None
    for habit, _ in styles_mod.load_style(style).canopy.trees:
        if habit and habit in (canopy.habits or {}) and canopy.habit(habit).form == "tree":
            broad = habit
            break
    return broad, "conifer"


def add_neighbourhood(inputs: SceneInputs, args: SceneArgs, grid, outline, scattered, eye, lib=None) -> None:
    """Replace the draped LiDAR round the parcel by footprint
    buildings, LiDAR trees and classed ground (s2s.neighbourhood). The
    occluder mesh keeps only what neither explains."""
    frame = inputs.frame
    occ_r, demo_r = _read(args.occluders), _read(args.dem_occluders)
    if occ_r.grid != demo_r.grid:
        raise GridMismatch(f"{args.occluders} and {args.dem_occluders} are not on the same grid")
    ogrid = occ_r.grid
    grid.offset_in(ogrid)
    dsm_o, dem_o = occ_r.masked(), demo_r.masked()
    if not Path(args.buildings).is_file():
        raise FileNotFoundError(f"{args.buildings}: no such file")
    rings = nb.footprint_rings(nb.load_features(args.buildings))
    streets = []
    if args.streets is not None:
        if not Path(args.streets).is_file():
            raise FileNotFoundError(f"{args.streets}: no such file")
        streets = nb.street_lines(nb.load_features(args.streets))

    px = np.array([p.x for p in scattered], float)
    py = np.array([p.y for p in scattered], float)
    parcel_cells = None
    if outline is not None:
        parcel_cells = np.zeros(ogrid.shape, bool)
        for rings_p in outline.polygons:
            hit = nb.ring_mask(np.asarray(rings_p[0], float), ogrid)
            if hit is not None:
                parcel_cells[hit[0]] |= hit[1]
    # A footprint on the parcel goes when the planting covers a good share
    # of it (the design replaces that building); a plant or two at its edge
    # is the footprint layer and the LiDAR disagreeing by a metre.
    planted = np.zeros(ogrid.shape, bool)
    if len(px):
        c = np.floor((px - ogrid.x0) / ogrid.pixel).astype(np.int64)
        r_ = np.floor((ogrid.y0 - py) / ogrid.pixel).astype(np.int64)
        ok = (c >= 0) & (c < ogrid.width) & (r_ >= 0) & (r_ < ogrid.height)
        planted[r_[ok], c[ok]] = True
        planted = nb.dilate(planted, int(np.ceil(sm.PLANTED_RADIUS_M / ogrid.pixel_m)))
    kept, dropped = [], 0
    for r in rings:
        hit = nb.ring_mask(r, ogrid) if parcel_cells is not None else None
        if hit is not None and parcel_cells[hit[0]][hit[1]].any() and \
                planted[hit[0]][hit[1]].mean() >= DROP_PLANTED_SHARE:
            dropped += 1
            continue
        kept.append(r)
    footprints = nb.label_footprints(rings, ogrid) > 0  # a dropped building is no tree or residual either
    buildings = nb.building_heights(kept, dem_o, dsm_o, ogrid, parcel_cells)

    per = frame.per_m
    keep_out = [(x, y, sm.PLANTED_RADIUS_M) for x, y in zip(px, py)] + [(eye[0], eye[1], 2.0)]
    trees, veg = nb.find_trees(dem_o, dsm_o, footprints, ogrid, keep_out, (frame.origin_x, frame.origin_y))
    left = nb.residual(dem_o, dsm_o, footprints, veg, trees, ogrid)
    near = left[:-1, :-1] | left[:-1, 1:] | left[1:, :-1] | left[1:, 1:]
    inputs.occluders = sm.heightfield(dsm_o, ogrid, frame, keep_faces=near)

    def to_scene(xy):
        xy = np.asarray(xy, float)
        return (xy - [frame.origin_x, frame.origin_y]) * frame.unit_m

    inputs.buildings = nb.building_mesh(buildings, to_scene)

    broad, conifer = _neighbour_habits(inputs.style, inputs.categories)
    # The neighbours' broadleaf trees are the style's first broadleaf
    # canopy tree, so they take its Sand3D model too (none in pnw_woodland yet).
    broad_species = next((sp for h, sp in styles_mod.load_style(inputs.style).canopy.trees if h == broad), "")
    rng = np.random.default_rng(2026)
    for i, t in enumerate(trees):
        x, y = frame.to_scene(t.x, t.y)
        v = int(i % plan_mod.VARIANTS)
        inputs.neighbour_trees.append({
            "category": "canopy_tree", "habit": conifer if t.conifer else broad,
            "variant": v,
            "x": x, "y": y, "z": t.z, "rotation": float(rng.uniform(0, 2 * np.pi)), "vigor": 1.0,
            "h_m": t.height_m, "s_m": t.crown_m,
            "s3d": None if lib is None else _neighbour_asset(lib, inputs.style, t.conifer, i, broad_species,
                                                             args.sand3d_cache),
        })

    classes = nb.ground_classes(ogrid, streets, footprints)
    to_mat = np.array([sm.GROUND_LAWN, sm.GROUND_STREET, sm.GROUND_SIDEWALK, sm.GROUND_PAVING], np.int32)

    def face_classes(verts, faces):
        cen = verts[faces][:, :, :2].mean(axis=1)
        gx, gy = frame.origin_x + cen[:, 0] * per, frame.origin_y + cen[:, 1] * per
        return to_mat[nb.cell_values(gx, gy, ogrid, classes, nb.LAWN)]

    if outline is not None and inputs.ground is not None:
        on = sm.face_lookup(*inputs.terrain, frame, grid, sm.parcel_faces(grid, outline))
        inputs.ground = np.where(on, inputs.ground, face_classes(*inputs.terrain)).astype(np.int32)
    band, cgrid = nb.reduce_mean(dem_o, ogrid, args.occluder_step)
    inputs.context = sm.heightfield(band, cgrid, frame, keep_faces=sm.outside_of(grid, cgrid))
    inputs.context_ground = face_classes(*inputs.context)
    inputs.metadata.update({
        "s2s_buildings": len(buildings), "s2s_buildings_dropped": dropped,
        "s2s_pitched": sum(b.pitched for b in buildings), "s2s_neighbour_trees": len(trees),
        "s2s_conifers": sum(t.conifer for t in trees),
        "s2s_residual_m2": round(float(left.sum()) * ogrid.pixel_m ** 2, 1),
    })




# --- Blender -----------------------------------------------------------------

def _hex(h: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    return tuple(srgb_to_linear(int(h[i : i + 2], 16) / 255) for i in (1, 3, 5)) + (alpha,)


def _mesh_object(bpy, name: str, verts: np.ndarray, faces: np.ndarray, collection):
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    n = len(faces)
    mesh.loops.add(n * 4)
    mesh.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    mesh.polygons.add(n)
    mesh.polygons.foreach_set("loop_start", np.arange(0, 4 * n, 4, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(n, 4, dtype=np.int32))
    mesh.update(calc_edges=True)
    mesh.validate()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def _face_attr(mesh, name: str, values) -> None:
    attr = mesh.attributes.new(name, "FLOAT", "FACE")
    attr.data.foreach_set("value", np.asarray(values, np.float32))


def _nodes(mat):
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    return nt, nt.nodes, nt.links


def _wash_material(bpy, name: str, colors: tuple[str, str], scale: float, flatness: float = 0.0):
    """Two tones of one colour, blotched by noise ``scale`` times per metre.
    ``flatness`` is the share of the colour that is emitted rather than lit,
    which lowers the light-and-shadow contrast (the distant towers)."""
    mat = bpy.data.materials.new(name)
    nt, n, link = _nodes(mat)
    out = n.new("ShaderNodeOutputMaterial")
    bsdf = n.new("ShaderNodeBsdfDiffuse")
    coords = n.new("ShaderNodeTexCoord")
    noise = n.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 3.0
    link.new(coords.outputs["Object"], noise.inputs["Vector"])
    ramp = n.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = _hex(colors[0])
    ramp.color_ramp.elements[1].color = _hex(colors[1])
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[1].position = 0.65
    link.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    link.new(ramp.outputs["Color"], bsdf.inputs["Color"])
    if flatness > 0:
        glow = n.new("ShaderNodeEmission")
        link.new(ramp.outputs["Color"], glow.inputs["Color"])
        mix = n.new("ShaderNodeMixShader")
        mix.inputs["Fac"].default_value = flatness
        link.new(bsdf.outputs["BSDF"], mix.inputs[1])
        link.new(glow.outputs["Emission"], mix.inputs[2])
        link.new(mix.outputs["Shader"], out.inputs["Surface"])
    else:
        link.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _paving_material(bpy):
    """Pavers in two close tones with thin mortar joints, washed by a broad
    noise so the plaza does not read as a tiled floor."""
    mat = bpy.data.materials.new("S2S Paving")
    nt, n, link = _nodes(mat)
    out = n.new("ShaderNodeOutputMaterial")
    bsdf = n.new("ShaderNodeBsdfDiffuse")
    coords = n.new("ShaderNodeTexCoord")
    brick = n.new("ShaderNodeTexBrick")
    brick.offset = 0.5
    brick.inputs["Color1"].default_value = _hex(PAVING[0])
    brick.inputs["Color2"].default_value = _hex(PAVING[1])
    brick.inputs["Mortar"].default_value = _hex(MORTAR)
    brick.inputs["Scale"].default_value = 1.0
    brick.inputs["Mortar Size"].default_value = 0.012
    brick.inputs["Brick Width"].default_value = PAVER_M[0]
    brick.inputs["Row Height"].default_value = PAVER_M[1]
    link.new(coords.outputs["Object"], brick.inputs["Vector"])
    noise = n.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.15
    link.new(coords.outputs["Object"], noise.inputs["Vector"])
    wash = n.new("ShaderNodeMix")
    wash.data_type = "RGBA"
    wash.blend_type = "OVERLAY"
    wash.inputs["Factor"].default_value = 0.25
    link.new(brick.outputs["Color"], wash.inputs[6])
    link.new(noise.outputs["Color"], wash.inputs[7])
    link.new(wash.outputs[2], bsdf.inputs["Color"])
    link.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _board_material(bpy, name: str, colors: tuple[str, str], grain: float):
    """Boards or blocks, each its own tone (face attribute ``s2s_rand``),
    with a fine grain stretched along the object's X."""
    mat = bpy.data.materials.new(name)
    nt, n, link = _nodes(mat)
    out = n.new("ShaderNodeOutputMaterial")
    bsdf = n.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.8
    r = n.new("ShaderNodeAttribute")
    r.attribute_type = "GEOMETRY"
    r.attribute_name = "s2s_rand"
    ramp = n.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = _hex(colors[0])
    ramp.color_ramp.elements[1].color = _hex(colors[1])
    link.new(r.outputs["Fac"], ramp.inputs["Fac"])
    coords = n.new("ShaderNodeTexCoord")
    stretch = n.new("ShaderNodeMapping")
    stretch.inputs["Scale"].default_value = (0.15, 1.0, 1.0)
    link.new(coords.outputs["Object"], stretch.inputs["Vector"])
    noise = n.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 18.0
    link.new(stretch.outputs["Vector"], noise.inputs["Vector"])
    mix = n.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = grain
    link.new(ramp.outputs["Color"], mix.inputs[6])
    link.new(noise.outputs["Color"], mix.inputs[7])
    link.new(mix.outputs[2], bsdf.inputs["Base Color"])
    link.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _add_moss(mat, moss: dict) -> None:
    """Moss on the faces of ``mat`` that look up (world normal z over
    ``above``), broken up by noise; ``colors`` are two moss tones."""
    nt = mat.node_tree
    n, link = nt.nodes, nt.links
    bsdf = next(x for x in n if x.bl_idname == "ShaderNodeBsdfPrincipled")
    stone = bsdf.inputs["Base Color"].links[0].from_socket
    geo = n.new("ShaderNodeNewGeometry")
    sep = n.new("ShaderNodeSeparateXYZ")
    link.new(geo.outputs["Normal"], sep.inputs["Vector"])
    noise = n.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.0
    add = n.new("ShaderNodeMath")
    add.operation = "MULTIPLY_ADD"
    add.inputs[1].default_value = 0.5
    link.new(noise.outputs["Fac"], add.inputs[0])
    link.new(sep.outputs["Z"], add.inputs[2])
    up = n.new("ShaderNodeMapRange")
    up.inputs["From Min"].default_value = float(moss.get("above", 0.55)) + 0.25
    up.inputs["From Max"].default_value = float(moss.get("above", 0.55)) + 0.45
    link.new(add.outputs[0], up.inputs["Value"])
    tones = n.new("ShaderNodeValToRGB")
    tones.color_ramp.elements[0].color = _hex(moss["colors"][0])
    tones.color_ramp.elements[1].color = _hex(moss["colors"][1])
    link.new(noise.outputs["Fac"], tones.inputs["Fac"])
    mix = n.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    link.new(up.outputs["Result"], mix.inputs["Factor"])
    link.new(stone, mix.inputs[6])
    link.new(tones.outputs["Color"], mix.inputs[7])
    link.new(mix.outputs[2], bsdf.inputs["Base Color"])


def _flat_material(bpy, name: str, color: str, roughness: float = 0.6):
    mat = bpy.data.materials.new(name)
    nt, n, link = _nodes(mat)
    out = n.new("ShaderNodeOutputMaterial")
    bsdf = n.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = _hex(color)
    bsdf.inputs["Roughness"].default_value = roughness
    link.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _foliage_material(bpy):
    """Leaves, blades and flowers. The colour is the instance's season look
    (Geometry Nodes instance attributes ``s2s_color`` and ``s2s_accent``,
    picked by the face attribute ``s2s_part``), varied per leaf and per plant
    so the planting reads as many plants, not one green. A leaf shows when
    its ``s2s_rand`` is below the season's leaf cover ``s2s_foliage``, so a
    tree drops whole leaves in fall and is bare in winter."""
    mat = bpy.data.materials.new("S2S Foliage")
    mat.blend_method = "HASHED"
    mat.pass_index = FOLIAGE_PASS_INDEX  # The compositor's foliage grade
    nt, n, link = _nodes(mat)
    out = n.new("ShaderNodeOutputMaterial")

    def attr(name, kind):
        a = n.new("ShaderNodeAttribute")
        a.attribute_type = kind
        a.attribute_name = name
        return a

    def math(op, a, b=None):
        m = n.new("ShaderNodeMath")
        m.operation = op
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                m.inputs[i].default_value = v
            else:
                link.new(v, m.inputs[i])
        return m.outputs[0]

    color, accent = attr("s2s_color", "INSTANCER"), attr("s2s_accent", "INSTANCER")
    cover, tint = attr("s2s_foliage", "INSTANCER"), attr("s2s_tint", "INSTANCER")
    part, rand = attr("s2s_part", "GEOMETRY"), attr("s2s_rand", "GEOMETRY")
    pick = n.new("ShaderNodeMix")
    pick.data_type = "RGBA"
    link.new(part.outputs["Fac"], pick.inputs["Factor"])
    link.new(color.outputs["Color"], pick.inputs[6])
    link.new(accent.outputs["Color"], pick.inputs[7])
    jitter = math("FRACT", math("ADD", math("MULTIPLY", rand.outputs["Fac"], 7.13), tint.outputs["Fac"]))
    hsv = n.new("ShaderNodeHueSaturation")
    link.new(math("ADD", math("MULTIPLY", math("SUBTRACT", jitter, 0.5), 0.05), 0.5), hsv.inputs["Hue"])
    link.new(math("ADD", math("MULTIPLY", jitter, 0.4), 0.78), hsv.inputs["Value"])
    link.new(pick.outputs[2], hsv.inputs["Color"])
    diffuse = n.new("ShaderNodeBsdfDiffuse")
    link.new(hsv.outputs["Color"], diffuse.inputs["Color"])
    through = n.new("ShaderNodeBsdfTranslucent")
    link.new(hsv.outputs["Color"], through.inputs["Color"])
    leaf = n.new("ShaderNodeMixShader")
    leaf.inputs["Fac"].default_value = LEAF_TRANSLUCENCY
    link.new(diffuse.outputs["BSDF"], leaf.inputs[1])
    link.new(through.outputs["BSDF"], leaf.inputs[2])
    clear = n.new("ShaderNodeBsdfTransparent")
    shown = n.new("ShaderNodeMixShader")
    link.new(math("LESS_THAN", rand.outputs["Fac"], cover.outputs["Fac"]), shown.inputs["Fac"])
    link.new(clear.outputs["BSDF"], shown.inputs[1])
    link.new(leaf.outputs["Shader"], shown.inputs[2])
    link.new(shown.outputs["Shader"], out.inputs["Surface"])
    return mat


def _tree_mesh(bpy, key: str):
    """The mesh of assets/plants/<key>.blend (appended, so site.blend carries
    it), or None when the file is missing."""
    return _library_mesh(bpy, ASSETS / f"{key}.blend", f"S2S_tree_{key}")


def _s3d_mesh(bpy, inputs, key: str):
    """The baked Sand3D model of plants/sand3d.yaml (appended into
    site.blend, so rendering needs no cache)."""
    return _library_mesh(bpy, sand3d_mod.baked_path(inputs.sand3d_cache, key), f"S2S_s3d_{key}")


def _library_mesh(bpy, path: Path, name: str):
    if name in bpy.data.meshes:
        return bpy.data.meshes[name]
    if not path.is_file():
        print(f"s2s scene: warning: {path} missing; procedural tree instead", file=sys.stderr, flush=True)
        return None
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        dst.meshes = [m for m in src.meshes if m == name]
    if not dst.meshes:
        raise RuntimeError(f"{path} has no mesh {name}")
    return dst.meshes[0]


def _form_meshes(bpy, collection, foliage, bark):
    """Every form and variant, unit size, base at the origin, named so
    Collection Info's alphabetical order is form_slot(): the tree models of
    TREE_ASSETS, the procedural forms of s2s.forms for the rest."""
    for form in plants_mod.FORMS:
        for v in range(plan_mod.VARIANTS):
            name = form_object_name(form, v)
            key = TREE_ASSETS.get((form, v))
            mesh = _tree_mesh(bpy, key) if key else None
            if mesh is not None:
                if not mesh.materials:
                    mesh.materials.append(foliage)
                    mesh.materials.append(bark)
                obj = bpy.data.objects.new(name, mesh)
                collection.objects.link(obj)
                continue
            f = forms_mod.build(form, v)
            mesh = bpy.data.meshes.new(name)
            mesh.from_pydata(f.verts.tolist(), [], [list(face) for face in f.faces])
            mesh.update()
            mesh.materials.append(foliage)
            mesh.materials.append(bark)
            mesh.polygons.foreach_set("material_index", (f.part == forms_mod.WOOD).astype(np.int32))
            _face_attr(mesh, "s2s_part", (f.part == forms_mod.ACCENT).astype(np.float32))
            _face_attr(mesh, "s2s_rand", f.rand)
            if form == "tree":
                mesh.polygons.foreach_set("use_smooth", (f.part == forms_mod.WOOD).astype(bool))
            obj = bpy.data.objects.new(name, mesh)
            collection.objects.link(obj)


def _s3d_forms(bpy, inputs, collection, foliage, bark):
    """One form object per Sand3D model in ``inputs.s3d_keys``, named
    so Collection Info's order is s3d_slot()."""
    for key in inputs.s3d_keys:
        mesh = _s3d_mesh(bpy, inputs, key)
        if mesh is None:
            raise RuntimeError(f"Sand3D model {key} vanished from the cache during the build")
        if not mesh.materials:
            mesh.materials.append(foliage)
            mesh.materials.append(bark)
        collection.objects.link(bpy.data.objects.new(s3d_object_name(inputs, key), mesh))


def _rocks(bpy, inputs, look, collection):
    """The limestone rocks, linked copies of each baked model (one
    mesh per kind), ``size_m`` across, its own height to width."""
    if not inputs.rocks:
        return
    mat = _board_material(bpy, "S2S Limestone", look.get("limestone", look["flagstone"]), 0.3)
    if look.get("rock_moss"):  # The PNW boulders are dark stone with moss on top
        mat = _board_material(bpy, "S2S Mossy Rock", look.get("rock", look["flagstone"]), 0.3)
        _add_moss(mat, look["rock_moss"])
    for i, r in enumerate(inputs.rocks):
        mesh = _s3d_mesh(bpy, inputs, r["key"])
        if mesh is None:
            raise RuntimeError(f"Sand3D model {r['key']} vanished from the cache during the build")
        if not mesh.materials:
            mesh.materials.append(mat)
        aspect = float(mesh.get("s2s_aspect", 0.6))
        obj = bpy.data.objects.new(f"Rock{i:03d}_{r['key']}", mesh)
        s = r["size_m"]
        obj.scale = (s, s, s * aspect)
        obj.location = (r["x"], r["y"], r["z"] - 0.08 * s * aspect)  # set a little into the ground
        obj.rotation_euler = (0.0, 0.0, r["rotation"])
        collection.objects.link(obj)


def _grit_material(bpy, tex: dict):
    """Decomposed granite (a fine speckle of grit tones) with dark
    leaf-litter drifts, for the beds of a style whose look has ``bed_texture``."""
    mat = bpy.data.materials.new("S2S Grit")
    nt, n, link = _nodes(mat)
    out = n.new("ShaderNodeOutputMaterial")
    bsdf = n.new("ShaderNodeBsdfDiffuse")
    coords = n.new("ShaderNodeTexCoord")
    grit = n.new("ShaderNodeTexVoronoi")
    grit.inputs["Scale"].default_value = float(tex["grit_scale"])
    link.new(coords.outputs["Object"], grit.inputs["Vector"])
    ramp = n.new("ShaderNodeValToRGB")
    cols = tex["grit"]
    els = ramp.color_ramp.elements
    while len(els) < len(cols):
        els.new(0.5)
    for i, c in enumerate(cols):
        els[i].position = i / max(1, len(cols) - 1)
        els[i].color = _hex(c)
    sep = n.new("ShaderNodeSeparateColor")
    link.new(grit.outputs["Color"], sep.inputs["Color"])
    link.new(sep.outputs["Red"], ramp.inputs["Fac"])  # one tone per grain
    litter_noise = n.new("ShaderNodeTexNoise")
    litter_noise.inputs["Scale"].default_value = float(tex["litter_scale"])
    litter_noise.inputs["Detail"].default_value = 4.0
    link.new(coords.outputs["Object"], litter_noise.inputs["Vector"])
    leaf = n.new("ShaderNodeTexVoronoi")
    leaf.inputs["Scale"].default_value = float(tex["grit_scale"]) / 4
    link.new(coords.outputs["Object"], leaf.inputs["Vector"])
    lramp = n.new("ShaderNodeValToRGB")
    lramp.color_ramp.elements[0].color = _hex(tex["litter"][0])
    lramp.color_ramp.elements[1].color = _hex(tex["litter"][1])
    lsep = n.new("ShaderNodeSeparateColor")
    link.new(leaf.outputs["Color"], lsep.inputs["Color"])
    link.new(lsep.outputs["Green"], lramp.inputs["Fac"])
    share = n.new("ShaderNodeMapRange")
    share.inputs["From Min"].default_value = 1.0 - float(tex["litter_share"]) - 0.08
    share.inputs["From Max"].default_value = 1.0 - float(tex["litter_share"]) + 0.08
    link.new(litter_noise.outputs["Fac"], share.inputs["Value"])
    mix = n.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    link.new(share.outputs["Result"], mix.inputs["Factor"])
    link.new(ramp.outputs["Color"], mix.inputs[6])
    link.new(lramp.outputs["Color"], mix.inputs[7])
    link.new(mix.outputs[2], bsdf.inputs["Color"])
    link.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _plants_object(bpy, inputs: SceneInputs, collection):
    """One vertex per plant, carrying everything the node tree needs."""
    cats = inputs.categories
    pts = inputs.plants + inputs.neighbour_trees  # the neighbours' trees have a fixed size (h_m, s_m)
    mesh = bpy.data.meshes.new("Plants")
    mesh.vertices.add(len(pts))
    mesh.vertices.foreach_set("co", np.array([[p["x"], p["y"], p["z"]] for p in pts], np.float32).ravel())

    def put(name, kind, values):
        attr = mesh.attributes.new(name, kind, "POINT")
        key = "color" if kind == "FLOAT_COLOR" else "value"
        attr.data.foreach_set(key, np.asarray(values, np.float32 if kind != "INT" else np.int32).ravel())

    c = [cats[p["category"]] for p in pts]
    h = [k.habit(p.get("habit")) for k, p in zip(c, pts)]
    put("s2s_category", "INT", [k.index for k in c])
    put("s2s_form", "INT", [s3d_slot(inputs, p["s3d"]) if p.get("s3d") else form_slot(hb.form, p.get("variant", 0))
                            for hb, p in zip(h, pts)])
    put("s2s_rot", "FLOAT", [p["rotation"] for p in pts])
    put("s2s_vigor", "FLOAT", [p["vigor"] for p in pts])
    put("s2s_tint", "FLOAT", [(p["rotation"] / (2 * np.pi) * 3.7) % 1.0 for p in pts])
    fixed = ["h_m" in p for p in pts]
    put("s2s_hs", "FLOAT", [1.0 if f else hb.height_scale for hb, f in zip(h, fixed)])
    put("s2s_ss", "FLOAT", [1.0 if f else hb.spread_scale for hb, f in zip(h, fixed)])
    put("s2s_h_mature", "FLOAT", [p.get("h_m", k.mature_height_m) for k, p in zip(c, pts)])
    put("s2s_s_mature", "FLOAT", [p.get("s_m", k.mature_spread_m) for k, p in zip(c, pts)])
    put("s2s_f0", "FLOAT", [1.0 if f else k.planted_fraction for k, f in zip(c, fixed)])  # 1: never grows
    put("s2s_T", "FLOAT", [k.years_to_maturity for k in c])
    put("s2s_k", "FLOAT", [k.curve_exponent for k in c])
    for i, season in enumerate(plants_mod.SEASONS):
        looks = [hb.look(season) for hb in h]
        put(f"s2s_col_{i}", "FLOAT_COLOR", [[srgb_to_linear(v) for v in lk.color] + [1.0] for lk in looks])
        put(f"s2s_acc_{i}", "FLOAT_COLOR", [[srgb_to_linear(v) for v in lk.accent] + [1.0] for lk in looks])
        put(f"s2s_fol_{i}", "FLOAT", [lk.foliage for lk in looks])
        put(f"s2s_hf_{i}", "FLOAT", [lk.height_factor for lk in looks])
    mesh.update()
    obj = bpy.data.objects.new("Plants", mesh)
    collection.objects.link(obj)
    return obj


def _plant_nodes(bpy, forms_collection):
    """Geometry Nodes: points -> instanced plants sized by the growth curve
    at ``growth_years`` and coloured by the look of ``season``."""
    ng = bpy.data.node_groups.new("S2S Plants", "GeometryNodeTree")
    iface = ng.interface
    iface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    years = iface.new_socket("growth_years", in_out="INPUT", socket_type="NodeSocketFloat")
    years.default_value, years.min_value = DEFAULT_YEARS, 0.0
    season = iface.new_socket("season", in_out="INPUT", socket_type="NodeSocketInt")
    season.default_value = plants_mod.SEASONS.index(DEFAULT_SEASON)
    season.min_value, season.max_value = 0, 3
    iface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n, link = ng.nodes, ng.links
    gin = n.new("NodeGroupInput")
    gout = n.new("NodeGroupOutput")

    def attr(name, kind="FLOAT"):
        a = n.new("GeometryNodeInputNamedAttribute")
        a.data_type = kind
        a.inputs["Name"].default_value = name
        return a.outputs["Attribute"]

    def op(operation, a, b=None, value_b=None):
        m = n.new("ShaderNodeMath")
        m.operation = operation
        for i, v in enumerate((a, b if b is not None else value_b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                m.inputs[i].default_value = v
            else:
                link.new(v, m.inputs[i])
        return m.outputs[0]

    def switch(kind, names):
        s = n.new("GeometryNodeIndexSwitch")
        s.data_type = kind
        while len(s.index_switch_items) < len(names):
            s.index_switch_items.new()
        link.new(gin.outputs["season"], s.inputs["Index"])
        for i, name in enumerate(names):
            link.new(attr(name, "FLOAT_COLOR" if kind == "RGBA" else "FLOAT"), s.inputs[i + 1])
        return s.outputs[0]

    # f = f0 + (1 - f0) * min(1, years / T) ** k
    progress = op("MINIMUM", op("DIVIDE", gin.outputs["growth_years"], attr("s2s_T")), value_b=1.0)
    f0 = attr("s2s_f0")
    frac = op("ADD", f0, op("MULTIPLY", op("SUBTRACT", 1.0, f0), op("POWER", progress, attr("s2s_k"))))
    size = op("MULTIPLY", frac, attr("s2s_vigor"))
    height = op("MULTIPLY", op("MULTIPLY", size, attr("s2s_h_mature")), switch("FLOAT", [f"s2s_hf_{i}" for i in range(4)]))
    height = op("MULTIPLY", height, attr("s2s_hs"))
    spread = op("MULTIPLY", op("MULTIPLY", size, attr("s2s_s_mature")), attr("s2s_ss"))
    scale = n.new("ShaderNodeCombineXYZ")
    link.new(spread, scale.inputs["X"])
    link.new(spread, scale.inputs["Y"])
    link.new(height, scale.inputs["Z"])
    euler = n.new("ShaderNodeCombineXYZ")
    link.new(attr("s2s_rot"), euler.inputs["Z"])
    rot = n.new("FunctionNodeEulerToRotation")
    link.new(euler.outputs["Vector"], rot.inputs["Euler"])

    forms = n.new("GeometryNodeCollectionInfo")
    forms.inputs["Collection"].default_value = forms_collection
    forms.inputs["Separate Children"].default_value = True
    forms.inputs["Reset Children"].default_value = True
    inst = n.new("GeometryNodeInstanceOnPoints")
    link.new(gin.outputs["Geometry"], inst.inputs["Points"])
    link.new(forms.outputs["Instances"], inst.inputs["Instance"])
    inst.inputs["Pick Instance"].default_value = True
    link.new(attr("s2s_form", "INT"), inst.inputs["Instance Index"])
    link.new(rot.outputs["Rotation"], inst.inputs["Rotation"])
    link.new(scale.outputs["Vector"], inst.inputs["Scale"])

    geo_out = inst.outputs["Instances"]
    for name, kind, value in (
        ("s2s_color", "FLOAT_COLOR", switch("RGBA", [f"s2s_col_{i}" for i in range(4)])),
        ("s2s_accent", "FLOAT_COLOR", switch("RGBA", [f"s2s_acc_{i}" for i in range(4)])),
        ("s2s_foliage", "FLOAT", switch("FLOAT", [f"s2s_fol_{i}" for i in range(4)])),
        ("s2s_tint", "FLOAT", attr("s2s_tint")),
    ):
        store = n.new("GeometryNodeStoreNamedAttribute")
        store.data_type = kind
        store.domain = "INSTANCE"
        store.inputs["Name"].default_value = name
        link.new(geo_out, store.inputs["Geometry"])
        link.new(value, store.inputs["Value"])
        geo_out = store.outputs["Geometry"]
    link.new(geo_out, gout.inputs["Geometry"])
    return ng


def _sky(bpy, look: dict):
    """The camera sees a pale gradient from SKY_HORIZON to SKY_ZENITH; every
    other ray sees the flat SKY fill, a soft overcast-like light."""
    world = bpy.data.worlds.new("S2S Sky")
    world.use_nodes = True
    nt = world.node_tree
    n, link = nt.nodes, nt.links
    out = n["World Output"]
    fill = n["Background"]
    fill.inputs["Color"].default_value = _hex(look["sky"])
    fill.inputs["Strength"].default_value = look["fill_strength"]
    coords = n.new("ShaderNodeTexCoord")
    xyz = n.new("ShaderNodeSeparateXYZ")
    link.new(coords.outputs["Generated"], xyz.inputs["Vector"])
    ramp = n.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = _hex(look["sky_horizon"])
    ramp.color_ramp.elements[1].color = _hex(look["sky_zenith"])
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[1].position = look["sky_full_at"]
    link.new(xyz.outputs["Z"], ramp.inputs["Fac"])
    seen = n.new("ShaderNodeBackground")
    link.new(ramp.outputs["Color"], seen.inputs["Color"])
    path = n.new("ShaderNodeLightPath")
    mix = n.new("ShaderNodeMixShader")
    link.new(path.outputs["Is Camera Ray"], mix.inputs["Fac"])
    link.new(fill.outputs["Background"], mix.inputs[1])
    link.new(seen.outputs["Background"], mix.inputs[2])
    link.new(mix.outputs["Shader"], out.inputs["Surface"])
    world.mist_settings.start = look["mist_start_m"]
    world.mist_settings.depth = look["mist_depth_m"]
    world.mist_settings.falloff = "QUADRATIC"
    return world


def _painterly(bpy, scene, look: dict):
    """Cycles, one view layer, no Freestyle; the compositor fades distance
    into haze, smooths lightly (Kuwahara), lowers saturation and adds a
    soft glow."""
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = DEFAULT_SAMPLES
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.transparent_max_bounces = 24  # leaf cards: dropped leaves are transparent
    scene.render.resolution_x, scene.render.resolution_y = RESOLUTION
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.use_freestyle = False
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium Low Contrast"
    except TypeError:  # an older colour config
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "None"

    vl = scene.view_layers[0]
    vl.name = VIEW_LAYER
    vl.use_freestyle = False
    vl.use_pass_mist = True
    vl.use_pass_z = True
    vl.use_pass_material_index = True  # The foliage grade

    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()
    new, link = nt.nodes.new, nt.links.new
    rl = new("CompositorNodeRLayers")
    rl.layer = VIEW_LAYER
    # Aerial perspective: surfaces fade toward the haze with the mist pass;
    # the sky (depth beyond 1 km) is left as the world drew it.
    near = new("CompositorNodeMath")
    near.operation = "LESS_THAN"
    near.inputs[1].default_value = 1000.0
    fade = new("CompositorNodeMath")
    fade.operation = "MULTIPLY"
    amount = new("CompositorNodeMath")
    amount.operation = "MULTIPLY"
    amount.inputs[1].default_value = look["mist_max"]
    haze = new("CompositorNodeMixRGB")
    haze.inputs[2].default_value = _hex(look["haze"])
    link(rl.outputs["Depth"], near.inputs[0])
    link(rl.outputs["Mist"], fade.inputs[0])
    link(near.outputs[0], fade.inputs[1])
    link(fade.outputs[0], amount.inputs[0])
    link(amount.outputs[0], haze.inputs["Fac"])
    link(_foliage_grade(nt, rl), haze.inputs[1])
    kuw = new("CompositorNodeKuwahara")
    kuw.variation = "ANISOTROPIC"
    if "Size" in kuw.inputs:
        kuw.inputs["Size"].default_value = KUWAHARA_SIZE
    else:
        kuw.size = KUWAHARA_SIZE
    link(haze.outputs["Image"], kuw.inputs["Image"])
    grade = new("CompositorNodeHueSat")
    grade.inputs["Saturation"].default_value = look["saturation"]
    grade.inputs["Value"].default_value = look["value"]
    link(kuw.outputs["Image"], grade.inputs["Image"])
    blur = new("CompositorNodeBlur")
    blur.filter_type = "GAUSS"
    blur.use_relative = True
    blur.factor_x = blur.factor_y = 1.5  # percent of the image size
    link(grade.outputs["Image"], blur.inputs["Image"])
    glow = new("CompositorNodeMixRGB")
    glow.blend_type = "SCREEN"
    glow.inputs["Fac"].default_value = look["glow"]
    link(grade.outputs["Image"], glow.inputs[1])
    link(blur.outputs["Image"], glow.inputs[2])
    comp = new("CompositorNodeComposite")
    link(glow.outputs["Image"], comp.inputs["Image"])


def _foliage_grade(nt, rl):
    """The render with its dark foliage pixels pulled toward the
    style colours' saturation and hue (FOLIAGE_*); returns the image socket."""
    new, link = nt.nodes.new, nt.links.new
    ids = new("CompositorNodeIDMask")
    ids.index = FOLIAGE_PASS_INDEX
    ids.use_antialiasing = True
    link(rl.outputs["IndexMA"], ids.inputs["ID value"])
    sep = new("CompositorNodeSeparateColor")
    sep.mode = "HSV"
    link(rl.outputs["Image"], sep.inputs["Image"])
    dark = new("CompositorNodeMapRange")
    dark.use_clamp = True
    dark.inputs["From Min"].default_value, dark.inputs["From Max"].default_value = FOLIAGE_DARK_V
    dark.inputs["To Min"].default_value, dark.inputs["To Max"].default_value = 1.0, 0.0
    link(sep.outputs[2], dark.inputs["Value"])
    fac = new("CompositorNodeMath")
    fac.operation = "MULTIPLY"
    link(ids.outputs["Alpha"], fac.inputs[0])
    link(dark.outputs["Value"], fac.inputs[1])
    fix = new("CompositorNodeHueSat")
    fix.inputs["Hue"].default_value = 0.5 + FOLIAGE_HUE_SHIFT
    fix.inputs["Saturation"].default_value = FOLIAGE_DARK_SAT
    fix.inputs["Value"].default_value = FOLIAGE_DARK_VALUE
    link(rl.outputs["Image"], fix.inputs["Image"])
    link(fac.outputs[0], fix.inputs["Fac"])
    return fix.outputs["Image"]


NEIGHBOUR_LOOK = {  # The neighbourhood files defaults; a style's look may set any of these
    "walls": ("#cfc8bb", "#b9b1a5"),
    "roofs": ("#77716b", "#8b8278"),
    "windows": "#6d7883",
    "doors": "#5b4a3c",
    "asphalt": ("#5d5e5f", "#666768"),
    "sidewalk": ("#c4bfb5", "#cdc8be"),
    "lawn": ("#6f8f4e", "#7f9c58"),
}
FLOOR_M = 3.2  # window bands, one a storey
WINDOW_BAND = (0.4, 0.72)  # of each storey, from its floor
WINDOW_EVERY_M = 2.6  # a window and a pier along the wall
WINDOW_WIDTH = 0.55  # share of that the window takes
HOUSE_EAVE_M = 11.0  # up to three storeys: a house or a row house
HOUSE_WINDOW_EVERY_M = 3.4
HOUSE_WINDOW_WIDTH = 0.3  # about 1 m windows
HOUSE_DOOR_EVERY_M = 6.8  # a townhouse front: one door every two window bays
DOOR_WIDTH_M, DOOR_HEIGHT_M = 1.0, 2.1
DOOR_OFFSET_M = 1.9  # puts the door between two windows


def neighbour_look(look: dict) -> dict:
    out = {}
    for k, v in NEIGHBOUR_LOOK.items():
        got = look.get(k, v)
        out[k] = tuple(got) if isinstance(got, (list, tuple)) else got
    return out


def _ground_materials(bpy, look: dict) -> list:
    nl = neighbour_look(look)
    return [
        _wash_material(bpy, "S2S Street", nl["asphalt"], 0.8),
        _wash_material(bpy, "S2S Sidewalk", nl["sidewalk"], 1.5),
        _wash_material(bpy, "S2S Lawn", nl["lawn"], 0.6),
    ]


def _wall_material(bpy, nl: dict):
    """Plain walls in two muted tones (per building, point attribute
    ``s2s_tone``) with a row of darker windows in each storey above the
    ground floor's sill and below the eave (``s2s_h`` and ``s2s_eave``, metres
    above the building's ground)."""
    mat = bpy.data.materials.new("S2S Walls")
    nt, n, link = _nodes(mat)
    out = n.new("ShaderNodeOutputMaterial")
    bsdf = n.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.85

    def attr(name):
        a = n.new("ShaderNodeAttribute")
        a.attribute_type = "GEOMETRY"
        a.attribute_name = name
        return a.outputs["Fac"]

    def math(op, a, b):
        m = n.new("ShaderNodeMath")
        m.operation = op
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                m.inputs[i].default_value = v
            else:
                link.new(v, m.inputs[i])
        return m.outputs[0]

    ramp = n.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = _hex(nl["walls"][0])
    ramp.color_ramp.elements[1].color = _hex(nl["walls"][1])
    link.new(attr("s2s_tone"), ramp.inputs["Fac"])
    h, eave = attr("s2s_h"), attr("s2s_eave")
    storey = n.new("ShaderNodeMath")
    storey.operation = "FRACT"
    link.new(math("DIVIDE", math("SUBTRACT", h, 1.0), FLOOR_M), storey.inputs[0])
    band = math("MULTIPLY", math("GREATER_THAN", storey.outputs[0], WINDOW_BAND[0]),
                math("LESS_THAN", storey.outputs[0], WINDOW_BAND[1]))
    geom = n.new("ShaderNodeNewGeometry")
    xyz = n.new("ShaderNodeSeparateXYZ")
    link.new(geom.outputs["Position"], xyz.inputs["Vector"])
    pane = n.new("ShaderNodeMath")
    pane.operation = "FRACT"
    # Houses (eave under HOUSE_EAVE_M) get house-scale windows: narrower and
    # further apart than an office block's.
    house = math("LESS_THAN", eave, HOUSE_EAVE_M)
    every = math("ADD", WINDOW_EVERY_M, math("MULTIPLY", house, HOUSE_WINDOW_EVERY_M - WINDOW_EVERY_M))
    width = math("ADD", WINDOW_WIDTH, math("MULTIPLY", house, HOUSE_WINDOW_WIDTH - WINDOW_WIDTH))
    link.new(math("DIVIDE", math("ADD", xyz.outputs["X"], xyz.outputs["Y"]), every), pane.inputs[0])
    band = math("MULTIPLY", band, math("LESS_THAN", pane.outputs[0], width))
    band = math("MULTIPLY", band, math("GREATER_THAN", h, 1.0))
    band = math("MULTIPLY", band, math("LESS_THAN", h, math("SUBTRACT", eave, 0.6)))
    mix = n.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    link.new(band, mix.inputs["Factor"])
    link.new(ramp.outputs["Color"], mix.inputs[6])
    mix.inputs[7].default_value = _hex(nl["windows"])
    # Townhouse doors: on a house, a door-high opening every HOUSE_DOOR_EVERY_M
    # along the ground floor, between the windows.
    door_pane = n.new("ShaderNodeMath")
    door_pane.operation = "FRACT"
    link.new(math("DIVIDE", math("ADD", math("ADD", xyz.outputs["X"], xyz.outputs["Y"]), DOOR_OFFSET_M),
                  HOUSE_DOOR_EVERY_M), door_pane.inputs[0])
    door = math("MULTIPLY", house, math("LESS_THAN", door_pane.outputs[0], DOOR_WIDTH_M / HOUSE_DOOR_EVERY_M))
    door = math("MULTIPLY", door, math("LESS_THAN", h, DOOR_HEIGHT_M))
    door = math("MULTIPLY", door, math("GREATER_THAN", h, 0.0))
    with_door = n.new("ShaderNodeMix")
    with_door.data_type = "RGBA"
    link.new(door, with_door.inputs["Factor"])
    link.new(mix.outputs[2], with_door.inputs[6])
    with_door.inputs[7].default_value = _hex(nl["doors"])
    link.new(with_door.outputs[2], bsdf.inputs["Base Color"])
    link.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _poly_object(bpy, name: str, verts, faces, collection):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(v) for v in verts], [], [list(f) for f in faces])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def _buildings_object(bpy, m: nb.Mesh, look: dict, collection):
    """The footprint buildings: walls (material 0) and roofs (material 1)."""
    nl = neighbour_look(look)
    obj = _poly_object(bpy, "Buildings", m.verts, m.faces, collection)
    mesh = obj.data
    if len(mesh.polygons) != len(m.faces) or len(mesh.vertices) != len(m.verts):
        raise RuntimeError(f"buildings: {len(mesh.polygons)} faces of {len(m.faces)}")
    mesh.materials.append(_wall_material(bpy, nl))
    mesh.materials.append(_wash_material(bpy, "S2S Roofs", nl["roofs"], 0.4))
    mesh.polygons.foreach_set("material_index", np.asarray(m.mats, np.int32))
    for name, values in (("s2s_h", m.height), ("s2s_eave", m.eave), ("s2s_tone", m.tone)):
        attr = mesh.attributes.new(name, "FLOAT", "POINT")
        attr.data.foreach_set("value", np.asarray(values, np.float32))
    return obj


def build_scene(inputs: SceneInputs, out: Path) -> None:
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    for k, v in inputs.metadata.items():
        scene[k] = v

    look = style_look(inputs.style)
    site = bpy.data.collections.new("S2S Site")
    scene.collection.children.link(site)
    forms = bpy.data.collections.new(FORMS_COLLECTION)
    scene.collection.children.link(forms)

    terrain = _mesh_object(bpy, "Terrain", *inputs.terrain, site)
    terrain.data.materials.append(_paving_material(bpy))  # sm.GROUND_PAVING
    if "bed_texture" in look:  # Decomposed granite and leaf litter
        terrain.data.materials.append(_grit_material(bpy, look["bed_texture"]))  # sm.GROUND_BED
    else:
        terrain.data.materials.append(_wash_material(bpy, "S2S Mulch", look["bed_ground"], 2.0))  # sm.GROUND_BED
    ground_mats = _ground_materials(bpy, look)
    for m in ground_mats:  # sm.GROUND_STREET, GROUND_SIDEWALK, GROUND_LAWN
        terrain.data.materials.append(m)
    if inputs.ground is not None:
        if len(terrain.data.polygons) != len(inputs.ground):  # mesh.validate() dropped a face
            raise RuntimeError(f"terrain has {len(terrain.data.polygons)} faces, ground has {len(inputs.ground)}")
        terrain.data.polygons.foreach_set("material_index", inputs.ground.astype(np.int32))
    occl = _mesh_object(bpy, "Occluders", *inputs.occluders, site)
    occl.data.materials.append(_wash_material(bpy, "S2S Occluder", look["towers"][0], 0.3, TOWER_FLATNESS))
    context = bpy.data.collections.new(CONTEXT_COLLECTION)
    scene.collection.children.link(context)
    if inputs.context is not None and inputs.context_ground is not None:
        ctx = _mesh_object(bpy, "Context", *inputs.context, context)  # the ground beyond the DEM, classed
        for m in [terrain.data.materials[0], terrain.data.materials[1], *ground_mats]:
            ctx.data.materials.append(m)
        if len(ctx.data.polygons) != len(inputs.context_ground):
            raise RuntimeError(f"context: {len(ctx.data.polygons)} faces, {len(inputs.context_ground)} ground classes")
        ctx.data.polygons.foreach_set("material_index", inputs.context_ground.astype(np.int32))
    elif inputs.context is not None:
        ctx = _mesh_object(bpy, "Context", *inputs.context, context)
        ctx.data.materials.append(_wash_material(bpy, "S2S Context", look["towers"][1], 0.05, TOWER_FLATNESS))
    if inputs.buildings is not None and inputs.buildings.faces:
        _buildings_object(bpy, inputs.buildings, look, context)

    hard_mats = {
        "Walk": _board_material(bpy, "S2S Timber", look["timber"], 0.25),
        "Benches": _board_material(bpy, "S2S Bench", look["bench"], 0.1),
        "Railing": _flat_material(bpy, "S2S Railing", look["railing"], 0.45),
        "Cedar": _board_material(bpy, "S2S Cedar", look["cedar"], 0.3),
        "Stones": _board_material(bpy, "S2S Stone", look["flagstone"], 0.35),
        "Gravel": _wash_material(bpy, "S2S Gravel", look["gravel"], 40.0),
    }
    for name, (verts, quads, rand) in inputs.hardscape.items():
        obj = _mesh_object(bpy, name, verts, quads, site)
        obj.data.materials.append(hard_mats[name])
        if len(obj.data.polygons) != len(rand):  # mesh.validate() dropped a face
            raise RuntimeError(f"{name} has {len(obj.data.polygons)} faces, expected {len(rand)}")
        _face_attr(obj.data, "s2s_rand", rand)

    foliage = _foliage_material(bpy)
    bark = _wash_material(bpy, "S2S Bark", look["bark"], 6.0)
    _form_meshes(bpy, forms, foliage, bark)
    _s3d_forms(bpy, inputs, forms, foliage, bark)
    _rocks(bpy, inputs, look, site)
    plants = _plants_object(bpy, inputs, site)
    mod = plants.modifiers.new("S2S Plants", "NODES")
    mod.node_group = _plant_nodes(bpy, forms)
    scene.view_layers[0].layer_collection.children[forms.name].exclude = True

    cam_data = bpy.data.cameras.new(inputs.camera["name"])
    cam_data.type = "PERSP"
    cam_data.lens = inputs.camera["lens_mm"]
    cam_data.sensor_width = 36.0
    cam_data.clip_start, cam_data.clip_end = 0.1, 3000.0
    cam = bpy.data.objects.new(inputs.camera["name"], cam_data)
    cam.location = inputs.camera["eye"]
    cam.rotation_mode = "XYZ"
    cam.rotation_euler = sm.look_at_euler(inputs.camera["eye"], inputs.camera["target"])
    site.objects.link(cam)
    scene.camera = cam

    sun_data = bpy.data.lights.new("Sun", "SUN")
    sun_data.energy = look["sun_energy"]
    sun_data.angle = np.radians(look["sun_angle_deg"])
    sun = bpy.data.objects.new("Sun", sun_data)
    sun.location = (0.0, 0.0, 200.0)
    sun.rotation_mode = "XYZ"
    sun.rotation_euler = sm.sun_euler(215.0, 45.0)  # render_task.py sets the real one
    site.objects.link(sun)

    scene.world = _sky(bpy, look)
    _painterly(bpy, scene, look)
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)
    print(
        f"s2s scene: {len(inputs.terrain[1])} terrain quads, {len(inputs.occluders[1])} occluder quads, "
        f"{0 if inputs.context is None else len(inputs.context[1])} context quads, "
        f"{len(inputs.plants)} plants, {sum(len(q) for _, q, _ in inputs.hardscape.values())} hardscape quads, "
        f"{inputs.metadata.get('s2s_buildings', 0)} buildings, {len(inputs.neighbour_trees)} neighbour trees "
        f"-> {out}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv if argv is None else argv)
    build_scene(build_inputs(args), args.out)
    return 0


if __name__ == "__main__":
    try:
        import bpy  # noqa: F401
    except ImportError:
        raise SystemExit("run inside Blender: blender -b -P s2s/scene.py -- --dem ... --out site.blend")
    run_script(main)
