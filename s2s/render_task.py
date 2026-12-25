"""Render one image of site.blend: one season, one growth stage.

    blender -b site.blend -P s2s/render_task.py -- --season fall --years 3 [--out-dir output/render]

Sets the Geometry Nodes inputs ``season`` and ``growth_years`` on the plants,
aims the sun at 14:00 local time (the scene's ``s2s_timezone``) on the season date of ``--year``
(decision D6; s2s.calendar and s2s.sun), and writes
``<out-dir>/render_<season>_y<years>.png``. ``--sun AZ EL`` aims the sun by
hand instead (grid azimuth and elevation in degrees), for previews.
``--depth`` also writes ``depth_<season>_y<years>.png``: an 8-bit
grey depth map from the Z pass, white at DEPTH_NEAR_M, black at DEPTH_FAR_M
and beyond (the sky), on a log scale; the stylize step's ControlNet reads it.

Every render also writes ``render_<season>_y<years>.json`` with
its **near-wall share**: of a NEAR_WALL_GRID sample of the camera's rays, the
share that meets a building or the leftover LiDAR surface (WALL_OBJECTS)
within NEAR_WALL_M horizontally (s2s.render_check reads it). Casting the rays
takes well under a second. ``--near-wall-only`` writes just that file, with
no render (to measure old scenes).

The argument handling and the sun are plain Python; bpy is imported only in
``main``.
"""

from __future__ import annotations

import argparse
import datetime
import math
import sys
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):  # run by Blender as a script: make `s2s` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from s2s import geo  # noqa: E402
from s2s.blender_cli import run_script, script_args  # noqa: E402
from s2s.plants import SEASONS  # noqa: E402

PLANTS_OBJECT = "Plants"
PLANTS_MODIFIER = "S2S Plants"
SUN_OBJECT = "Sun"
DEFAULT_OUT_DIR = Path("output/render")
DEPTH_NEAR_M = 1.5  # white: about a metre in front of the 1.6 m eye
DEPTH_FAR_M = 400.0  # black: the far buildings and the sky
NEAR_WALL_M = 8.0  # s2s.viewpoint.NEAR_WALL_M
NEAR_WALL_GRID = (48, 27)  # camera rays across x up
WALL_OBJECTS = ("Buildings", "Occluders")  # scene.py's footprint buildings and leftover LiDAR surface


@dataclass(frozen=True)
class SunAngles:
    grid_azimuth: float  # degrees clockwise from grid north (scene +Y)
    elevation: float  # degrees above the horizon


def _years(text: str) -> int:
    v = int(text)
    if v < 0:
        raise argparse.ArgumentTypeError("growth years must be >= 0")
    return v


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse the arguments after Blender's ``--`` (or after argv[0])."""
    rest = script_args(argv)
    ap = argparse.ArgumentParser(prog="render_task.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--season", required=True, choices=SEASONS)
    ap.add_argument("--years", required=True, type=_years, help="growth years since planting")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--year", type=int, default=datetime.date.today().year, help="calendar year of the season date")
    ap.add_argument("--samples", type=int, default=None, help="Cycles samples (default: the scene's)")
    ap.add_argument("--percent", type=int, default=None, help="resolution percentage (default: the scene's)")
    ap.add_argument("--sun", type=float, nargs=2, metavar=("AZ", "EL"), default=None, help="aim the sun by hand")
    ap.add_argument("--depth", action="store_true", help="also write depth_<season>_y<years>.png")
    ap.add_argument("--near-wall-only", action="store_true",
                    help="write render_<season>_y<years>.json (the near-wall share) and do not render")
    a = ap.parse_args(rest)
    if a.sun is not None:
        a.sun = (a.sun[0], a.sun[1])
    return a


def output_path(out_dir: Path, season: str, years: int) -> Path:
    return Path(out_dir) / f"render_{season}_y{years}.png"


def depth_path(out_dir: Path, season: str, years: int) -> Path:
    return Path(out_dir) / f"depth_{season}_y{years}.png"


def near_wall_path(out_dir: Path, season: str, years: int) -> Path:
    return Path(out_dir) / f"render_{season}_y{years}.json"


def near_wall_share(bpy, scene, near_m: float = NEAR_WALL_M, grid=NEAR_WALL_GRID) -> float:
    """The share of the camera's frame (a ``grid`` of rays) that meets a
    WALL_OBJECTS surface within ``near_m`` horizontally of the camera."""
    from mathutils import Vector

    cam = scene.camera
    dg = bpy.context.evaluated_depsgraph_get()
    tr, br, bl, tl = [cam.matrix_world @ v for v in cam.data.view_frame(scene=scene)]
    origin = cam.matrix_world.translation.copy()
    nx, ny = grid
    hits = 0
    for j in range(ny):
        fy = (j + 0.5) / ny
        left, right = tl.lerp(bl, fy), tr.lerp(br, fy)
        for i in range(nx):
            p = left.lerp(right, (i + 0.5) / nx)
            d = (p - origin).normalized()
            ok, loc, _, _, obj, _ = scene.ray_cast(dg, origin, d, distance=near_m * 4)
            if ok and obj is not None and obj.name in WALL_OBJECTS and \
                    Vector((loc.x - origin.x, loc.y - origin.y)).length <= near_m:
                hits += 1
    return hits / (nx * ny)


def depth_value(d: float) -> float:
    """The grey value (0-1) of a pixel ``d`` metres from the camera: the same
    sum the compositor branch in ``_add_depth_output`` does."""
    v = 1.0 - math.log(max(d, 1e-6) / DEPTH_NEAR_M) / math.log(DEPTH_FAR_M / DEPTH_NEAR_M)
    return min(1.0, max(0.0, v))


def _add_depth_output(bpy, scene, out_dir: Path, stem: str):
    """Add a File Output node that writes the log depth map; returns it.
    The node appends the frame number, so the caller renames the file."""
    nt = scene.node_tree
    rl = next(n for n in nt.nodes if n.bl_idname == "CompositorNodeRLayers")
    new, link = nt.nodes.new, nt.links.new

    def math_node(op, b=None, clamp=False):
        n = new("CompositorNodeMath")
        n.operation = op
        n.use_clamp = clamp
        if b is not None:
            n.inputs[1].default_value = b
        return n

    scaled = math_node("DIVIDE", DEPTH_NEAR_M)
    log = math_node("LOGARITHM", math.e)
    norm = math_node("DIVIDE", math.log(DEPTH_FAR_M / DEPTH_NEAR_M))
    inv = math_node("SUBTRACT", clamp=True)
    inv.inputs[0].default_value = 1.0
    link(rl.outputs["Depth"], scaled.inputs[0])
    link(scaled.outputs[0], log.inputs[0])
    link(log.outputs[0], norm.inputs[0])
    link(norm.outputs[0], inv.inputs[1])
    fo = new("CompositorNodeOutputFile")
    fo.base_path = str(out_dir)
    fo.format.file_format = "PNG"
    fo.format.color_mode = "BW"
    fo.format.color_depth = "8"
    try:  # write the values, not a view transform of them
        fo.format.color_management = "OVERRIDE"
        fo.format.view_settings.view_transform = "Raw"
        fo.format.view_settings.look = "None"
    except (AttributeError, TypeError):
        pass
    fo.file_slots[0].path = stem + "_"
    link(inv.outputs[0], fo.inputs[0])
    return fo


def season_index(season: str) -> int:
    """The value of the Geometry Nodes ``season`` input."""
    return SEASONS.index(season)


def sun_angles(
    season: str, year: int, x: float, y: float, crs: str = "EPSG:2926", tz: str | None = None
) -> SunAngles:
    """The D6 render sun: 14:00 local (time zone ``tz``) on the season date,
    seen from (x, y) in ``crs``."""
    from s2s import calendar, sun  # The shade step

    lon, lat = geo.to_lonlat(x, y, crs)
    p = sun.sun_position(calendar.render_sun_time(season, year, tz), lat, lon)
    return SunAngles(geo.grid_azimuth(p.azimuth, x, y, crs), p.elevation)


def _set_gn_input(mod, name: str, value) -> None:
    for item in mod.node_group.interface.items_tree:
        if getattr(item, "in_out", None) == "INPUT" and item.name == name:
            mod[item.identifier] = value
            return
    raise KeyError(f"{mod.node_group.name} has no input {name!r}")


def main(argv: list[str] | None = None) -> int:
    import bpy

    from s2s import scene_math as sm

    a = parse_args(sys.argv if argv is None else argv)
    scene = bpy.context.scene
    plants = bpy.data.objects[PLANTS_OBJECT]
    mod = plants.modifiers[PLANTS_MODIFIER]
    _set_gn_input(mod, "season", season_index(a.season))
    _set_gn_input(mod, "growth_years", float(a.years))
    plants.update_tag()

    if a.sun is not None:
        sun = SunAngles(*a.sun)
    else:
        sun = sun_angles(a.season, a.year, scene["s2s_origin_x"], scene["s2s_origin_y"],
                         scene.get("s2s_crs", "EPSG:2926"), scene.get("s2s_timezone"))
    if sun.elevation <= 0:
        raise SystemExit(f"sun is below the horizon ({sun.elevation:.1f} deg)")
    bpy.data.objects[SUN_OBJECT].rotation_euler = sm.sun_euler(sun.grid_azimuth, sun.elevation)

    if a.samples is not None:
        scene.cycles.samples = a.samples
    if a.percent is not None:
        scene.render.resolution_percentage = a.percent
    out = output_path(a.out_dir, a.season, a.years).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    import json

    nws = near_wall_share(bpy, scene)
    near_wall_path(out.parent, a.season, a.years).write_text(json.dumps(
        {"nearWallShare": round(nws, 4), "nearWallM": NEAR_WALL_M, "rays": NEAR_WALL_GRID[0] * NEAR_WALL_GRID[1],
         "camera": scene.camera.name}) + "\n")
    print(f"s2s render: near-wall share {nws:.3f}", flush=True)
    if a.near_wall_only:
        return 0
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(out)
    depth = None
    if a.depth:
        depth = depth_path(a.out_dir, a.season, a.years).resolve()
        _add_depth_output(bpy, scene, depth.parent, depth.stem)
    print(
        f"s2s render: season={a.season} years={a.years} sun az={sun.grid_azimuth:.1f} el={sun.elevation:.1f} -> {out}",
        flush=True,
    )
    bpy.ops.render.render(write_still=True)
    if not out.is_file():
        raise SystemExit(f"render did not write {out}")
    if depth is not None:
        written = sorted(depth.parent.glob(depth.stem + "_[0-9]*.png"))
        if not written:
            raise SystemExit(f"render did not write {depth}")
        written[-1].replace(depth)
        for extra in written[:-1]:
            extra.unlink()
    return 0


if __name__ == "__main__":
    try:
        import bpy  # noqa: F401
    except ImportError:
        raise SystemExit("run inside Blender: blender -b site.blend -P s2s/render_task.py -- --season X --years Y")
    run_script(main)

