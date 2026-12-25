"""How true the foliage colours read in a render.

    blender -b site.blend -P scripts/foliage_probe.py -- --out-dir DIR [--season summer --years 10]
        [--samples 16 --percent 50]

Renders the camera's frame three times:

* ``look``: the delivered render (render_task.py's sun, AgX, the compositor's
  haze, Kuwahara and grade);
* ``raw``: the same with the compositor off;
* ``intent``: every foliage pixel as the flat colour the style asks for
  (the instance's season colour or accent, emission, Standard view), every
  other surface held out, so its alpha is the foliage mask.

and writes ``foliage_probe.json``: over the foliage pixels nearer than
``--near-m`` (40 m, short of most haze), the median HSV value and saturation
of each render and of the intent, and their ratios. A ratio of 1 is a colour
that reads true. Local evidence only: not part of the job.
"""

from __future__ import annotations

import argparse
import colorsys
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s2s import render_task  # noqa: E402
from s2s.blender_cli import run_script, script_args  # noqa: E402


def _pixels(path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    a = np.empty(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(a)
    out = a.reshape(img.size[1], img.size[0], 4)
    bpy.data.images.remove(img)
    return out


def _hsv(rgb: np.ndarray) -> np.ndarray:
    return np.array([colorsys.rgb_to_hsv(*p) for p in rgb]) if len(rgb) else np.zeros((0, 3))


def _render(scene, path: Path) -> np.ndarray:
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    return _pixels(path)


def _intent_material(mat) -> None:
    """Foliage -> emission of the picked colour, keeping the dropped leaves clear."""
    nt = mat.node_tree
    pick = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeMix")
    shown = [n for n in nt.nodes if n.bl_idname == "ShaderNodeMixShader"][-1]
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(pick.outputs[2], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], shown.inputs[2])


def _trial(mat, value: float, sat: float, hue: float, trans: float) -> None:
    nt = mat.node_tree
    hsv = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeHueSaturation")
    src = hsv.inputs["Value"].links[0].from_socket
    m = nt.nodes.new("ShaderNodeMath")
    m.operation = "MULTIPLY"
    m.inputs[1].default_value = value
    nt.links.new(src, m.inputs[0])
    nt.links.new(m.outputs[0], hsv.inputs["Value"])
    if sat >= 0:
        hsv.inputs["Saturation"].default_value = sat
    else:  # indirect rays (light already scattered once) see the leaf grey: no colour compounding
        lp = nt.nodes.new("ShaderNodeLightPath")
        gt = nt.nodes.new("ShaderNodeMath")
        gt.operation = "GREATER_THAN"
        gt.inputs[1].default_value = 0.5
        nt.links.new(lp.outputs["Ray Depth"], gt.inputs[0])
        sm = nt.nodes.new("ShaderNodeMath")
        sm.operation = "MULTIPLY_ADD"
        sm.inputs[1].default_value = sat  # 1 - |sat| * indirect
        sm.inputs[2].default_value = 1.0
        nt.links.new(gt.outputs[0], sm.inputs[0])
        nt.links.new(sm.outputs[0], hsv.inputs["Saturation"])
    hsrc = hsv.inputs["Hue"].links[0].from_socket
    h = nt.nodes.new("ShaderNodeMath")
    h.operation = "ADD"
    h.inputs[1].default_value = hue
    nt.links.new(hsrc, h.inputs[0])
    nt.links.new(h.outputs[0], hsv.inputs["Hue"])
    for n in nt.nodes:
        if n.bl_idname == "ShaderNodeMixShader" and n.inputs[1].links and \
                n.inputs[1].links[0].from_node.bl_idname == "ShaderNodeBsdfDiffuse":
            n.inputs["Fac"].default_value = trans


def configure(scene, season: str, years: float, year: int, samples: int, percent: int) -> None:
    """render_task.py's settings: the season and growth year, the D6 sun."""
    from s2s import scene_math as sm

    plants = bpy.data.objects[render_task.PLANTS_OBJECT]
    mod = plants.modifiers[render_task.PLANTS_MODIFIER]
    render_task._set_gn_input(mod, "season", render_task.season_index(season))
    render_task._set_gn_input(mod, "growth_years", float(years))
    plants.update_tag()
    sun = render_task.sun_angles(season, year, scene["s2s_origin_x"], scene["s2s_origin_y"],
                                 scene.get("s2s_crs", "EPSG:2926"), scene.get("s2s_timezone"))
    bpy.data.objects[render_task.SUN_OBJECT].rotation_euler = sm.sun_euler(sun.grid_azimuth, sun.elevation)
    scene.cycles.samples, scene.render.resolution_percentage = samples, percent


def main(argv=None) -> int:
    argv = sys.argv if argv is None else argv
    ap = argparse.ArgumentParser(prog="foliage_probe.py")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--season", default="summer")
    ap.add_argument("--years", type=float, default=10)
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--percent", type=int, default=50)
    ap.add_argument("--near-m", type=float, default=40.0)
    ap.add_argument("--regrade", action="store_true",
                    help="rebuild the material pass and compositor with this checkout's s2s.scene (an old site.blend)")
    ap.add_argument("--try", dest="trial", type=float, nargs=4, default=None, metavar=("VALUE", "SAT", "HUE", "TRANS"),
                    help="experiment: multiply the foliage value and saturation, shift its hue (0-1 turns), set translucency")
    a = ap.parse_args(script_args(argv))
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    configure(scene, a.season, a.years, a.year, a.samples, a.percent)
    if a.regrade:
        from s2s import scene as scene_mod

        bpy.data.materials["S2S Foliage"].pass_index = scene_mod.FOLIAGE_PASS_INDEX
        samples, pct = scene.cycles.samples, scene.render.resolution_percentage
        scene_mod._painterly(bpy, scene, scene_mod.style_look(scene.get("s2s_style", "pnw_woodland")))
        scene.cycles.samples, scene.render.resolution_percentage = samples, pct
    if a.trial:
        _trial(bpy.data.materials["S2S Foliage"], *a.trial)
    look = _render(scene, out / "probe_look.png")
    scene.use_nodes = False
    raw = _render(scene, out / "probe_raw.png")
    # depth: every surface emits its distance (camera ray length) in the red channel
    cam = scene.camera.matrix_world.translation
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure, scene.view_settings.gamma = 0.0, 1.0
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    scene.cycles.samples = 4
    scene.cycles.use_denoising = False
    if scene.world:
        scene.world.use_nodes = True
        bg = scene.world.node_tree.nodes.new("ShaderNodeBackground")
        bg.inputs["Strength"].default_value = 0.0
        wo = next(n for n in scene.world.node_tree.nodes if n.bl_idname == "ShaderNodeOutputWorld")
        scene.world.node_tree.links.new(bg.outputs[0], wo.inputs["Surface"])
    foliage = bpy.data.materials.get("S2S Foliage")
    for m in bpy.data.materials:
        if m is foliage or not m.use_nodes:
            continue
        nt = m.node_tree
        o = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"), None)
        if o is not None:
            h = nt.nodes.new("ShaderNodeHoldout")
            nt.links.new(h.outputs[0], o.inputs["Surface"])
    _intent_material(foliage)
    for o in scene.objects:
        if o.type == "LIGHT":
            o.hide_render = True
    intent = _render(scene, out / "probe_intent.png")
    # distance pass: foliage emits camera distance / 1000
    nt = foliage.node_tree
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    vm = nt.nodes.new("ShaderNodeVectorMath")
    vm.operation = "DISTANCE"
    vm.inputs[1].default_value = tuple(cam)
    nt.links.new(geo.outputs["Position"], vm.inputs[0])
    div = nt.nodes.new("ShaderNodeMath")
    div.operation = "DIVIDE"
    div.inputs[1].default_value = 1000.0
    nt.links.new(vm.outputs["Value"], div.inputs[0])
    em = [n for n in nt.nodes if n.bl_idname == "ShaderNodeEmission"][-1]
    nt.links.new(div.outputs[0], em.inputs["Color"])
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    dist = _render(scene, out / "probe_dist.exr")[..., 0] * 1000.0
    mask = (intent[..., 3] > 0.99) & (dist < a.near_m)
    rec = {"season": a.season, "years": a.years, "near_m": a.near_m, "pixels": int(mask.sum()),
           "share_of_frame": round(float(mask.mean()), 4)}
    # the intent is linear emission through Standard: its PNG is the style's sRGB hex
    hi = _hsv(intent[..., :3][mask][:: max(1, int(mask.sum() / 20000))])
    for name, img in (("look", look), ("raw", raw)):
        h = _hsv(img[..., :3][mask][:: max(1, int(mask.sum() / 20000))])
        rec[name] = {"value": round(float(np.median(h[:, 2])), 3), "saturation": round(float(np.median(h[:, 1])), 3),
                     "value_ratio": round(float(np.median(h[:, 2]) / max(1e-6, np.median(hi[:, 2]))), 3),
                     "saturation_ratio": round(float(np.median(h[:, 1]) / max(1e-6, np.median(hi[:, 1]))), 3)}
    rec["intent"] = {"value": round(float(np.median(hi[:, 2])), 3), "saturation": round(float(np.median(hi[:, 1])), 3)}
    (out / "foliage_probe.json").write_text(json.dumps(rec, indent=1) + "\n")
    print("s2s probe:", json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    run_script(main)
