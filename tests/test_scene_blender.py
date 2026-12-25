"""Inside Blender: scene.py builds site.blend from the
fixtures, growth_years drives canopy height by the category curve, and
render_task.py writes one PNG.

Opt-in, because the suite must run without Blender (X1). Point S2S_BLENDER at
a Blender 4.2 binary to run it:

    S2S_BLENDER=blender python -m pytest tests/test_scene_blender.py
"""

import importlib.util
import json
import os
import struct
import subprocess
from pathlib import Path

import pytest

from s2s import plants

BLENDER = os.environ.get("S2S_BLENDER")
pytestmark = pytest.mark.skipif(not BLENDER, reason="set S2S_BLENDER to a Blender 4.2 binary")

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures"


def _blender(*args, timeout=300):
    proc = subprocess.run(
        [BLENDER, "-b", "--factory-startup", *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return proc.stdout


@pytest.fixture(scope="module")
def blend(tmp_path_factory):
    out = tmp_path_factory.mktemp("blend") / "site.blend"
    _blender(
        "-P", "s2s/scene.py", "--",
        "--dem", str(FIXTURES / "terrain" / "dem.tif"),
        "--dsm", str(FIXTURES / "terrain" / "dsm.tif"),
        "--occluders", str(FIXTURES / "terrain" / "dsm_occluders.tif"),
        "--plan", str(FIXTURES / "mini_plan.geojson"),
        "--categories", str(plants.DEFAULT_CATEGORIES),
        "--out", str(out),
    )
    assert out.is_file()
    return out


@pytest.fixture(scope="module")
def probe(blend):
    stdout = _blender(str(blend), "-P", "tests/blender_probe.py")
    line = next(ln for ln in stdout.splitlines() if ln.startswith("S2S_PROBE "))
    return json.loads(line[len("S2S_PROBE ") :])


def test_scene_holds_terrain_occluders_plants_camera_and_sun(probe):
    for name in ("Terrain", "Occluders", "Context", "Plants", "persp", "Sun"):
        assert name in probe["objects"], name
    assert probe["scene_camera"] == "persp"


def test_camera_is_human_eye(probe):
    cam = probe["camera"]
    assert cam["type"] == "PERSP"
    assert cam["lens"] == pytest.approx(35)
    assert cam["height_above_ground"] == pytest.approx(1.6, abs=0.01)


def test_geometry_nodes_take_growth_years_and_season(probe):
    assert {"growth_years", "season"} <= set(probe["gn_inputs"])


def test_growth_years_0_to_10_changes_canopy_height_by_the_curve(probe):
    canopy = plants.load_categories(plants.DEFAULT_CATEGORIES)["canopy_tree"]
    h = probe["max_height_by_category"]
    h0, h10 = h["0"]["canopy_tree"], h["10"]["canopy_tree"]
    vigor = probe["canopy_vigor"]
    assert h0 == pytest.approx(canopy.height_m(0) * vigor, rel=0.01)
    assert h10 == pytest.approx(canopy.height_m(10) * vigor, rel=0.01)
    assert h10 > 2 * h0


def test_every_category_is_instanced(probe):
    assert set(probe["max_height_by_category"]["3"]) == set(plants.load_categories(plants.DEFAULT_CATEGORIES))


def test_season_changes_the_look(probe):
    # Grasses are cut back in winter: shorter than in summer at the same age.
    h = probe["perennial_height_by_season"]
    assert h["winter"] < 0.5 * h["summer"]


def test_painterly_render_setup(probe):
    # The planting plan replaces R2.7's ink: Cycles, no Freestyle, haze and a soft grade.
    r = probe["render"]
    assert r["engine"] == "CYCLES"
    assert r["freestyle"] is False
    assert {"CompositorNodeKuwahara", "CompositorNodeHueSat", "CompositorNodeBlur"} <= set(r["compositor_nodes"])
    from s2s import scene

    # The mini plan has no style, so it gets the Seattle default look.
    assert r["sun_angle_deg"] == pytest.approx(scene.style_look("pnw_woodland")["sun_angle_deg"], abs=1e-4)
    assert r["transparent_max_bounces"] >= 16
    # The foliage grade keys on the foliage material's pass index
    assert r["foliage_pass_index"] == scene.FOLIAGE_PASS_INDEX and r["material_index_pass"] is True
    assert r["id_mask_indices"] == [scene.FOLIAGE_PASS_INDEX]


def _png_size(path):
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", head[16:24])


def test_render_task_writes_one_png(blend, tmp_path):
    out = tmp_path / "render"
    # The D6 sun needs s2s.sun from the shade step; without it, aim the sun by hand.
    sun = [] if importlib.util.find_spec("s2s.sun") else ["--sun", "215", "35"]
    _blender(
        str(blend), "-P", "s2s/render_task.py", "--",
        "--season", "fall", "--years", "3", "--out-dir", str(out),
        "--percent", "10", "--samples", "2", *sun,
    )
    files = sorted(p.name for p in out.iterdir())
    assert files == ["render_fall_y3.json", "render_fall_y3.png"]  # The near-wall share beside it
    nw = json.loads((out / "render_fall_y3.json").read_text())
    assert 0.0 <= nw["nearWallShare"] <= 1.0 and nw["nearWallM"] == 8.0
    w, h = _png_size(out / "render_fall_y3.png")
    assert (w, h) == (192, 108)


def test_render_task_writes_a_depth_pass_with_depth(blend, tmp_path):
    # The stylize step's ControlNet reads the Blender depth.
    out = tmp_path / "render"
    sun = [] if importlib.util.find_spec("s2s.sun") else ["--sun", "215", "35"]
    _blender(
        str(blend), "-P", "s2s/render_task.py", "--",
        "--season", "fall", "--years", "3", "--out-dir", str(out),
        "--percent", "10", "--samples", "2", "--depth", *sun,
    )
    files = sorted(p.name for p in out.iterdir())
    assert files == ["depth_fall_y3.png", "render_fall_y3.json", "render_fall_y3.png"]
    assert _png_size(out / "depth_fall_y3.png") == (192, 108)
    # Grey, one channel: PNG colour type 0.
    assert (out / "depth_fall_y3.png").read_bytes()[25] == 0


# --- Render look ----------------------------------------------------

def test_ground_is_paving_with_mulch_beds(probe):
    faces = probe["terrain_material_faces"]
    assert set(faces) == {"S2S Paving", "S2S Mulch"}
    assert faces["S2S Paving"] > 0 and faces["S2S Mulch"] > 0


def test_towers_get_the_tower_wash(probe):
    assert probe["materials"]["Occluders"] == ["S2S Occluder"]
    assert probe["materials"]["Context"] == ["S2S Context"]


def test_sky_and_aerial_perspective(probe):
    assert {"ShaderNodeLightPath", "ShaderNodeValToRGB"} <= set(probe["world_nodes"])
    assert probe["render"]["mist_pass"] is True


def test_one_view_layer_with_everything(probe):
    layers = probe["view_layers"]
    assert len(layers) == 1
    (layer,) = layers.values()
    assert layer["freestyle"] is False
    assert {"Context", "Plants", "Terrain", "Walk", "Stones", "Gravel", "Cedar"} <= set(layer["objects"])


# --- Procedural forms and hardscape ---------------------------------

def test_every_form_variant_is_in_the_forms_collection(probe):
    from s2s import scene
    from s2s.plan import VARIANTS

    assert probe["forms"] == sorted(scene.form_object_name(f, v) for f in plants.FORMS for v in range(VARIANTS))


def test_habits_pick_their_forms(probe):
    # The mini plan has fern, flower and grass beds and trees: each is
    # instanced with its own form.
    used = {name.split("_")[1] for name in probe["instances_by_form"]}
    assert {"tree", "mound", "tuft", "mat", "flower", "fern", "conifer"} <= used


def test_hardscape_objects_and_materials(probe):
    m = probe["materials"]
    assert m["Walk"] == ["S2S Timber"]
    assert m["Benches"] == ["S2S Bench"]
    assert m["Railing"] == ["S2S Railing"]
    assert m["Stones"] == ["S2S Stone"] and m["Gravel"] == ["S2S Gravel"] and m["Cedar"] == ["S2S Cedar"]
    assert m["Form00_tree_0"] == ["S2S Foliage", "S2S Bark"]


def test_trees_are_the_committed_models(probe):
    from s2s import scene

    meshes = probe["tree_meshes"]
    assert len(meshes) == 9  # tree, small_tree and conifer, three variants each
    for obj, (mesh, faces) in meshes.items():
        form, v = obj.split("_", 1)[1].rsplit("_", 1)
        assert mesh == f"S2S_tree_{scene.TREE_ASSETS[(form, int(v))]}", obj
        assert faces > 10000, obj


# --- The neighbourhood files -----------------------------------------------------------------

@pytest.fixture(scope="module")
def hood_probe(tmp_path_factory):
    out = tmp_path_factory.mktemp("hood") / "site.blend"
    _blender(
        "-P", "s2s/scene.py", "--",
        "--dem", str(FIXTURES / "terrain" / "dem.tif"),
        "--dsm", str(FIXTURES / "terrain" / "dsm.tif"),
        "--occluders", str(FIXTURES / "terrain" / "dsm_occluders.tif"),
        "--dem-occluders", str(FIXTURES / "terrain" / "dem_occluders.tif"),
        "--buildings", str(FIXTURES / "context" / "buildings.geojson"),
        "--streets", str(FIXTURES / "context" / "streets.geojson"),
        "--parcel", str(FIXTURES / "mini_parcel.geojson"),
        "--plan", str(FIXTURES / "mini_plan.geojson"),
        "--categories", str(plants.DEFAULT_CATEGORIES),
        "--out", str(out),
    )
    stdout = _blender(str(out), "-P", "tests/blender_probe_hood.py")
    line = next(ln for ln in stdout.splitlines() if ln.startswith("S2S_PROBE "))
    return json.loads(line[len("S2S_PROBE "):])


def test_buildings_have_walls_with_windows_and_roofs(hood_probe):
    assert hood_probe["buildings_faces"] > 0
    assert hood_probe["buildings_materials"] == ["S2S Walls", "S2S Roofs"]
    assert hood_probe["buildings_attributes"] == ["s2s_eave", "s2s_h", "s2s_tone"]


def test_the_ground_beyond_the_parcel_is_classed(hood_probe):
    seen = set(hood_probe["context_materials"] + hood_probe["terrain_materials"])
    assert {"S2S Street", "S2S Sidewalk"} & seen
    assert "S2S Context" not in hood_probe["context_materials"]


def test_the_neighbours_trees_do_not_grow(hood_probe):
    h = hood_probe["heights"]
    assert hood_probe["neighbour_trees"] > 0 and len(h["10"]) > 0
    assert h["0"] == h["10"]
