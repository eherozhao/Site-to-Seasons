"""scene.py's pure half. ``build_inputs`` turns the
rasters, plan and categories into the arrays and numbers scene.py hands to
Blender, so everything but the bpy calls is checked without Blender."""

from pathlib import Path

import numpy as np
import pytest

from s2s import geotiff, plants, scene
from s2s import scene_math as sm
from tests.blender_safe import assert_blender_safe

BLENDER_ARGV = ["blender", "-b", "-P", "s2s/scene.py", "--"]
FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="module")
def args(tmp_path_factory):
    out = tmp_path_factory.mktemp("scene") / "site.blend"
    return scene.parse_args(
        BLENDER_ARGV
        + [
            "--dem", str(FIXTURES / "terrain" / "dem.tif"),
            "--dsm", str(FIXTURES / "terrain" / "dsm.tif"),
            "--occluders", str(FIXTURES / "terrain" / "dsm_occluders.tif"),
            "--plan", str(FIXTURES / "mini_plan.geojson"),
            "--categories", str(plants.DEFAULT_CATEGORIES),
            "--out", str(out),
        ]
    )


@pytest.fixture(scope="module")
def inputs(args):
    return scene.build_inputs(args)


def test_command_line_is_the_spec_interface(args):
    assert args.out.name == "site.blend"
    assert args.dem.name == "dem.tif" and args.dsm.name == "dsm.tif"


def test_occluders_are_optional():
    a = scene.parse_args(BLENDER_ARGV + ["--dem", "d", "--dsm", "s", "--plan", "p", "--categories", "c", "--out", "o"])
    assert a.occluders is None


@pytest.mark.parametrize("missing", ["--dem", "--dsm", "--plan", "--categories", "--out"])
def test_required_arguments(missing):
    argv = {"--dem": "d", "--dsm": "s", "--plan": "p", "--categories": "c", "--out": "o"}
    argv.pop(missing)
    with pytest.raises(SystemExit):
        scene.parse_args(BLENDER_ARGV + [v for kv in argv.items() for v in kv])


def test_terrain_mesh_is_the_dem(inputs, fixtures):
    dem = geotiff.read(fixtures / "terrain" / "dem.tif")
    verts, faces = inputs.terrain
    assert len(verts) == dem.array.size
    assert len(faces) == (dem.grid.width - 1) * (dem.grid.height - 1)
    assert verts[:, 2].min() == pytest.approx(float(dem.array.min()))
    # Centred on the DEM grid, in metres.
    half_w = (dem.grid.width - 1) * 0.5 / 2
    assert verts[:, 0].min() == pytest.approx(-half_w, abs=1e-3)


def test_occluders_come_from_the_dsm_where_it_stands_above_ground(inputs):
    verts, faces = inputs.occluders
    assert len(faces) > 0
    assert verts[:, 2].max() > inputs.terrain[0][:, 2].max() + 2


def test_context_ring_comes_from_the_occluder_dsm_outside_the_dem(inputs, fixtures):
    verts, faces = inputs.context
    occ = geotiff.read(fixtures / "terrain" / "dsm_occluders.tif")
    assert len(faces) > 0
    span = verts[:, 0].max() - verts[:, 0].min()
    assert span > 0.8 * occ.grid.width * occ.grid.pixel_m
    # Nothing in the ring lies wholly inside the DEM's extent.
    tv = inputs.terrain[0]
    inner = (verts[:, 0] > tv[:, 0].min() + 1) & (verts[:, 0] < tv[:, 0].max() - 1)
    inner &= (verts[:, 1] > tv[:, 1].min() + 1) & (verts[:, 1] < tv[:, 1].max() - 1)
    assert not inner[faces].all(axis=1).any()


def test_no_context_ring_without_the_occluder_raster(args):
    import dataclasses

    i = scene.build_inputs(dataclasses.replace(args, occluders=None))
    assert i.context is None


def test_plants_stand_on_the_terrain(inputs, fixtures):
    dem = geotiff.read(fixtures / "terrain" / "dem.tif")
    pts = inputs.plants
    assert {p["category"] for p in pts} == set(inputs.categories)
    for p in pts[:20]:
        gx, gy = inputs.frame.to_grid(p["x"], p["y"])
        assert p["z"] == pytest.approx(sm.sample(dem.array, dem.grid, gx, gy), abs=1e-4)


def test_camera_is_1_6_m_above_the_ground_at_the_eye(inputs, fixtures):
    dem = geotiff.read(fixtures / "terrain" / "dem.tif")
    cam = inputs.camera
    gx, gy = inputs.frame.to_grid(cam["eye"][0], cam["eye"][1])
    assert cam["eye"][2] == pytest.approx(sm.sample(dem.array, dem.grid, gx, gy) + 1.6, abs=1e-4)
    assert cam["lens_mm"] == 35
    assert cam["name"] == "persp"


def test_scene_records_where_it_is_for_the_sun(inputs):
    # render_task.py aims the sun from these, inside Blender, without pyproj.
    meta = inputs.metadata
    assert meta["s2s_crs"] == "EPSG:2926"
    assert meta["s2s_lat"] == pytest.approx(47.616, abs=0.01)
    assert meta["s2s_lon"] == pytest.approx(-122.34, abs=0.01)
    x, y = meta["s2s_origin_x"], meta["s2s_origin_y"]
    assert inputs.frame.to_scene(x, y) == pytest.approx((0, 0))


def test_missing_input_files_are_reported_by_name(args, tmp_path):
    import dataclasses

    with pytest.raises(FileNotFoundError, match="nope.tif"):
        scene.build_inputs(dataclasses.replace(args, dem=tmp_path / "nope.tif"))


def test_runs_in_blenders_python():
    assert_blender_safe("s2s.scene")


# --- Ground materials ---------------------------------------

def test_terrain_quads_carry_paving_or_bed(inputs):
    idx = inputs.ground
    assert idx.shape == (len(inputs.terrain[1]),)
    assert set(idx.tolist()) == {sm.GROUND_PAVING, sm.GROUND_BED}


def test_bed_quads_lie_under_the_bed_plants(inputs):
    # Every plant scattered in a bed stands on a bed quad.
    verts, faces = inputs.terrain
    c = verts[faces][:, :, :2].mean(axis=1)
    bed_c = c[inputs.ground == sm.GROUND_BED]
    for p in [q for q in inputs.plants if q["category"] in ("perennial", "groundcover")][:30]:
        assert np.hypot(bed_c[:, 0] - p["x"], bed_c[:, 1] - p["y"]).min() < 0.5


def test_towers_are_a_light_low_contrast_wash():
    from s2s.plan import STYLES

    for style, look in ((st, scene.style_look(st)) for st in STYLES):
        for pair in look["towers"]:
            a, b = (np.array([int(h[i : i + 2], 16) for i in (1, 3, 5)]) for h in pair)
            assert a.mean() > 160 and b.mean() > 160, style  # light
            assert np.abs(a - b).max() <= 12, style  # low contrast
            if style == "pnw_woodland":
                assert a[2] > a[0]  # cool
    assert 0 < scene.TOWER_FLATNESS < 1


# --- Forms, habits and hardscape in the scene inputs -------------------

def test_plants_carry_habit_and_variant(inputs):
    from s2s.plan import VARIANTS

    assert all("habit" in p and 0 <= p["variant"] < VARIANTS for p in inputs.plants)


def test_form_slots_follow_the_collection_order():
    from s2s.plan import VARIANTS

    names = [scene.form_object_name(f, v) for f in plants.FORMS for v in range(VARIANTS)]
    assert sorted(names) == names  # Collection Info sorts by name
    assert [scene.form_slot(f, v) for f in plants.FORMS for v in range(VARIANTS)] == list(range(len(names)))


def test_hardscape_reaches_the_scene(inputs):
    assert set(inputs.hardscape) == {"Walk", "Benches", "Railing", "Stones", "Gravel", "Cedar"}
    verts, quads, rand = inputs.hardscape["Walk"]
    assert len(quads) > 6 * 50 and len(rand) == len(quads)
    # The walk lies on the terrain: its lowest board within a few cm of the DEM.
    tz = inputs.terrain[0][:, 2]
    assert tz.min() - 0.05 < verts[:, 2].min() < tz.max()


def test_the_look_follows_the_style_and_is_not_inked():
    from s2s.plan import DEFAULT_STYLE, STYLES

    assert not hasattr(scene, "INK_LAYER")
    assert set(STYLES) == {"pnw_woodland", "meadow", "hill_country"}
    wood, meadow = scene.style_look("pnw_woodland"), scene.style_look("meadow")
    assert DEFAULT_STYLE == "pnw_woodland"
    # Woodland: lush, not foggy: saturated greens, a light haze that starts
    # further off, crisper sun for dappled light.
    assert wood["saturation"] > 1 > meadow["saturation"]
    assert wood["mist_max"] < 0.5 < meadow["mist_max"]
    assert wood["mist_start_m"] > meadow["mist_start_m"]
    assert wood["sun_angle_deg"] < meadow["sun_angle_deg"]
    for look in (wood, meadow):
        r, g, b = (int(look["sky_zenith"][i : i + 2], 16) for i in (1, 3, 5))
        assert b > r  # a cool sky


def test_scene_carries_the_plan_style(inputs):
    assert inputs.style == "pnw_woodland" and inputs.metadata["s2s_style"] == "pnw_woodland"


def test_low_clutter_in_the_planting_is_not_drawn(inputs, fixtures):
    # Pale slabs: planters, kerbs and benches the LiDAR saw,
    # under LOW_CLUTTER_M, are left out of the occluder mesh round the
    # plants, taller occluders there stay, and the ground there is bed ground.
    dem = geotiff.read(fixtures / "terrain" / "dem.tif")
    dsm = geotiff.read(fixtures / "terrain" / "dsm.tif")
    g = dem.grid
    gx = [inputs.frame.to_grid(p["x"], p["y"]) for p in inputs.plants]
    planted = sm.near_points(g, [x for x, _ in gx], [y for _, y in gx], sm.PLANTED_RADIUS_M)
    low = sm.low_faces(dsm.array, dem.array)
    occ = sm.occluder_faces(dsm.array, dem.array)
    assert (planted & low & occ).any()  # the fixture has clutter in the planting
    assert (planted & occ & ~low).any()  # and taller things there too
    kept = sm.face_lookup(*inputs.occluders, inputs.frame, g, planted & low)
    assert not kept.any()
    kept_tall = sm.face_lookup(*inputs.occluders, inputs.frame, g, planted & occ & ~low)
    assert kept_tall.sum() >= 0.9 * (planted & occ & ~low).sum()
    bed = sm.face_lookup(*inputs.terrain, inputs.frame, g, planted)
    assert (inputs.ground[bed] == sm.GROUND_BED).all()


def test_the_shade_pass_still_sees_the_clutter():
    # Only the render mesh drops it: the shade pass reads dsm_occluders.tif whole.
    import inspect

    from s2s import shade

    src = inspect.getsource(shade)
    assert "low_faces" not in src and "near_points" not in src


def test_the_walk_edges_are_bed_ground(inputs):
    # No strip of bare paving between the walk and the planting.
    verts, faces = inputs.terrain
    c = verts[faces][:, :2].mean(axis=1)
    from s2s.plan import load_plan

    path = next(h for h in load_plan(FIXTURES / "mini_plan.geojson").hardscape if h.element == "path")
    line = np.array([inputs.frame.to_scene(x, y) for x, y in path.coordinates])
    for x, y in sm.walk_points(line, 0.5):
        near = np.hypot(c[:, 0] - x, c[:, 1] - y) < path.size["width_m"] / 2 + 0.3
        assert near.any() and (inputs.ground[near] == sm.GROUND_BED).all(), (x, y)


# --- The planting plan scope change: tree models ---------------------------------------------

import hashlib  # noqa: E402

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "plants"


def test_tree_assets_are_few_and_small():
    files = sorted(ASSETS.glob("*.blend"))
    assert 1 <= len(files) <= 5
    for f in files:
        assert f.stat().st_size < 20e6, f.name


def test_every_tree_variant_has_a_committed_model():
    from s2s.plan import VARIANTS

    for form in ("tree", "small_tree"):
        for v in range(VARIANTS):
            key = scene.TREE_ASSETS[(form, v)]
            assert (ASSETS / f"{key}.blend").is_file(), (form, v, key)
    assert set(scene.TREE_ASSETS.values()) == {f.stem for f in ASSETS.glob("*.blend")}


def test_canopy_and_understory_use_different_models(inputs):
    cats = inputs.categories
    assert cats["canopy_tree"].form == "tree" and cats["understory_tree"].form == "small_tree"
    canopy = {scene.TREE_ASSETS[("tree", v)] for v in range(3)}
    under = {scene.TREE_ASSETS[("small_tree", v)] for v in range(3)}
    assert not canopy & under


def test_tree_assets_are_recorded_with_source_licence_and_checksum():
    readme = (Path(__file__).resolve().parents[1] / "data" / "README.md").read_text()
    for f in sorted(ASSETS.glob("*.blend")):
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        assert f"{digest}  assets/plants/{f.name}" in readme, f.name
    for needle in ("extensions.blender.org/add-ons/sapling-tree-gen", "GPL-2.0-or-later", "Sapling Tree Gen 0.3.6"):
        assert needle in readme, needle


def test_no_low_occluder_face_inside_the_parcel(args, fixtures):
    # Reviewer c0ef6568: with --parcel, no occluder face less than
    # PARCEL_CLUTTER_M above the DEM inside the parcel reaches the render mesh;
    # taller structures stay. The shade rasters never use scene.py.
    import dataclasses

    i = scene.build_inputs(dataclasses.replace(args, parcel=fixtures / "mini_parcel.geojson"))
    dem = geotiff.read(fixtures / "terrain" / "dem.tif")
    dsm = geotiff.read(fixtures / "terrain" / "dsm.tif")
    g = dem.grid
    inside = sm.parcel_faces(g, scene.plan_mod.load_parcel_outline(fixtures / "mini_parcel.geojson"))
    low = sm.low_faces(dsm.array, dem.array, scene.PARCEL_CLUTTER_M)
    occ = sm.occluder_faces(dsm.array, dem.array)
    assert (inside & low & occ).any(), "the fixture should have low clutter in the parcel"
    assert not sm.face_lookup(*i.occluders, i.frame, g, inside & low).any()
    tall = inside & occ & ~sm.low_faces(dsm.array, dem.array, sm.LOW_CLUTTER_M)  # 3 m and up: real structures
    if tall.any():
        assert sm.face_lookup(*i.occluders, i.frame, g, tall).sum() == tall.sum()
    # Outside the parcel the clutter is untouched.
    outside_low = ~inside & low & occ
    without = scene.build_inputs(dataclasses.replace(args, plan=args.plan))
    assert sm.face_lookup(*i.occluders, i.frame, g, outside_low).sum() >= \
        sm.face_lookup(*without.occluders, without.frame, g, outside_low).sum()


def test_every_tree_model_has_its_own_licence_line():
    readme = (Path(__file__).resolve().parents[1] / "data" / "README.md").read_text()
    for f in sorted(ASSETS.glob("*.blend")):
        row = next((ln for ln in readme.splitlines() if ln.startswith(f"| `{f.name}` |")), None)
        assert row, f.name
        assert "Sapling Tree Gen 0.3.6" in row and "GPL-2.0-or-later" in row and "own work" in row, f.name


def test_no_credentials_in_the_repo():
    import re
    import subprocess

    repo = Path(__file__).resolve().parents[1]
    files = subprocess.run(["git", "ls-files"], cwd=repo, capture_output=True, text=True).stdout.split()
    # A key with a value: an access key ID, or a secret/token/api key name
    # followed by a quoted or bare value of 16+ key characters.
    pat = re.compile(r"(AKIA[0-9A-Z]{16}|(secret_access_key|blenderkit_?api_?key|api_?key|session_token)"
                     r"\s*[:=]\s*['\"]?[A-Za-z0-9/+]{16,})", re.I)
    for name in files:
        p = repo / name
        if p.suffix in (".blend", ".tif", ".laz", ".png") or not p.is_file():
            continue
        assert not pat.search(p.read_text(errors="ignore")), name


# --- The real neighbourhood ------------------------------------------

@pytest.fixture(scope="module")
def hood(args):
    import dataclasses

    return scene.build_inputs(dataclasses.replace(
        args, parcel=FIXTURES / "mini_parcel.geojson",
        dem_occluders=FIXTURES / "terrain" / "dem_occluders.tif",
        buildings=FIXTURES / "context" / "buildings.geojson",
        streets=FIXTURES / "context" / "streets.geojson"))


def test_buildings_need_the_occluder_rasters():
    base = BLENDER_ARGV + ["--dem", "d", "--dsm", "s", "--plan", "p", "--categories", "c", "--out", "o"]
    with pytest.raises(SystemExit):
        scene.parse_args(base + ["--buildings", "b.geojson", "--occluders", "o.tif"])
    more = ["--buildings", "b", "--streets", "st", "--occluders", "o", "--dem-occluders", "g"]
    a = scene.parse_args(base + more)
    assert (a.buildings.name, a.streets.name, a.dem_occluders.name) == ("b", "st", "g")


def test_footprints_become_buildings_at_the_dsm_roof_height(hood):
    from s2s import neighbourhood as nb

    occ = geotiff.read(FIXTURES / "terrain" / "dsm_occluders.tif")
    ground = geotiff.read(FIXTURES / "terrain" / "dem_occluders.tif")
    rings = nb.footprint_rings(nb.load_features(FIXTURES / "context" / "buildings.geojson"))
    built = nb.building_heights(rings, ground.masked(), occ.masked(), occ.grid)
    assert hood.metadata["s2s_buildings"] == len(built) >= 1
    v = np.array(hood.buildings.verts)
    tops = [b.height_m + b.ground_m for b in built]
    assert v[:, 2].max() == pytest.approx(max(tops), abs=1e-3)
    for b in built:  # the roof: a high percentile of the DSM in the footprint, or the tiers of it
        hit = nb.ring_mask(b.ring, occ.grid)
        s = occ.masked()[hit[0]][hit[1]]
        assert np.nanmin(s) - 0.01 <= b.height_m + b.ground_m <= np.nanmax(s) + 0.01


def test_the_draped_lidar_mesh_keeps_only_what_no_footprint_or_crown_explains(inputs, hood):
    assert len(hood.occluders[1]) < len(inputs.occluders[1]) / 2


def test_neighbour_trees_have_a_fixed_size_and_stay_out_of_the_planting(hood):
    trees = hood.neighbour_trees
    assert trees and hood.metadata["s2s_neighbour_trees"] == len(trees)
    for t in trees:
        assert t["h_m"] >= 3.0 and t["s_m"] >= 2.0 and t["category"] == "canopy_tree"
        d = min(np.hypot(t["x"] - p["x"], t["y"] - p["y"]) for p in hood.plants)
        assert d >= sm.PLANTED_RADIUS_M - 0.3


def test_the_ground_outside_the_parcel_is_street_sidewalk_lawn_or_paving(inputs, hood, fixtures):
    g = geotiff.read(fixtures / "terrain" / "dem.tif").grid
    outline = scene.plan_mod.load_parcel_outline(fixtures / "mini_parcel.geojson")
    inside = sm.face_lookup(*hood.terrain, hood.frame, g, sm.parcel_faces(g, outline))
    outdoor = {sm.GROUND_STREET, sm.GROUND_SIDEWALK, sm.GROUND_LAWN, sm.GROUND_PAVING}
    assert set(np.unique(hood.ground[~inside])) <= outdoor
    assert sm.GROUND_STREET in set(np.unique(hood.ground)) | set(np.unique(hood.context_ground))
    np.testing.assert_array_equal(hood.ground[inside], inputs.ground[inside])  # the parcel's beds and paving
    assert len(hood.context_ground) == len(hood.context[1])
    assert set(np.unique(hood.context_ground)) <= outdoor


def test_the_context_ring_is_the_ground_not_the_surface(hood, fixtures):
    ground = geotiff.read(fixtures / "terrain" / "dem_occluders.tif").masked()
    z = hood.context[0][:, 2]
    assert z.max() <= np.nanmax(ground) + 1e-3


def test_every_style_has_the_neighbourhood_look():
    from s2s import styles

    for name in styles.names():
        nl = scene.neighbour_look(styles.load_style(name).look)
        assert set(nl) == set(scene.NEIGHBOUR_LOOK)
        assert all(len(nl[k]) == 2 for k in ("walls", "roofs", "lawn", "asphalt", "sidewalk"))
        assert nl["doors"].startswith("#") and nl["windows"].startswith("#")


def test_houses_and_towers_get_different_windows():
    # Up to three storeys: separate ~1 m windows, wider spaced, and doors; towers keep the office grid.
    assert scene.HOUSE_EAVE_M == pytest.approx(11.0)
    assert scene.HOUSE_WINDOW_EVERY_M > scene.WINDOW_EVERY_M
    assert scene.HOUSE_WINDOW_EVERY_M * scene.HOUSE_WINDOW_WIDTH == pytest.approx(1.0, abs=0.1)
    assert scene.HOUSE_WINDOW_WIDTH < 0.5 and scene.DOOR_HEIGHT_M < scene.FLOOR_M
