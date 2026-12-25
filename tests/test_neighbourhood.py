"""The neighbourhood as buildings, trees, residual LiDAR and ground.

Synthetic rasters keep the geometry exact: a 60 m x 60 m metre grid
(EPSG:26910) with flat ground at 10 m, a flat-roofed block, a gable-roofed
house, a tower on a podium, three crowns and a street.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from s2s import neighbourhood as nb
from tests.blender_safe import assert_blender_safe

X0, Y0 = 491000.0, 5458660.0
GRID = nb.Grid(x0=X0, y0=Y0, width=120, height=120, pixel=0.5, crs="EPSG:26910")
GROUND = 10.0


def _xy(mx, my):
    """Metres from the north-west corner (y down) -> CRS."""
    return X0 + mx, Y0 - my


def _rect(mx0, my0, mx1, my1):
    return np.array([_xy(mx0, my1), _xy(mx1, my1), _xy(mx1, my0), _xy(mx0, my0)])  # CCW in CRS


def _cells():
    c = (np.arange(120) + 0.5) * 0.5
    return np.meshgrid(c, c)  # mx, my


BLOCK = _rect(4, 4, 24, 20)  # 320 m2, flat roof at 12 m
HOUSE = _rect(32, 6, 44, 14)  # 96 m2, ridge along x at 8 m, eaves at 5 m
TOWER_FOOT = _rect(4, 30, 28, 54)  # podium 576 m2 at 6 m with a 10 x 10 m tower at 40 m
# (mx, my, height, crown radius, shape): broadleaf crowns are domes, a conifer a cone
TREES = [(40, 32, 12.0, 5.0, "dome"), (52, 44, 8.0, 3.5, "dome"), (40, 50, 20.0, 2.5, "cone")]
HALF_HEIGHT = {"dome": math.sqrt(0.75), "cone": 0.5}  # where each crown falls to half its height


def _rasters():
    mx, my = _cells()
    dem = np.full(GRID.shape, GROUND, np.float32)
    dsm = dem.copy()
    dsm[(mx > 4) & (mx < 24) & (my > 4) & (my < 20)] = GROUND + 12
    house = (mx > 32) & (mx < 44) & (my > 6) & (my < 14)
    dsm[house] = (GROUND + 8 - 3 * np.abs(my - 10) / 4)[house]
    podium = (mx > 4) & (mx < 28) & (my > 30) & (my < 54)
    dsm[podium] = GROUND + 6
    dsm[podium & (mx > 12) & (mx < 22) & (my > 36) & (my < 46)] = GROUND + 40
    rng = np.random.default_rng(1)
    for tx, ty, h, r, shape in TREES:
        d = np.hypot(mx - tx, my - ty)
        rel = np.sqrt(np.clip(1 - (d / r) ** 2, 0, 1)) if shape == "dome" else np.clip(1 - d / r, 0, 1)
        crown = GROUND + h * rel + rng.uniform(-0.6, 0.6, d.shape) * (d < r)
        dsm = np.where(d < r, np.maximum(dsm, crown), dsm)
    return dem, dsm.astype(np.float32)


@pytest.fixture(scope="module")
def site():
    dem, dsm = _rasters()
    rings = [BLOCK, HOUSE, TOWER_FOOT]
    labels = nb.label_footprints(rings, GRID)
    return dem, dsm, rings, labels


def test_runs_in_blenders_python():
    assert_blender_safe("s2s.neighbourhood")


def test_footprints_label_their_cells(site):
    _, _, _, labels = site
    assert (labels == 1).sum() * 0.25 == pytest.approx(320, rel=0.03)
    assert (labels == 2).sum() * 0.25 == pytest.approx(96, rel=0.05)


def test_flat_roofs_take_a_high_percentile_of_the_dsm(site):
    dem, dsm, rings, _ = site
    b = nb.building_heights(rings, dem, dsm, GRID)
    block = b[0]
    assert not block.pitched and not block.tiers
    assert block.ground_m == pytest.approx(GROUND)
    assert block.ridge_m - block.ground_m == pytest.approx(12.0, abs=0.01)
    assert block.base_m < block.ground_m
    assert block.area_m2 == pytest.approx(320, rel=0.01)


def test_small_houses_get_a_gable_from_the_dsm(site):
    dem, dsm, rings, _ = site
    house = nb.building_heights(rings, dem, dsm, GRID)[1]
    assert house.pitched
    assert house.ridge_m - GROUND == pytest.approx(8.0, abs=0.4)
    assert house.eave_m - GROUND == pytest.approx(5.5, abs=0.8)
    mesh = nb.building_mesh([house], lambda xy: np.asarray(xy) - [X0, Y0])
    z = np.array(mesh.verts)[:, 2]
    assert z.max() == pytest.approx(house.ridge_m)
    roof = [f for f, m in zip(mesh.faces, mesh.mats) if m == nb.ROOF]
    # the ridge runs along the house's long (x) axis, at its middle
    v = np.array(mesh.verts)
    top = v[np.isclose(v[:, 2], house.ridge_m)]
    assert np.ptp(top[:, 0]) == pytest.approx(12, abs=0.6) and np.ptp(top[:, 1]) < 0.3
    area = sum(_tri_area(v[list(f)]) for f in roof)
    assert area > 96  # a pitched roof is larger than its footprint


def test_a_tower_on_a_podium_is_two_tiers(site):
    dem, dsm, rings, _ = site
    b = nb.building_heights(rings, dem, dsm, GRID)[2]
    assert not b.pitched and len(b.tiers) == 1
    assert b.ridge_m - GROUND == pytest.approx(6.0, abs=0.01)
    ring, top = b.tiers[0]
    assert top - GROUND == pytest.approx(40.0, abs=0.01)
    assert abs(nb.signed_area(ring)) == pytest.approx(100, rel=0.15)
    assert b.height_m == pytest.approx(40.0, abs=0.01)


def test_demolished_footprints_are_left_out(site):
    dem, _, _, _ = site
    flat = dem.copy()
    assert nb.building_heights([BLOCK], dem, flat, GRID) == []


def test_the_building_mesh_is_closed_and_faces_outward(site):
    dem, dsm, rings, _ = site
    b = nb.building_heights(rings[:1], dem, dsm, GRID)
    mesh = nb.building_mesh(b, lambda xy: np.asarray(xy) - [X0, Y0])
    v = np.array(mesh.verts)
    centre = v[:, :2].mean(axis=0)
    for f, m in zip(mesh.faces, mesh.mats):
        p = v[list(f)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if m == nb.ROOF:
            assert n[2] > 0
        else:
            assert n[:2] @ (p[:, :2].mean(axis=0) - centre) > 0
    assert set(np.round(mesh.eave, 3)) == {12.0}


def _tri_area(p):
    if len(p) == 3:
        return 0.5 * np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]))
    return _tri_area(p[[0, 1, 2]]) + _tri_area(p[[0, 2, 3]])


def test_triangulation_covers_a_concave_ring():
    ring = np.array([(0, 0), (10, 0), (10, 10), (6, 10), (6, 4), (4, 4), (4, 10), (0, 10)], float)  # a U
    tris = nb.triangulate(ring)
    assert len(tris) == len(ring) - 2
    assert sum(abs(nb.signed_area(ring[list(t)])) for t in tris) == pytest.approx(nb.signed_area(ring))


def test_oriented_box_of_a_rotated_rectangle():
    a = math.radians(32)
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    ring = np.array([u * x + v * y for x, y in ((0, 0), (20, 0), (20, 8), (0, 8))])
    _, axis, half_l, half_w = nb.oriented_box(ring)
    assert abs(axis @ u) == pytest.approx(1, abs=1e-6)
    assert (half_l, half_w) == pytest.approx((10, 4))


def test_one_tree_per_crown_sized_by_height_and_crown(site):
    dem, dsm, _, labels = site
    trees, veg = nb.find_trees(dem, dsm, labels > 0, GRID)
    assert len(trees) == len(TREES)
    mx, my = _cells()
    for tx, ty, h, r, shape in TREES:
        h = float(dsm[np.hypot(mx - tx, my - ty) < r].max()) - GROUND  # the crown's highest LiDAR cell
        x, y = _xy(tx, ty)
        t = min(trees, key=lambda t: (t.x - x) ** 2 + (t.y - y) ** 2)
        assert math.hypot(t.x - x, t.y - y) < 1.0
        assert t.height_m == pytest.approx(h, abs=0.01)
        assert t.z == pytest.approx(GROUND)
        assert t.crown_m == pytest.approx(max(nb.MIN_CROWN_M, 2 * r * HALF_HEIGHT[shape]), rel=0.3)
        assert t.conifer == (shape == "cone")


def test_roofs_are_not_trees(site):
    dem, dsm, _, labels = site
    _, veg = nb.find_trees(dem, dsm, labels > 0, GRID)
    assert not (veg & (labels > 0)).any()
    # a roof the footprint layer does not have is smooth, so not a tree either
    _, veg2 = nb.find_trees(dem, dsm, np.zeros(GRID.shape, bool), GRID)
    assert not veg2[labels == 1].any()


def test_trees_keep_out_of_the_planting_and_the_budget(site):
    dem, dsm, _, labels = site
    x, y = _xy(40, 32)
    trees, _ = nb.find_trees(dem, dsm, labels > 0, GRID, keep_out=[(x, y, 1.2)])
    assert len(trees) == len(TREES) - 1
    nearest, _ = nb.find_trees(dem, dsm, labels > 0, GRID, centre=_xy(52, 44), max_trees=1)
    assert len(nearest) == 1 and nearest[0].height_m == pytest.approx(8, abs=0.8)


def test_a_building_the_layer_missed_stays_as_lidar(site):
    dem, dsm, rings, _ = site
    labels = nb.label_footprints(rings[1:], GRID)  # the block is missing from the layer
    trees, veg = nb.find_trees(dem, dsm, labels > 0, GRID)
    left = nb.residual(dem, dsm, labels > 0, veg, trees, GRID)
    mx, my = _cells()
    block = (mx > 4) & (mx < 24) & (my > 4) & (my < 20)
    assert left[block].mean() > 0.9 and not left[~block].any()


def test_ground_has_a_street_its_sidewalks_and_lawn(site):
    _, _, rings, labels = site
    line = np.array([_xy(0, 26), _xy(60, 26)])  # an east-west local street at y = 26 m
    classes = nb.ground_classes(GRID, [("local", line)], labels > 0)
    mx, my = _cells()
    d = np.abs(my - 26)
    assert (classes[d <= 3.9] == nb.STREET).all()
    assert (classes[(d > 4.1) & (d <= 5.9)] == nb.SIDEWALK).all()
    far = (d > 7) & (labels == 0) & ~nb.dilate(labels > 0, 4)
    assert (classes[far] == nb.LAWN).all()
    assert (classes[(labels == 1) | (labels == 2)] == nb.PAVING).all()  # off the street, under the buildings


def test_alleys_have_no_sidewalk():
    line = np.array([_xy(0, 30), _xy(60, 30)])
    classes = nb.ground_classes(GRID, [("alley", line)], np.zeros(GRID.shape, bool))
    _, my = _cells()
    assert (classes[np.abs(my - 30) > 2.6] == nb.LAWN).all()


def test_reads_footprints_and_streets(fixtures):
    rings = nb.footprint_rings(nb.load_features(fixtures / "context" / "buildings.geojson"))
    streets = nb.street_lines(nb.load_features(fixtures / "context" / "streets.geojson"))
    assert rings and all(nb.signed_area(r) > 0 for r in rings)
    assert streets and all(k in nb.STREET_HALF_M for k, _ in streets)


def test_a_two_storey_wing_on_a_three_storey_row_is_a_tier():
    """Row houses (Austin 0219160515's neighbour): a 5 m wing on a 9 m row is
    drawn as two heights, not one 9 m block."""
    mx, my = _cells()
    dem = np.full(GRID.shape, GROUND, np.float32)
    dsm = dem.copy()
    foot = (mx > 4) & (mx < 40) & (my > 4) & (my < 28)
    dsm[foot] = GROUND + 5
    dsm[foot & (mx > 20)] = GROUND + 9
    b = nb.building_heights([_rect(4, 4, 40, 28)], dem, dsm, GRID)[0]
    assert b.ridge_m - GROUND == pytest.approx(5, abs=0.01) and len(b.tiers) == 1
    assert b.tiers[0][1] - GROUND == pytest.approx(9, abs=0.01)
