"""Pure geometry behind scene.py: grid -> metres, height-field meshes,
occluder masks, camera and sun orientation. No Blender needed."""

import math

import numpy as np
import pytest

from s2s import geotiff
from s2s import scene_math as sm
from s2s.grid import FT_PER_M, PIXEL_FT, Grid
from tests.blender_safe import assert_blender_safe


def _rot(euler):
    """XYZ Euler (Blender's default order) as a 3x3 matrix."""
    x, y, z = euler
    rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


GRID = Grid(x0=1000 * PIXEL_FT, y0=2000 * PIXEL_FT, width=4, height=3)


def test_frame_is_centred_on_the_grid_and_in_metres():
    f = sm.SceneFrame.centred_on(GRID)
    west, south, east, north = GRID.bounds
    assert f.to_scene((west + east) / 2, (south + north) / 2) == pytest.approx((0.0, 0.0))
    assert f.to_scene(east, north) == pytest.approx((1.0, 0.75))  # 4 x 3 px of 0.5 m
    x, y = f.to_scene(west + 10 * FT_PER_M, north)
    assert x - f.to_scene(west, north)[0] == pytest.approx(10.0)
    assert f.to_grid(*f.to_scene(west + 3.0, south + 7.0)) == pytest.approx((west + 3.0, south + 7.0))


def test_heightfield_has_a_vertex_per_cell_and_a_quad_per_2x2():
    band = np.arange(12, dtype=np.float32).reshape(3, 4)
    f = sm.SceneFrame.centred_on(GRID)
    verts, faces = sm.heightfield(band, GRID, f)
    assert verts.shape == (12, 3)
    assert faces.shape == (6, 4)
    # Vertex of cell (row 0, col 0) at the cell centre, north-west, z = value.
    assert verts[0] == pytest.approx((-0.75, 0.5, 0.0))
    assert verts[11] == pytest.approx((0.75, -0.5, 11.0))
    # Counter-clockwise seen from above, so normals point up.
    a, b, c = verts[faces[0][:3]]
    assert np.cross(b - a, c - a)[2] > 0


def test_heightfield_drops_masked_faces_and_their_orphan_vertices():
    band = np.zeros((3, 4), np.float32)
    keep = np.zeros((2, 3), bool)
    keep[0, 0] = True
    verts, faces = sm.heightfield(band, GRID, sm.SceneFrame.centred_on(GRID), keep_faces=keep)
    assert faces.shape == (1, 4)
    assert verts.shape == (4, 3)
    assert faces.max() == 3


def test_nodata_cells_drop_their_faces():
    band = np.zeros((3, 4), np.float32)
    band[1, 1] = np.nan
    _, faces = sm.heightfield(band, GRID, sm.SceneFrame.centred_on(GRID))
    assert faces.shape == (2, 4)  # 4 of the 6 quads touch cell (1, 1)


def test_occluder_faces_are_where_the_surface_stands_2_m_above_ground():
    dem = np.zeros((3, 4), np.float32)
    dsm = dem.copy()
    dsm[0, 0] = 5.0
    keep = sm.occluder_faces(dsm, dem, threshold_m=2.0)
    assert keep.shape == (2, 3)
    assert keep.tolist() == [[True, False, False], [False, False, False]]


def test_occluders_from_fixture_rasters_cover_the_tall_cells(fixtures):
    dem = geotiff.read(fixtures / "terrain" / "dem.tif")
    dsm = geotiff.read(fixtures / "terrain" / "dsm.tif")
    keep = sm.occluder_faces(dsm.array, dem.array)
    tall = (dsm.array - dem.array) > 2.0
    assert keep.any() and not keep.all()
    assert keep.sum() >= tall[:-1, :-1].sum() * 0.9


def test_context_ring_keeps_only_faces_outside_the_inner_grid():
    outer = Grid(x0=0.0, y0=20 * PIXEL_FT, width=20, height=20)
    inner = Grid(x0=5 * PIXEL_FT, y0=15 * PIXEL_FT, width=10, height=10)
    keep = sm.outside_of(inner, outer)
    assert keep.shape == (19, 19)
    assert not keep[8, 8]
    assert keep[0, 0] and keep[18, 18]
    # The ring runs up to the inner mesh's edge so the two meet without a gap.
    assert keep[4, 8] and not keep[5, 8]


def test_reduce_max_keeps_peaks_and_the_grid_stays_aligned():
    band = np.zeros((6, 8), np.float32)
    band[1, 5] = 9.0
    small, g = sm.reduce_max(band, GRID.__class__(x0=0.0, y0=6 * PIXEL_FT, width=8, height=6), 2)
    assert small.shape == (3, 4)
    assert small[0, 2] == 9.0
    assert g.pixel == pytest.approx(2 * PIXEL_FT)
    assert g.bounds == pytest.approx((0.0, 0.0, 8 * PIXEL_FT, 6 * PIXEL_FT))


def test_sample_is_bilinear_between_cell_centres():
    band = np.array([[0, 10], [20, 30]], np.float32)
    g = Grid(x0=0.0, y0=2 * PIXEL_FT, width=2, height=2)
    cx, cy = g.center(0, 0)
    assert sm.sample(band, g, cx, cy) == pytest.approx(0.0)
    assert sm.sample(band, g, g.x0 + g.pixel, g.y0 - g.pixel) == pytest.approx(15.0)
    assert sm.sample(band, g, g.x0, g.y0) == pytest.approx(0.0)  # clamped at the edge


@pytest.mark.parametrize("eye,target", [((0, 0, 1.6), (10, 0, 1.6)), ((1, 2, 3), (-4, 7, 1)), ((0, 0, 0), (0, -5, 0))])
def test_camera_looks_at_the_target_with_up_up(eye, target):
    m = _rot(sm.look_at_euler(eye, target))
    view = m @ np.array([0, 0, -1.0])
    d = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    assert view == pytest.approx(d, abs=1e-9)
    up = m @ np.array([0, 1.0, 0])
    assert up[2] > 0  # no roll: the image's up is the world's up
    right = m @ np.array([1.0, 0, 0])
    assert right[2] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("az,el", [(180, 30), (90, 10), (225, 60), (0, 5)])
def test_sun_lamp_shines_from_its_azimuth_and_elevation(az, el):
    m = _rot(sm.sun_euler(az, el))
    toward_sun = m @ np.array([0, 0, 1.0])  # a sun lamp shines along its local -Z
    a, e = math.radians(az), math.radians(el)
    assert toward_sun == pytest.approx((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)), abs=1e-9)


def test_runs_in_blenders_python():
    assert_blender_safe("s2s.scene_math")


# --- ground: paving and planting beds ------------------------------

def _flat(n=10):
    """An n x n metre flat terrain on 0.5 m cells, scene frame centred."""
    g = Grid(x0=0.0, y0=2 * n * PIXEL_FT, width=2 * n, height=2 * n)
    f = sm.SceneFrame.centred_on(g)
    return sm.heightfield(np.zeros((2 * n, 2 * n), np.float32), g, f)


def _centres(verts, faces):
    return verts[faces][:, :, :2].mean(axis=1)


def test_ground_faces_marks_quads_inside_a_bed():
    verts, faces = _flat()
    # Quad centres sit on a 0.5 m lattice through 0; keep bed edges off it.
    bed = [np.array([[-2.1, -2.1], [2.1, -2.1], [2.1, 0.9], [-2.1, 0.9], [-2.1, -2.1]])]
    idx = sm.ground_faces(verts, faces, beds=[bed])
    assert idx.shape == (len(faces),) and idx.dtype == np.int32
    c = _centres(verts, faces)
    inside = (np.abs(c[:, 0]) < 2.1) & (c[:, 1] > -2.1) & (c[:, 1] < 0.9)
    assert (idx[inside] == sm.GROUND_BED).all()
    assert (idx[~inside] == sm.GROUND_PAVING).all()
    assert inside.sum() == 9 * 6  # x -2..2, y -2..0.5 at 0.5 m


def test_ground_faces_leaves_a_bed_hole_paved():
    verts, faces = _flat()
    outer = np.array([[-4.1, -4.1], [4.1, -4.1], [4.1, 4.1], [-4.1, 4.1], [-4.1, -4.1]])
    hole = np.array([[-1.1, -1.1], [1.1, -1.1], [1.1, 1.1], [-1.1, 1.1], [-1.1, -1.1]])
    idx = sm.ground_faces(verts, faces, beds=[[outer, hole]])
    c = _centres(verts, faces)
    in_hole = (np.abs(c[:, 0]) < 1.1) & (np.abs(c[:, 1]) < 1.1)
    assert (idx[in_hole] == sm.GROUND_PAVING).all()
    assert idx.sum() == 17 * 17 - 5 * 5


def test_ground_faces_cuts_a_pit_round_each_tree():
    verts, faces = _flat()
    idx = sm.ground_faces(verts, faces, beds=[], pits=np.array([[3.0, -3.0]]), pit_radius_m=1.0)
    c = _centres(verts, faces)
    near = np.hypot(c[:, 0] - 3, c[:, 1] + 3) < 1.0
    assert near.sum() > 8
    assert (idx[near] == sm.GROUND_BED).all() and (idx[~near] == sm.GROUND_PAVING).all()


def test_ground_faces_with_nothing_is_all_paving():
    verts, faces = _flat(3)
    assert (sm.ground_faces(verts, faces, beds=[]) == sm.GROUND_PAVING).all()
