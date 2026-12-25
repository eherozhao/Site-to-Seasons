"""one 0.5 m lattice in EPSG:2926 shared by every raster."""

import math

import pytest

from s2s.grid import CRS, FT_PER_M, PIXEL_FT, PIXEL_M, Grid, GridMismatch


def test_crs_and_pixel_size():
    # EPSG:2926 is NAD83(HARN) / Washington North in US survey feet.
    assert CRS == "EPSG:2926"
    assert PIXEL_M == 0.5
    assert FT_PER_M == pytest.approx(3937 / 1200)
    assert PIXEL_FT == pytest.approx(1.6404166667, abs=1e-9)


def test_covering_contains_bounds_and_snaps_to_the_lattice():
    b = (1268881.83, 228174.90, 1269087.86, 228376.00)
    g = Grid.covering(b)
    west, south, east, north = g.bounds
    assert west <= b[0] and south <= b[1] and east >= b[2] and north >= b[3]
    # No more than one pixel of slack on any side.
    assert b[0] - west < PIXEL_FT and east - b[2] < PIXEL_FT
    assert b[1] - south < PIXEL_FT and north - b[3] < PIXEL_FT
    # Corners sit on integer multiples of the pixel size.
    for v in (west, north):
        assert v / PIXEL_FT == pytest.approx(round(v / PIXEL_FT), abs=1e-6)
    assert g.pixel == PIXEL_FT
    assert g.pixel_m == pytest.approx(0.5)


def test_grids_built_from_nested_bounds_are_pixel_aligned():
    inner = Grid.covering((1268900.0, 228200.0, 1269000.0, 228300.0))
    outer = Grid.covering((1267900.0, 227200.0, 1270000.0, 229300.0))
    col, row = inner.offset_in(outer)
    assert isinstance(col, int) and isinstance(row, int)
    assert col > 0 and row > 0
    assert col + inner.width <= outer.width
    assert row + inner.height <= outer.height
    # The inner grid's corner is the outer grid's pixel corner at (col, row).
    assert outer.x0 + col * outer.pixel == pytest.approx(inner.x0, abs=1e-6)
    assert outer.y0 - row * outer.pixel == pytest.approx(inner.y0, abs=1e-6)


def test_offset_in_rejects_a_shifted_grid():
    a = Grid.covering((1268900.0, 228200.0, 1269000.0, 228300.0))
    shifted = Grid(x0=a.x0 + a.pixel / 3, y0=a.y0, width=a.width, height=a.height)
    with pytest.raises(GridMismatch):
        shifted.offset_in(a)


def test_window_slices_the_outer_grid_onto_the_inner_one():
    import numpy as np

    inner = Grid.covering((1268900.0, 228200.0, 1269000.0, 228300.0))
    outer = Grid.covering((1268800.0, 228100.0, 1269100.0, 228400.0))
    data = np.arange(outer.height * outer.width).reshape(outer.height, outer.width)
    sub = data[inner.window_in(outer)]
    assert sub.shape == (inner.height, inner.width)
    col, row = inner.offset_in(outer)
    assert sub[0, 0] == data[row, col]


def test_transform_is_north_up():
    g = Grid.covering((1268900.0, 228200.0, 1269000.0, 228300.0))
    t = g.transform
    assert (t.a, t.b, t.c) == (pytest.approx(g.pixel), 0.0, g.x0)
    assert (t.d, t.e, t.f) == (0.0, pytest.approx(-g.pixel), g.y0)


def test_cell_index_round_trips():
    g = Grid.covering((1268900.0, 228200.0, 1269000.0, 228300.0))
    x, y = g.center(3, 5)
    assert g.index(x, y) == (3, 5)
    assert math.isclose(x, g.x0 + 3.5 * g.pixel)
