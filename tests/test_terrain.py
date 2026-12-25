"""LiDAR -> dem.tif, dsm.tif, dsm_occluders.tif.

Runs PDAL and rasterio on the 50 m fixture tile, with buffers shrunk so the
outputs stay inside the fixture. The full-size buffers (30 m and 300 m) are
checked as defaults and through the grid maths.
"""

import inspect
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio

from s2s import terrain
from s2s.grid import CRS, FT_PER_M, PIXEL_FT, Grid
from s2s.parcel import load_parcel

BUFFER_M = 5.0
OCCLUDER_BUFFER_M = 15.0


FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("terrain")
    paths = terrain.build_terrain(
        FIXTURES / "mini_parcel.geojson",
        FIXTURES / "tile.laz",
        out,
        buffer_m=BUFFER_M,
        occluder_buffer_m=OCCLUDER_BUFFER_M,
    )
    return out, paths


def _read(path):
    with rasterio.open(path) as ds:
        return ds.read(1, masked=True), ds.profile, ds.tags(), ds.transform, ds.crs


def test_default_buffers_are_30_m_and_300_m():
    sig = inspect.signature(terrain.build_terrain)
    assert sig.parameters["buffer_m"].default == 30.0
    assert sig.parameters["occluder_buffer_m"].default == 300.0


def test_writes_the_four_rasters(built):
    out, paths = built
    assert set(paths) == {"dem", "dsm", "dsm_occluders", "dem_occluders"}
    for name in ("dem.tif", "dsm.tif", "dsm_occluders.tif", "dem_occluders.tif"):
        assert (out / name).is_file()


def test_ground_over_the_occluder_extent_matches_the_dem(built):
    """Dem_occluders.tif is the bare earth on the occluder grid,
    equal to dem.tif where they overlap and never above the surface."""
    _, paths = built
    assert Grid.from_raster(paths["dem_occluders"]) == Grid.from_raster(paths["dsm_occluders"])
    dem, *_ = _read(paths["dem"])
    ground, _, tags, *_ = _read(paths["dem_occluders"])
    assert tags["LAYER"] == "dem_occluders"
    window = Grid.from_raster(paths["dem"]).window_in(Grid.from_raster(paths["dem_occluders"]))
    np.testing.assert_array_equal(ground[window].filled(np.nan), dem.filled(np.nan))
    occ, *_ = _read(paths["dsm_occluders"])
    assert (occ.filled(np.nan) >= ground.filled(np.nan)).all()


# sha256 of the rasters' pixels from s2s.terrain at 8cb5d22, before the neighbourhood files,
# for this fixture: the shade pass's input must not change.
BEFORE_2E = {
    "dem": "e34ac62b985157de354e864eaf03f7ae9712f02fa52ff1897104a4e7e3022283",
    "dsm": "910b150a2a5b5291b14f1cba788f88d6c1c183f8c64d010f17baca4e91e95f86",
    "dsm_occluders": "aaa6cf58df11ca1b867e853679ed090907a7b49e6715364803674e97f8843740",
}


def test_the_shade_rasters_are_bit_identical_to_before_unit_2e(built):
    import hashlib

    _, paths = built
    for name, digest in BEFORE_2E.items():
        with rasterio.open(paths[name]) as ds:
            assert hashlib.sha256(ds.read(1).tobytes()).hexdigest() == digest, name


def test_rasters_are_float32_epsg2926_half_metre(built):
    _, paths = built
    for path in paths.values():
        _, profile, tags, transform, crs = _read(path)
        assert crs.to_string() == CRS
        assert profile["dtype"] == "float32"
        assert transform.a == pytest.approx(PIXEL_FT)
        assert transform.e == pytest.approx(-PIXEL_FT)
        assert tags["Z_UNITS"] == "metre"
        assert tags["PIXEL_M"] == "0.5"


def test_dem_and_dsm_share_one_grid_covering_parcel_plus_buffer(built, fixtures):
    _, paths = built
    dem, p_dem, *_ = _read(paths["dem"])
    dsm, p_dsm, *_ = _read(paths["dsm"])
    assert p_dem["transform"] == p_dsm["transform"]
    assert (p_dem["width"], p_dem["height"]) == (p_dsm["width"], p_dsm["height"])
    expected = Grid.covering(load_parcel(fixtures / "mini_parcel.geojson").buffered_bounds(BUFFER_M))
    assert Grid.from_raster(paths["dem"]) == expected


def test_occluders_cover_the_larger_extent_and_are_pixel_aligned(built, fixtures):
    _, paths = built
    dem_grid = Grid.from_raster(paths["dem"])
    occ_grid = Grid.from_raster(paths["dsm_occluders"])
    expected = Grid.covering(load_parcel(fixtures / "mini_parcel.geojson").buffered_bounds(OCCLUDER_BUFFER_M))
    assert occ_grid == expected
    col, row = dem_grid.offset_in(occ_grid)
    pad = (OCCLUDER_BUFFER_M - BUFFER_M) * FT_PER_M / PIXEL_FT
    assert col == pytest.approx(pad, abs=1.01) and row == pytest.approx(pad, abs=1.01)


def test_occluders_match_the_dsm_where_they_overlap(built):
    _, paths = built
    dsm, *_ = _read(paths["dsm"])
    occ, *_ = _read(paths["dsm_occluders"])
    window = Grid.from_raster(paths["dsm"]).window_in(Grid.from_raster(paths["dsm_occluders"]))
    np.testing.assert_array_equal(occ[window].filled(np.nan), dsm.filled(np.nan))


def test_no_holes_inside_the_lidar_coverage(built):
    _, paths = built
    for path in paths.values():
        band, *_ = _read(path)
        assert not np.ma.getmaskarray(band).any(), path


def test_dsm_is_never_below_dem(built):
    _, paths = built
    dem, *_ = _read(paths["dem"])
    dsm, *_ = _read(paths["dsm"])
    assert (dsm - dem).min() >= 0


def _cell_classes(fixtures, grid):
    """Per DEM cell, from the fixture points themselves (independent of
    terrain.py): the tallest point's height above ground from PDAL's
    filters.hag_nn, and whether every point is ground.

    The 2021 King County tile classifies only ground (2), unclassified (1)
    and noise (7, 18), so buildings and trees are told apart by height."""
    import pdal

    pipe = pdal.Pipeline(
        json.dumps(
            [
                str(fixtures / "tile.laz"),
                {"type": "filters.range", "limits": "Classification![7:7],Classification![18:18]"},
                {"type": "filters.hag_nn"},
            ]
        )
    )
    pipe.execute()
    pts = pipe.arrays[0]
    col = np.floor((pts["X"] - grid.x0) / grid.pixel).astype(int)
    row = np.floor((grid.y0 - pts["Y"]) / grid.pixel).astype(int)
    keep = (col >= 0) & (col < grid.width) & (row >= 0) & (row < grid.height)
    flat = row[keep] * grid.width + col[keep]
    cls, hag = pts["Classification"][keep], pts["HeightAboveGround"][keep]
    n = np.bincount(flat, minlength=grid.width * grid.height)
    ground = np.bincount(flat, weights=(cls == 2), minlength=n.size)
    top = np.full(n.size, -np.inf)
    np.maximum.at(top, flat, hag)
    tall = (top >= 3.0).reshape(grid.shape)
    all_ground = ((ground == n) & (n > 0)).reshape(grid.shape)
    return tall, all_ground


def test_dsm_minus_dem_separates_trees_and_buildings_from_open_ground(built, fixtures):
    _, paths = built
    dem, *_ = _read(paths["dem"])
    dsm, *_ = _read(paths["dsm"])
    height = (dsm - dem).filled(np.nan)
    tall, all_ground = _cell_classes(fixtures, Grid.from_raster(paths["dem"]))
    # The fixture is cut to hold both cases.
    assert tall.sum() > 50 and all_ground.sum() > 50
    assert np.nanpercentile(height[tall], 5) > 2.0
    assert np.nanpercentile(height[all_ground], 95) < 0.5


def test_pipeline_json_is_checked_in_and_used(repo):
    spec = json.loads((repo / "pipelines" / "terrain.json").read_text())
    types = [stage["type"] for stage in spec["pipeline"]]
    assert types[0] == "readers.las"
    assert "filters.range" in types and "filters.crop" in types
    assert terrain.PIPELINE_PATH == repo / "pipelines" / "terrain.json"


def test_cli_writes_rasters(tmp_path, fixtures, repo):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "s2s.terrain",
            "--parcel",
            str(fixtures / "mini_parcel.geojson"),
            "--lidar",
            str(fixtures / "tile.laz"),
            "--out-dir",
            str(tmp_path),
            "--buffer-m",
            str(BUFFER_M),
            "--occluder-buffer-m",
            str(OCCLUDER_BUFFER_M),
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    for name in ("dem.tif", "dsm.tif", "dsm_occluders.tif"):
        assert (tmp_path / name).is_file()


def test_cli_rejects_an_unsupported_address(tmp_path, repo):
    result = subprocess.run(
        [sys.executable, "-m", "s2s.terrain", "--address", "1 Main St", "--out-dir", str(tmp_path)],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 2
    assert "unsupported address" in result.stderr.lower()
