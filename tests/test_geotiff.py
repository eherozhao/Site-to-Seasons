"""Blender's Python has numpy but no rasterio, so scene.py reads the terrain step's
GeoTIFFs with s2s.geotiff. Checked here against rasterio."""

import numpy as np
import pytest
import rasterio

from s2s import geotiff
from s2s.grid import Grid
from tests.blender_safe import assert_blender_safe

LAYERS = ("dem", "dsm", "dsm_occluders")


@pytest.mark.parametrize("layer", LAYERS)
def test_reads_unit_1_rasters_like_rasterio(fixtures, layer):
    path = fixtures / "terrain" / f"{layer}.tif"
    r = geotiff.read(path)
    with rasterio.open(path) as ds:
        expected = ds.read(1)
        nodata = ds.nodata
    assert r.array.dtype == np.float32
    assert r.array.shape == expected.shape
    np.testing.assert_array_equal(r.array, expected)
    assert r.grid == Grid.from_raster(path)
    assert r.nodata == nodata


@pytest.mark.parametrize(
    "profile",
    [
        {"tiled": True, "blockxsize": 16, "blockysize": 16, "compress": "deflate"},
        {"tiled": False, "compress": "deflate", "predictor": 3},
        {"tiled": False, "compress": "none"},
        {"tiled": True, "blockxsize": 32, "blockysize": 32, "compress": "deflate", "predictor": 2},
    ],
)
def test_reads_strips_tiles_and_predictors(tmp_path, profile):
    rng = np.random.default_rng(1)
    band = rng.normal(40, 5, (37, 53)).astype(np.float32)
    grid = Grid(x0=1268781.91125, y0=228475.59291666668, width=53, height=37)
    path = tmp_path / "t.tif"
    dtype = "float32"
    if profile.get("predictor") == 2:
        band = (band * 100).astype(np.int32)  # horizontal differencing is for integers
        dtype = "int32"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=grid.width,
        height=grid.height,
        count=1,
        dtype=dtype,
        crs=grid.crs,
        transform=grid.transform,
        nodata=-9999,
        **profile,
    ) as ds:
        ds.write(band, 1)
    r = geotiff.read(path)
    np.testing.assert_array_equal(r.array, band.astype(np.float32))
    assert r.grid == grid


def test_unsupported_compression_is_refused(tmp_path):
    path = tmp_path / "lzw.tif"
    grid = Grid(x0=0.0, y0=100.0, width=8, height=8)
    with rasterio.open(
        path, "w", driver="GTiff", width=8, height=8, count=1, dtype="float32",
        crs=grid.crs, transform=grid.transform, compress="lzw",
    ) as ds:
        ds.write(np.zeros((8, 8), np.float32), 1)
    with pytest.raises(geotiff.UnsupportedTiff, match="compression"):
        geotiff.read(path)


def test_runs_in_blenders_python():
    assert_blender_safe("s2s.geotiff")
