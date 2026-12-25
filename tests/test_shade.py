"""one shadow mask per (month, hour), ray-marched over the
occluder DSM onto the DEM grid. Synthetic rasters keep the geometry exact."""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio

from s2s import shade
from s2s.grid import PIXEL_FT, Grid, GridMismatch

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures"

# A Seattle-located lattice: the Spheres are near (1268985, 228185) ft.
X0 = round(1268000 / PIXEL_FT) * PIXEL_FT
Y0 = round(228500 / PIXEL_FT) * PIXEL_FT
OCC = Grid(x0=X0, y0=Y0, width=200, height=200)  # 100 m
INNER = Grid(x0=X0 + 40 * PIXEL_FT, y0=Y0 - 40 * PIXEL_FT, width=120, height=120)  # middle 60 m
GROUND_M = 10.0
TOWER_M = 20.0  # above ground
TOWER = (slice(140, 144), slice(98, 102))  # 4 x 4 px in the south of INNER, occluder indices


def _surface():
    z = np.full(OCC.shape, GROUND_M, dtype=np.float32)
    z[TOWER] = GROUND_M + TOWER_M
    return z


def _write(path, band, grid, dtype="float32", nodata=-9999.0):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        dtype=dtype,
        count=1,
        width=grid.width,
        height=grid.height,
        crs=grid.crs,
        transform=grid.transform,
        nodata=nodata,
    ) as ds:
        ds.write(band.astype(dtype), 1)
    return path


@pytest.fixture
def rasters(tmp_path):
    dsm = _write(tmp_path / "dsm_occluders.tif", _surface(), OCC)
    dem = _write(tmp_path / "dem.tif", np.full(INNER.shape, GROUND_M), INNER)
    return dsm, dem


def _north_of_tower(mask, metres):
    """Mask value ``metres`` north of the tower's north face, tower column."""
    row_occ = TOWER[0].start - 1 - round(metres / 0.5)
    return mask[row_occ - 40, 100 - 40]


@pytest.mark.parametrize("elevation", [45.0, math.degrees(math.atan(0.5))])
def test_a_tower_casts_a_shadow_of_height_over_tan_elevation(elevation):
    mask = shade.shadow_mask(_surface(), OCC, INNER, azimuth=180.0, elevation=elevation)
    length = TOWER_M / math.tan(math.radians(elevation))
    assert _north_of_tower(mask, 0.5) == shade.SHADED
    # within a pixel plus the self-shadow tolerance of the exact length
    assert _north_of_tower(mask, length - 2.0) == shade.SHADED
    assert _north_of_tower(mask, length + 2.0) == shade.LIT
    assert mask[TOWER[0].start - 41, 90 - 40] == shade.LIT  # beside the shadow
    assert mask[TOWER[0].stop - 40, 100 - 40] == shade.LIT  # sun side of the tower


def test_the_shadow_points_away_from_the_sun():
    mask = shade.shadow_mask(_surface(), OCC, INNER, azimuth=90.0, elevation=45.0)  # sun in the east
    row = TOWER[0].start + 1 - 40
    assert mask[row, TOWER[1].start - 5 - 40] == shade.SHADED  # west of the tower
    assert mask[row, TOWER[1].stop + 5 - 40] == shade.LIT  # east of the tower


def test_occluders_outside_the_dem_grid_cast_shadows_into_it():
    z = np.full(OCC.shape, GROUND_M, dtype=np.float32)
    z[175:180, 90:110] = GROUND_M + 40.0  # south of INNER, only in the occluder grid
    mask = shade.shadow_mask(z, OCC, INNER, azimuth=180.0, elevation=45.0)
    assert (mask[-10:, 55:65] == shade.SHADED).all()
    assert (mask[:10, :] == shade.LIT).all()


def test_flat_ground_is_lit_and_rays_leaving_the_grid_see_sky():
    flat = np.full(OCC.shape, GROUND_M, dtype=np.float32)
    mask = shade.shadow_mask(flat, OCC, INNER, azimuth=200.0, elevation=3.0)
    assert (mask == shade.LIT).all()


def test_cells_without_a_surface_are_nodata():
    z = _surface()
    z[60, 60] = np.nan
    mask = shade.shadow_mask(z, OCC, INNER, azimuth=180.0, elevation=45.0)
    assert mask[20, 20] == shade.NODATA
    assert mask.dtype == np.uint8


def test_a_dem_grid_off_the_occluder_lattice_is_rejected():
    off = Grid(x0=INNER.x0 + 0.3 * PIXEL_FT, y0=INNER.y0, width=10, height=10)
    with pytest.raises(GridMismatch):
        shade.shadow_mask(_surface(), OCC, off, azimuth=180.0, elevation=45.0)


def test_true_north_is_about_1_degree_east_of_grid_north_in_seattle():
    # EPSG:2926's central meridian is 120 deg 50' W; Seattle lies west of it,
    # where meridians lean toward it going north.
    assert shade.true_north_bearing(INNER) == pytest.approx(1.12, abs=0.1)


def test_mask_file_is_uint8_on_the_dem_grid_with_the_sun_recorded(rasters, tmp_path):
    dsm, dem = rasters
    out = shade.run(dsm, dem, month=6, hour=13, year=2026, out_dir=tmp_path / "masks")
    assert out.name == "shade_m06_h13.tif"
    with rasterio.open(out) as ds:
        assert ds.dtypes == ("uint8",)
        assert ds.nodata == shade.NODATA
        tags = ds.tags()
        band = ds.read(1)
    assert Grid.from_raster(out) == INNER
    assert set(np.unique(band)) <= {shade.SHADED, shade.LIT}
    assert (tags["MONTH"], tags["HOUR"], tags["YEAR"]) == ("6", "13", "2026")
    assert tags["LOCAL_TIME"] == "2026-06-15T13:00:00-07:00"
    assert 60 < float(tags["SUN_ELEVATION"]) < 66
    assert (band == shade.SHADED).any() and (band == shade.LIT).any()


def test_sun_below_the_horizon_writes_a_zero_mask(rasters, tmp_path):
    dsm, dem = rasters
    out = shade.run(dsm, dem, month=12, hour=6, year=2026, out_dir=tmp_path)  # Dec 15 06:00 PST
    with rasterio.open(out) as ds:
        band = ds.read(1)
        assert float(ds.tags()["SUN_ELEVATION"]) < 0
    assert Grid.from_raster(out) == INNER
    assert (band == shade.SHADED).all()


def test_cli_writes_one_mask(rasters, tmp_path):
    dsm, dem = rasters
    cmd = [sys.executable, "-m", "s2s.shade", "--dsm", str(dsm), "--grid", str(dem)]
    cmd += ["--month", "3", "--hour", "12", "--year", "2026", "--out", str(tmp_path / "o")]
    res = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    assert (tmp_path / "o" / "shade_m03_h12.tif").is_file()


@pytest.mark.parametrize("bad", [["--month", "13", "--hour", "12"], ["--month", "6", "--hour", "24"]])
def test_cli_rejects_samples_out_of_range(rasters, tmp_path, bad):
    dsm, dem = rasters
    rc = shade.main(["--dsm", str(dsm), "--grid", str(dem), "--out", str(tmp_path), *bad])
    assert rc == 2


def test_runs_on_unit_1_terrain(tmp_path):
    from s2s import terrain

    paths = terrain.build_terrain(
        FIXTURES / "mini_parcel.geojson", FIXTURES / "tile.laz", tmp_path, buffer_m=5.0, occluder_buffer_m=15.0
    )
    out = shade.run(paths["dsm_occluders"], paths["dem"], month=12, hour=12, year=2026, out_dir=tmp_path)
    assert Grid.from_raster(out) == Grid.from_raster(paths["dem"])
    with rasterio.open(out) as ds:
        assert set(np.unique(ds.read(1))) <= {shade.SHADED, shade.LIT}


# --- The render's new neighbourhood leaves the shade pass alone ------------

# sha256 of the mask pixels s2s.shade wrote at 8cb5d22 (before the neighbourhood files) for the
# scene fixture, year 2026.
MASKS_BEFORE_2E = {
    (6, 12): "ef2b284896945518f7874fd3323e1f892db7437c2d92458ea29d4fb7078d679a",
    (12, 9): "0152032c36fa1debd843c310fface85faadb91fe26f839b9b357eff7e6d1b639",
    (3, 17): "909cc1d7c3836fdbe5e80a90009c6499f724a3aefe5901f89ba36f2abf5a6717",
}


@pytest.mark.parametrize("month,hour", sorted(MASKS_BEFORE_2E))
def test_masks_are_bit_identical_to_before_unit_2e(month, hour, tmp_path):
    import hashlib

    out = shade.run(FIXTURES / "terrain" / "dsm_occluders.tif", FIXTURES / "terrain" / "dem.tif", month, hour,
                    year=2026, out_dir=tmp_path)
    with rasterio.open(out) as ds:
        assert hashlib.sha256(ds.read(1).tobytes()).hexdigest() == MASKS_BEFORE_2E[(month, hour)]


def test_the_shade_pass_reads_no_footprints():
    src = (REPO / "s2s" / "shade.py").read_text() + (REPO / "s2s" / "summarize.py").read_text()
    for name in ("neighbourhood", "footprints", "buildings.geojson", "dem_occluders"):
        assert name not in src
