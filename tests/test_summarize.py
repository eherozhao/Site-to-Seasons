"""masks -> 12 monthly and 1 annual sun-hours rasters
(hours of direct sun per day), plus PNGs and a bounds JSON for the viewer."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.errors import NotGeoreferencedWarning

from s2s import shade, summarize
from s2s.grid import PIXEL_FT, Grid, GridMismatch

REPO = Path(__file__).resolve().parents[1]
X0 = round(1268000 / PIXEL_FT) * PIXEL_FT
Y0 = round(228500 / PIXEL_FT) * PIXEL_FT
GRID = Grid(x0=X0, y0=Y0, width=6, height=4)

# Cell (0, 0) is always lit 08:00-15:00 (8 samples), plus 18:00-20:00 in June
# and July. Cell (1, 1) is never lit. Cell (3, 5) has no surface.
ALWAYS, NEVER, HOLE = (0, 0), (1, 1), (3, 5)


def _expected_hours(month):
    return 8 + (3 if month in (6, 7) else 0)


def _mask(month, hour):
    m = np.ones(GRID.shape, dtype=np.uint8)
    lit = 8 <= hour <= 15 or (month in (6, 7) and hour >= 18)
    m[ALWAYS] = shade.LIT if lit else shade.SHADED
    m[NEVER] = shade.SHADED
    m[HOLE] = shade.NODATA
    return m


def _write_mask(d, month, hour, grid=GRID, band=None):
    band = _mask(month, hour) if band is None else band
    path = d / shade.mask_name(month, hour)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        dtype="uint8",
        count=1,
        width=grid.width,
        height=grid.height,
        crs=grid.crs,
        transform=grid.transform,
        nodata=shade.NODATA,
    ) as ds:
        ds.write(band, 1)
    return path


@pytest.fixture(scope="module")
def all_masks(tmp_path_factory):
    d = tmp_path_factory.mktemp("masks")
    for m in range(1, 13):
        for h in range(6, 21):
            _write_mask(d, m, h)
    return d


@pytest.fixture
def masks(all_masks, tmp_path):
    """A private copy, so a test may delete or replace masks."""
    return Path(shutil.copytree(all_masks, tmp_path / "masks"))


@pytest.fixture(scope="module")
def summarized(all_masks, tmp_path_factory):
    out = tmp_path_factory.mktemp("summary")
    summarize.summarize(all_masks, out)
    return out


def _read(path):
    with rasterio.open(path) as ds:
        return ds.read(1, masked=True), ds.profile["dtype"], ds.tags()


def test_writes_12_monthly_and_1_annual_raster(all_masks, tmp_path):
    out = tmp_path / "out"
    result = summarize.summarize(all_masks, out)
    assert sorted(p.name for p in out.glob("*.tif")) == sorted(
        [f"sun_hours_m{m:02d}.tif" for m in range(1, 13)] + ["sun_hours_annual.tif"]
    )
    assert result.missing == []
    assert len(result.monthly) == 12


def test_monthly_raster_is_hours_of_direct_sun_per_day(summarized):
    tmp_path = summarized
    for month in (1, 6, 12):
        band, dtype, tags = _read(tmp_path / f"sun_hours_m{month:02d}.tif")
        assert dtype == "float32"
        assert tags["UNITS"] == "hours/day"
        assert band[ALWAYS] == _expected_hours(month)
        assert band[NEVER] == 0
        assert band[2, 2] == 15  # lit every sample
        assert Grid.from_raster(tmp_path / f"sun_hours_m{month:02d}.tif") == GRID


def test_annual_raster_is_the_mean_of_the_monthly_rasters(summarized):
    tmp_path = summarized
    band, _, _ = _read(tmp_path / "sun_hours_annual.tif")
    assert band[ALWAYS] == pytest.approx(np.mean([_expected_hours(m) for m in range(1, 13)]))
    assert band[NEVER] == 0


def test_cells_without_a_surface_stay_nodata(summarized):
    tmp_path = summarized
    for name in ("sun_hours_m03.tif", "sun_hours_annual.tif"):
        band, _, _ = _read(tmp_path / name)
        assert band.mask[HOLE]
        assert not band.mask[ALWAYS]


def test_missing_masks_count_as_shade_with_a_warning(masks, tmp_path, capsys):
    (masks / shade.mask_name(6, 12)).unlink()
    (masks / shade.mask_name(6, 13)).unlink()
    result = summarize.summarize(masks, tmp_path / "out")
    assert result.missing == [(6, 12), (6, 13)]
    assert "2 of 180 masks missing" in capsys.readouterr().err
    band, _, _ = _read(tmp_path / "out" / "sun_hours_m06.tif")
    assert band[ALWAYS] == _expected_hours(6) - 2
    meta = json.loads((tmp_path / "out" / "sun_hours.json").read_text())
    assert meta["missing_masks"] == [[6, 12], [6, 13]]


def test_strict_mode_fails_on_missing_masks(masks, tmp_path):
    (masks / shade.mask_name(1, 9)).unlink()
    with pytest.raises(summarize.MissingMasks):
        summarize.summarize(masks, tmp_path / "out", strict=True)
    rc = summarize.main(["--masks", str(masks), "--out", str(tmp_path / "o2"), "--strict"])
    assert rc == 1


def test_no_masks_at_all_is_an_error(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(summarize.MissingMasks):
        summarize.summarize(tmp_path / "empty", tmp_path / "out")


def test_masks_on_different_grids_are_rejected(masks, tmp_path):
    other = Grid(x0=X0 + PIXEL_FT, y0=Y0, width=6, height=4)
    _write_mask(masks, 5, 10, grid=other)
    with pytest.raises(GridMismatch):
        summarize.summarize(masks, tmp_path / "out")


@pytest.mark.filterwarnings("ignore", category=NotGeoreferencedWarning)
def test_pngs_are_rgba_on_the_grid_and_transparent_where_nodata(summarized):
    tmp_path = summarized
    names = sorted(p.name for p in tmp_path.glob("*.png"))
    assert names == sorted([f"sun_hours_m{m:02d}.png" for m in range(1, 13)] + ["sun_hours_annual.png"])
    png = tmp_path / "sun_hours_annual.png"
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    with rasterio.open(png) as ds:  # GDAL's PNG reader, independent of our writer
        assert (ds.count, ds.width, ds.height) == (4, GRID.width, GRID.height)
        rgba = ds.read()
    assert rgba[3][HOLE] == 0
    assert rgba[3][ALWAYS] == 255
    assert tuple(rgba[:3, NEVER[0], NEVER[1]]) != tuple(rgba[:3, 2, 2])  # 0 h and 15 h differ


@pytest.mark.filterwarnings("ignore", category=NotGeoreferencedWarning)
def test_colour_scale_is_fixed_so_months_compare(summarized):
    tmp_path = summarized
    with rasterio.open(tmp_path / "sun_hours_m01.png") as a, rasterio.open(tmp_path / "sun_hours_m06.png") as b:
        assert tuple(a.read()[:, 2, 2]) == tuple(b.read()[:, 2, 2])  # 15 h in both


def test_bounds_json_places_the_image_in_seattle(summarized):
    tmp_path = summarized
    meta = json.loads((tmp_path / "sun_hours.json").read_text())
    assert meta["crs"] == "EPSG:2926"
    assert meta["units"] == "hours/day"
    assert (meta["width"], meta["height"]) == (GRID.width, GRID.height)
    assert meta["bounds"] == pytest.approx(list(GRID.bounds))
    assert (meta["vmin"], meta["vmax"]) == (0, 15)
    corners = meta["corners_lonlat"]  # deck.gl BitmapLayer: bottom-left, top-left, top-right, bottom-right
    assert len(corners) == 4
    for lon, lat in corners:
        assert -122.5 < lon < -122.2 and 47.5 < lat < 47.7
    (bl, tl, tr, br) = corners
    assert tl[1] > bl[1] and tr[0] > tl[0] and br[1] < tr[1]
    assert meta["images"]["annual"] == "sun_hours_annual.png"
    assert meta["images"]["6"] == "sun_hours_m06.png"
    assert meta["rasters"]["annual"] == "sun_hours_annual.tif"


def test_cli(all_masks, tmp_path):
    cmd = [sys.executable, "-m", "s2s.summarize", "--masks", str(all_masks), "--out", str(tmp_path / "o")]
    res = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    assert (tmp_path / "o" / "sun_hours_annual.tif").is_file()
    assert (tmp_path / "o" / "sun_hours.json").is_file()
