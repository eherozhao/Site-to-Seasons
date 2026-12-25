"""One shadow mask for one (month, hour) sample, by numpy ray march.

    python -m s2s.shade --month 6 --hour 12
    python -m s2s.shade --dsm dsm_occluders.tif --grid dem.tif --month M --hour H --out OUT

For every cell of the DEM grid (parcel + 30 m) a ray leaves the surface (the
DSM: ground, roof or crown, whatever is highest there) toward the sun and is
stepped one occluder pixel at a time across ``dsm_occluders.tif`` (parcel +
300 m, decision D1). The cell is shaded when any DSM cell along the way stands
above the ray by more than ``SELF_SHADOW_M``, a tolerance against LiDAR
roughness. A ray that climbs above the highest DSM value, or leaves the
occluder grid, sees sky: nothing beyond 300 m is modelled.

Output ``shade_mMM_hHH.tif``: uint8 on the DEM grid, 1 = direct sun, 0 = shade,
255 = no surface. A sample with the sun below the horizon writes all zeros
without marching (D2). Sun times follow s2s.calendar (D3) in the site's time
zone, the TIMEZONE tag s2s.terrain writes into the grid raster
(America/Los_Angeles when it has none); the sun azimuth is turned from true
north to the CRS's grid north at the grid centre.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

from s2s import calendar
from s2s.grid import Grid
from s2s.sun import SunPosition, sun_position

REPO = Path(__file__).resolve().parents[1]
DEFAULT_TERRAIN = REPO / "build" / "terrain"
DEFAULT_OUT = REPO / "build" / "shade"

SHADED = 0
LIT = 1
NODATA = 255
SELF_SHADOW_M = 0.25
DSM_NODATA = -9999.0


def mask_name(month: int, hour: int) -> str:
    return f"shade_m{month:02d}_h{hour:02d}.tif"


def _lonlat(grid: Grid, x: float, y: float) -> tuple[float, float]:
    from pyproj import Transformer

    t = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    return t.transform(x, y)


def grid_centre_lonlat(grid: Grid) -> tuple[float, float]:
    w, s, e, n = grid.bounds
    return _lonlat(grid, (w + e) / 2, (s + n) / 2)


def true_north_bearing(grid: Grid) -> float:
    """Direction of true north at the grid centre, degrees clockwise from
    grid north. Add it to a true azimuth to get a grid azimuth."""
    from pyproj import Transformer

    lon, lat = grid_centre_lonlat(grid)
    to_grid = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)
    x0, y0 = to_grid.transform(lon, lat)
    x1, y1 = to_grid.transform(lon, lat + 0.001)
    return math.degrees(math.atan2(x1 - x0, y1 - y0))


def sun_for(sample: calendar.ShadeSample, grid: Grid) -> SunPosition:
    lon, lat = grid_centre_lonlat(grid)
    return sun_position(sample.local_time, lat, lon)


def shadow_mask(
    surface: np.ndarray,
    occ_grid: Grid,
    grid: Grid,
    azimuth: float,
    elevation: float,
    self_shadow_m: float = SELF_SHADOW_M,
) -> np.ndarray:
    """Shadow mask on ``grid`` cast by ``surface`` (on ``occ_grid``, metres,
    NaN = no data) under a sun at ``azimuth`` (deg clockwise from GRID north)
    and ``elevation`` (deg). Returns uint8 LIT / SHADED / NODATA."""
    rows, cols = grid.window_in(occ_grid)
    start = surface[rows, cols].astype(np.float64)
    mask = np.full(grid.shape, NODATA, dtype=np.uint8)
    valid = ~np.isnan(start)
    if elevation <= 0:
        mask[valid] = SHADED
        return mask
    mask[valid] = LIT

    occ_h, occ_w = surface.shape
    dcol = math.sin(math.radians(azimuth))
    drow = -math.cos(math.radians(azimuth))
    rise = grid.pixel_m * math.tan(math.radians(elevation))  # metres per pixel step
    top = float(np.nanmax(surface))
    filled = np.where(np.isnan(surface), -np.inf, surface)

    r_idx, c_idx = np.nonzero(valid)
    z0 = start[r_idx, c_idx]
    r0 = r_idx + rows.start
    c0 = c_idx + cols.start
    k = 0
    while r_idx.size:
        k += 1
        rr = np.rint(r0 + k * drow).astype(np.int64)
        cc = np.rint(c0 + k * dcol).astype(np.int64)
        ray = z0 + k * rise
        inside = (rr >= 0) & (rr < occ_h) & (cc >= 0) & (cc < occ_w) & (ray <= top)
        hit = np.zeros_like(inside)
        hit[inside] = filled[rr[inside], cc[inside]] > ray[inside] + self_shadow_m
        mask[r_idx[hit], c_idx[hit]] = SHADED
        keep = inside & ~hit
        r_idx, c_idx, z0, r0, c0 = r_idx[keep], c_idx[keep], z0[keep], r0[keep], c0[keep]
    return mask


def _read_surface(path: Path) -> tuple[np.ndarray, Grid]:
    import rasterio

    with rasterio.open(path) as ds:
        band = ds.read(1, masked=True).astype(np.float32).filled(np.nan)
    return band, Grid.from_raster(path)


def _write_mask(path: Path, mask: np.ndarray, grid: Grid, tags: dict) -> None:
    import rasterio

    path.parent.mkdir(parents=True, exist_ok=True)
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
        nodata=NODATA,
        compress="deflate",
    ) as ds:
        ds.write(mask, 1)
        ds.set_band_description(1, "direct_sun")
        ds.update_tags(LAYER="shadow_mask", VALUES="1=direct sun, 0=shade, 255=no surface", **tags)


def raster_timezone(path: str | Path) -> str:
    """The TIMEZONE tag of a raster s2s.terrain wrote, else calendar.TIMEZONE."""
    import rasterio

    with rasterio.open(path) as ds:
        return ds.tags().get("TIMEZONE") or calendar.TIMEZONE


def run(
    dsm_path: str | Path,
    grid_path: str | Path,
    month: int,
    hour: int,
    year: int | None = None,
    out_dir: str | Path = DEFAULT_OUT,
    timezone: str | None = None,
) -> Path:
    """Write the mask for one sample into ``out_dir``; return its path.
    ``timezone`` defaults to the grid raster's TIMEZONE tag."""
    tz = timezone or raster_timezone(grid_path)
    sample = calendar.ShadeSample(year or calendar.current_year(), month, hour, tz)
    grid = Grid.from_raster(grid_path)
    surface, occ_grid = _read_surface(Path(dsm_path))
    grid.window_in(occ_grid)  # fail early if the grids do not line up

    sun = sun_for(sample, grid)
    north = true_north_bearing(grid)
    grid_azimuth = (sun.azimuth + north) % 360.0
    mask = shadow_mask(surface, occ_grid, grid, grid_azimuth, sun.apparent_elevation)

    out = Path(out_dir) / mask_name(month, hour)
    _write_mask(
        out,
        mask,
        grid,
        {
            "YEAR": str(sample.year),
            "MONTH": str(month),
            "HOUR": str(hour),
            "LOCAL_TIME": sample.local_time.isoformat(),
            "TIMEZONE": tz,
            "SUN_AZIMUTH": f"{sun.azimuth:.4f}",
            "SUN_AZIMUTH_GRID": f"{grid_azimuth:.4f}",
            "SUN_ELEVATION": f"{sun.apparent_elevation:.4f}",
            "SELF_SHADOW_M": str(SELF_SHADOW_M),
        },
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Shadow mask for one (month, hour) sample.")
    ap.add_argument("--month", type=int, required=True, help="1-12")
    ap.add_argument("--hour", type=int, required=True, help="0-23, local clock time (the grid raster's TIMEZONE tag)")
    ap.add_argument("--year", type=int, default=None, help="default: the current year")
    ap.add_argument("--dsm", type=Path, default=DEFAULT_TERRAIN / "dsm_occluders.tif")
    ap.add_argument("--grid", type=Path, default=DEFAULT_TERRAIN / "dem.tif", help="raster whose grid the mask uses")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    ap.add_argument("--timezone", default=None, help="IANA zone; default: the grid raster's TIMEZONE tag")
    args = ap.parse_args(argv)
    try:
        calendar.ShadeSample(args.year or calendar.current_year(), args.month, args.hour)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(run(args.dsm, args.grid, args.month, args.hour, args.year, args.out, args.timezone))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
