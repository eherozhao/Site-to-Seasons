"""LiDAR tile -> dem.tif, dsm.tif and dsm_occluders.tif.

    python -m s2s.terrain --parcel data/raw/parcel.geojson --lidar data/raw/tile.laz
    python -m s2s.terrain --address "2111 7th Ave, Seattle"
    python -m s2s.terrain --address "1635 11th Ave, Seattle"   # after python -m s2s.lookup
    S2S_SITE=denny_park python -m s2s.terrain

Outputs, all float32 GeoTIFFs in the parcel's CRS (EPSG:2926 Seattle,
EPSG:2277 Austin, EPSG:26910 Vancouver) on the 0.5 m lattice of s2s.grid:

* ``dem.tif``  bare earth: mean Z of ground points (class 2, 9), holes under
  buildings filled by GDAL's inverse-distance fill. Parcel + 30 m.
* ``dsm.tif``  surface: max Z of every non-noise point, so roofs and tree
  crowns are kept. Parcel + 30 m, same grid as the DEM.
* ``dsm_occluders.tif``  the same surface over parcel + 300 m (decision D1),
  pixel-aligned with the DEM grid; unit 2b casts shadows from it.
* ``dem_occluders.tif``  the bare earth over the same parcel + 300 m grid
 : the render stands the neighbours' buildings and trees on it
  and measures their heights from it. The shade pass does not read it.

The DSM is computed once on the occluder grid and ``dsm.tif`` is cut out of
it, so the two agree exactly where they overlap. Elevations are metres
(NAVD88 from USGS 3DEP, CGVD2013 from LidarBC); horizontal units are the
CRS's. Every raster carries tags for the site: TIMEZONE (the shade and
render clock, s2s.calendar), SOURCE and VERTICAL_DATUM, read from the
site's site.json when s2s.lookup cached it.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

from s2s import calendar
from s2s import crs as crs_mod
from s2s.grid import PIXEL_M, Grid
from s2s.parcel import Parcel, for_address, load_parcel
from s2s.site import UnsupportedAddress, default_site, resolve

REPO = Path(__file__).resolve().parents[1]
PIPELINE_PATH = REPO / "pipelines" / "terrain.json"
DEFAULT_OUT = REPO / "build" / "terrain"
NODATA = -9999.0
GROUND_CLASSES = (2, 9)  # ground, water
LIDAR_SOURCE = "USGS 3DEP WA_KingCo_1_2021 (King County 2021 LiDAR)"
SITE_DEFAULTS = {  # the Seattle fixed sites; looked-up sites carry their own in site.json
    "city": "seattle",
    "timezone": calendar.TIMEZONE,
    "lidar_source": LIDAR_SOURCE,
    "vertical_datum": "NAVD88",
}


def site_tags(site_json: str | Path | None) -> dict:
    """city, timezone, lidar_source and vertical_datum from a site.json
    (s2s.lookup), with the Seattle defaults for anything missing."""
    out = dict(SITE_DEFAULTS)
    if site_json and Path(site_json).is_file():
        rec = json.loads(Path(site_json).read_text())
        for k in out:
            if rec.get(k):
                out[k] = str(rec[k])
        out["city"] = str(rec.get("city_key") or out["city"]).lower()
    return out

# Hole filling, in pixels. Ground under a building is filled from the nearest
# ground around it; 200 px (100 m) spans the widest towers near the demo
# parcels. Surface gaps between returns are small: grow the max into them.
DEM_FILL_PX = 200
DSM_GROW_PASSES = 3
DSM_FILL_PX = 20


def read_points(
    lidar: str | Path, bounds: tuple[float, float, float, float], crs: str = crs_mod.DEFAULT_CRS
) -> np.ndarray:
    """Non-noise points inside ``bounds`` (west, south, east, north, in
    ``crs``), via the checked-in PDAL pipeline. The tile must be in ``crs``."""
    import pdal

    spec = json.loads(PIPELINE_PATH.read_text())
    stages = copy.deepcopy(spec["pipeline"])
    west, south, east, north = bounds
    for stage in stages:
        if stage["type"] == "readers.las":
            stage["filename"] = str(lidar)
        elif stage["type"] == "filters.crop":
            stage["bounds"] = f"([{west}, {east}], [{south}, {north}])"
    pipe = pdal.Pipeline(json.dumps(stages))
    pipe.execute()
    srs = getattr(pipe, "srswkt2", "")
    code = crs_mod.normalize(crs).split(":")[1]
    if srs and f'ID["EPSG",{code}]' not in srs.replace(" ", "") and code not in srs:
        raise ValueError(f"{lidar}: LiDAR must be in {crs}")
    arrays = pipe.arrays
    return np.concatenate(arrays) if len(arrays) > 1 else arrays[0]


def _cell_index(points: np.ndarray, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    col = np.floor((points["X"] - grid.x0) / grid.pixel).astype(np.int64)
    row = np.floor((grid.y0 - points["Y"]) / grid.pixel).astype(np.int64)
    inside = (col >= 0) & (col < grid.width) & (row >= 0) & (row < grid.height)
    return row[inside] * grid.width + col[inside], inside


def _fill(band: np.ndarray, max_px: int) -> np.ndarray:
    """GDAL inverse-distance fill of NaN cells up to ``max_px`` away; cells
    farther than that from any data stay NaN."""
    from rasterio.fill import fillnodata

    valid = ~np.isnan(band)
    if valid.all() or not valid.any():
        return band
    # fillnodata leaves cells it cannot reach at their input value.
    seeded = np.where(valid, band, NODATA).astype(np.float32)
    filled = fillnodata(
        seeded, mask=valid.astype(np.uint8), max_search_distance=max_px, smoothing_iterations=0
    )
    return np.where(filled == NODATA, np.nan, filled).astype(np.float32)


def _grow_max(band: np.ndarray, passes: int) -> np.ndarray:
    """Fill NaN cells with the max of their 3x3 neighbours, ``passes`` times.
    Keeps roof edges and crowns crisp where an average would blur them."""
    band = band.copy()
    for _ in range(passes):
        holes = np.isnan(band)
        if not holes.any():
            break
        padded = np.pad(band, 1, constant_values=np.nan)
        stack = np.stack(
            [
                padded[1 + dr : 1 + dr + band.shape[0], 1 + dc : 1 + dc + band.shape[1]]
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
            ]
        )
        neighbour = np.fmax.reduce(stack, axis=0)  # ignores NaN; all-NaN stays NaN
        band[holes] = neighbour[holes]
    return band


def rasterize_dem(points: np.ndarray, grid: Grid) -> np.ndarray:
    ground = points[np.isin(points["Classification"], GROUND_CLASSES)]
    flat, inside = _cell_index(ground, grid)
    z = ground["Z"][inside].astype(np.float64)
    n = np.bincount(flat, minlength=grid.width * grid.height)
    s = np.bincount(flat, weights=z, minlength=n.size)
    with np.errstate(invalid="ignore", divide="ignore"):
        dem = np.where(n > 0, s / n, np.nan).reshape(grid.shape).astype(np.float32)
    return _fill(dem, DEM_FILL_PX)


def rasterize_dsm(points: np.ndarray, grid: Grid, dem: np.ndarray) -> np.ndarray:
    flat, inside = _cell_index(points, grid)
    top = np.full(grid.width * grid.height, -np.inf)
    np.maximum.at(top, flat, points["Z"][inside].astype(np.float64))
    dsm = np.where(np.isfinite(top), top, np.nan).reshape(grid.shape).astype(np.float32)
    dsm = _fill(_grow_max(dsm, DSM_GROW_PASSES), DSM_FILL_PX)
    # Where nothing returned at all, the surface is the ground. Never below it.
    with np.errstate(invalid="ignore"):
        dsm = np.where(np.isnan(dsm), dem, np.fmax(dsm, dem))
    return dsm.astype(np.float32)


def write_raster(path: Path, band: np.ndarray, grid: Grid, layer: str, tags: dict, site: dict | None = None) -> None:
    site = {**SITE_DEFAULTS, **(site or {})}
    import rasterio

    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "count": 1,
        "width": grid.width,
        "height": grid.height,
        "crs": grid.crs,
        "transform": grid.transform,
        "nodata": NODATA,
        "compress": "deflate",
        "predictor": 3,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(np.where(np.isnan(band), NODATA, band).astype(np.float32), 1)
        ds.set_band_description(1, layer)
        ds.update_tags(
            LAYER=layer,
            Z_UNITS="metre",
            VERTICAL_DATUM=site["vertical_datum"],
            PIXEL_M=str(PIXEL_M),
            SOURCE=site["lidar_source"],
            TIMEZONE=site["timezone"],
            CITY=site["city"],
            **tags,
        )


def build_terrain(
    parcel_path: str | Path,
    lidar_path: str | Path,
    out_dir: str | Path,
    buffer_m: float = 30.0,
    occluder_buffer_m: float = 300.0,
    site: dict | None = None,
) -> dict[str, Path]:
    """Write dem.tif, dsm.tif, dsm_occluders.tif and dem_occluders.tif into ``out_dir``, in the
    parcel's CRS. ``site`` (see site_tags) sets the time zone and source tags."""
    if occluder_buffer_m < buffer_m:
        raise ValueError("occluder buffer must be at least the output buffer")
    parcel: Parcel = load_parcel(parcel_path)
    grid = Grid.covering(parcel.buffered_bounds(buffer_m), crs=parcel.crs)
    occ_grid = Grid.covering(parcel.buffered_bounds(occluder_buffer_m), crs=parcel.crs)
    window = grid.window_in(occ_grid)

    points = read_points(lidar_path, occ_grid.bounds, parcel.crs)
    dem_occ = rasterize_dem(points, occ_grid)
    dsm_occ = rasterize_dsm(points, occ_grid, dem_occ)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    common = {"PARCEL_PIN": parcel.pin, "PARCEL_ADDRESS": parcel.address or ""}
    paths = {
        "dem": out / "dem.tif",
        "dsm": out / "dsm.tif",
        "dsm_occluders": out / "dsm_occluders.tif",
        "dem_occluders": out / "dem_occluders.tif",
    }
    write_raster(paths["dem"], dem_occ[window], grid, "dem", {**common, "BUFFER_M": str(buffer_m)}, site)
    write_raster(paths["dsm"], dsm_occ[window], grid, "dsm", {**common, "BUFFER_M": str(buffer_m)}, site)
    write_raster(
        paths["dsm_occluders"],
        dsm_occ,
        occ_grid,
        "dsm_occluders",
        {**common, "BUFFER_M": str(occluder_buffer_m)},
        site,
    )
    write_raster(paths["dem_occluders"], dem_occ, occ_grid, "dem_occluders",
                 {**common, "BUFFER_M": str(occluder_buffer_m)}, site)
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LiDAR tile to DEM, DSM and occluder DSM.")
    ap.add_argument("--address", help="a fixed or looked-up (s2s.lookup) address or PIN; resolves --parcel and --lidar")
    ap.add_argument("--parcel", type=Path, help="parcel GeoJSON in EPSG:2926, EPSG:2277 or EPSG:26910")
    ap.add_argument("--lidar", type=Path, help="LAS/LAZ tile in the parcel's CRS")
    ap.add_argument("--site-json", type=Path, help="site.json whose time zone and sources tag the rasters")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--buffer-m", type=float, default=30.0)
    ap.add_argument("--occluder-buffer-m", type=float, default=300.0)
    args = ap.parse_args(argv)

    try:
        if args.address:
            site = resolve(args.address, root=REPO)
            for_address(args.address, root=REPO)  # checks the stored PIN
        elif args.parcel is None and args.lidar is None:
            site = default_site(root=REPO)
        else:
            site = None
    except (UnsupportedAddress, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    parcel = args.parcel or (REPO / site.parcel_path if site else None)
    lidar = args.lidar or (REPO / site.lidar_path if site else None)
    if parcel is None or lidar is None:
        ap.error("give --address, or both --parcel and --lidar")

    site_json = args.site_json
    if site_json is None and site is not None:
        cand = REPO / Path(site.parcel_path).parent / "site.json"
        site_json = cand if cand.is_file() else None
    paths = build_terrain(parcel, lidar, args.out_dir, args.buffer_m, args.occluder_buffer_m, site_tags(site_json))
    for p in paths.values():
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
