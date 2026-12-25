"""Shadow masks -> sun-hours rasters and viewer images.

    python -m s2s.summarize
    python -m s2s.summarize --masks build/shade --out build/sun_hours [--strict]

Reads the ``shade_mMM_hHH.tif`` masks of s2s.shade (Month 1-12 x Hour 6-20)
and writes, on the masks' grid (decision D3):

* ``sun_hours_mMM.tif`` x 12: hours of direct sun per day on the 15th of the
  month, the sum of that month's masks (each sample stands for one hour).
* ``sun_hours_annual.tif``: the mean of the 12 monthly rasters, hours/day.
* ``sun_hours_mMM.png`` x 12 and ``sun_hours_annual.png``: RGBA on a fixed
  0-15 h colour scale, transparent where there is no surface.
* ``sun_hours.json``: lon/lat corners for a deck.gl BitmapLayer, EPSG:2926
  bounds, the colour scale and the file names.

A missing mask counts as shade and is reported (D5: a one-task local run
leaves most masks absent); ``--strict`` turns that into an error.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from s2s import calendar, shade
from s2s.grid import Grid, GridMismatch

REPO = Path(__file__).resolve().parents[1]
DEFAULT_MASKS = shade.DEFAULT_OUT
DEFAULT_OUT = REPO / "build" / "sun_hours"
NODATA = -9999.0
VMIN, VMAX = 0, len(calendar.HOURS)  # 15 samples a day
UNITS = "hours/day"
# Deep blue (no sun) to pale yellow (all day): readable over a basemap.
COLOUR_STOPS = [
    (0.00, (33, 30, 92)),
    (0.25, (59, 82, 139)),
    (0.50, (33, 145, 140)),
    (0.75, (94, 201, 98)),
    (1.00, (253, 231, 37)),
]
ALPHA = 255
JSON_NAME = "sun_hours.json"


class MissingMasks(RuntimeError):
    """Masks are missing and the caller asked for all of them."""


@dataclass
class Summary:
    monthly: dict[int, Path] = field(default_factory=dict)
    annual: Path | None = None
    meta: Path | None = None
    missing: list[tuple[int, int]] = field(default_factory=list)


def monthly_name(month: int, ext: str = "tif") -> str:
    return f"sun_hours_m{month:02d}.{ext}"


def annual_name(ext: str = "tif") -> str:
    return f"sun_hours_annual.{ext}"


def _read_mask(path: Path) -> tuple[np.ndarray, Grid, str]:
    """Band, grid and YEAR tag of one mask."""
    import rasterio

    with rasterio.open(path) as ds:
        return ds.read(1), Grid.from_raster(path), ds.tags().get("YEAR", "")


def _write_hours(path: Path, band: np.ndarray, grid: Grid, tags: dict) -> None:
    import rasterio

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        dtype="float32",
        count=1,
        width=grid.width,
        height=grid.height,
        crs=grid.crs,
        transform=grid.transform,
        nodata=NODATA,
        compress="deflate",
    ) as ds:
        ds.write(np.where(np.isnan(band), NODATA, band).astype(np.float32), 1)
        ds.set_band_description(1, "sun_hours")
        ds.update_tags(LAYER="sun_hours", UNITS=UNITS, **tags)


def colourize(hours: np.ndarray) -> np.ndarray:
    """(rows, cols) hours -> (rows, cols, 4) uint8 RGBA on the fixed scale."""
    t = np.clip((np.nan_to_num(hours, nan=0.0) - VMIN) / (VMAX - VMIN), 0.0, 1.0)
    xs = [s for s, _ in COLOUR_STOPS]
    rgba = np.zeros((*hours.shape, 4), dtype=np.uint8)
    for i in range(3):
        rgba[..., i] = np.rint(np.interp(t, xs, [c[i] for _, c in COLOUR_STOPS])).astype(np.uint8)
    rgba[..., 3] = np.where(np.isnan(hours), 0, ALPHA)
    return rgba


def write_png(path: Path, rgba: np.ndarray) -> None:
    """Minimal RGBA PNG writer (stdlib zlib), so no imaging library is needed."""
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[r].tobytes() for r in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    )


def corners_lonlat(grid: Grid) -> list[list[float]]:
    """Bottom-left, top-left, top-right, bottom-right, as deck.gl wants."""
    from pyproj import Transformer

    t = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True)
    w, s, e, n = grid.bounds
    return [list(t.transform(x, y)) for x, y in ((w, s), (w, n), (e, n), (e, s))]


def summarize(
    masks_dir: str | Path = DEFAULT_MASKS,
    out_dir: str | Path = DEFAULT_OUT,
    strict: bool = False,
) -> Summary:
    masks_dir, out = Path(masks_dir), Path(out_dir)
    grid: Grid | None = None
    sums: dict[int, np.ndarray] = {}
    hole: np.ndarray | None = None
    years: set[str] = set()
    total = len(calendar.MONTHS) * len(calendar.HOURS)
    paths = {(m, h): masks_dir / shade.mask_name(m, h) for m in calendar.MONTHS for h in calendar.HOURS}
    missing = [mh for mh, p in paths.items() if not p.is_file()]
    if len(missing) == total:
        raise MissingMasks(f"no masks in {masks_dir}")
    if missing and strict:
        raise MissingMasks(f"{len(missing)} of {total} masks missing in {masks_dir}")

    for (month, _hour), path in paths.items():
        if not path.is_file():
            continue
        band, g, year = _read_mask(path)
        if grid is None:
            grid = g
            hole = np.zeros(g.shape, dtype=bool)
        elif g != grid:
            raise GridMismatch(f"{path} is on {g}, other masks on {grid}")
        hole |= band == shade.NODATA
        sums[month] = sums.get(month, 0) + (band == shade.LIT).astype(np.float32)
        years.add(year)

    assert grid is not None and hole is not None
    if missing:
        print(
            f"warning: {len(missing)} of {total} masks missing in {masks_dir}; counted as shade",
            file=sys.stderr,
        )

    out.mkdir(parents=True, exist_ok=True)
    tags = {"YEAR": ",".join(sorted(y for y in years if y)), "MISSING_MASKS": str(len(missing))}
    result = Summary(missing=missing)
    monthly = []
    for month in calendar.MONTHS:
        hours = np.array(sums.get(month, np.zeros(grid.shape, dtype=np.float32)), dtype=np.float32)
        hours[hole] = np.nan
        monthly.append(hours)
        path = out / monthly_name(month)
        _write_hours(path, hours, grid, {**tags, "MONTH": str(month)})
        write_png(out / monthly_name(month, "png"), colourize(hours))
        result.monthly[month] = path
    annual = np.mean(monthly, axis=0).astype(np.float32)
    result.annual = out / annual_name()
    _write_hours(result.annual, annual, grid, {**tags, "MONTH": "annual mean"})
    write_png(out / annual_name("png"), colourize(annual))

    meta = {
        "crs": grid.crs,
        "bounds": list(grid.bounds),
        "corners_lonlat": corners_lonlat(grid),
        "width": grid.width,
        "height": grid.height,
        "pixel_m": grid.pixel_m,
        "units": UNITS,
        "vmin": VMIN,
        "vmax": VMAX,
        "colour_stops": [[s, list(c)] for s, c in COLOUR_STOPS],
        "year": tags["YEAR"],
        "images": {"annual": annual_name("png"), **{str(m): monthly_name(m, "png") for m in calendar.MONTHS}},
        "rasters": {"annual": annual_name(), **{str(m): monthly_name(m) for m in calendar.MONTHS}},
        "missing_masks": [list(mh) for mh in missing],
    }
    result.meta = out / JSON_NAME
    result.meta.write_text(json.dumps(meta, indent=2) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Shadow masks to monthly and annual sun-hours rasters.")
    ap.add_argument("--masks", type=Path, default=DEFAULT_MASKS, help="directory of shade_mMM_hHH.tif")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    ap.add_argument("--strict", action="store_true", help="fail if any of the 180 masks is missing")
    args = ap.parse_args(argv)
    try:
        result = summarize(args.masks, args.out, strict=args.strict)
    except MissingMasks as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(result.annual)
    print(result.meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
