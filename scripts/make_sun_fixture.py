"""Cut tests/fixtures/spheres_sun_growing.tif: the parcel's growing-season sun.

    python scripts/make_sun_fixture.py [--sun-hours output/sun_hours]

Reads the monthly sun-hours rasters of the shade step (``python -m s2s.summarize``)
for the growing season, April to September, averages them (hours of direct
sun a day) and writes the mean as float32 on the grid of
tests/fixtures/spheres_open.tif (the parcel's bounding box plus 2 m), so the
plan tests and scripts/make_demo_plan.py read the parcel's sun without
output/ or the 300 m occluder raster.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import from_bounds

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from s2s import summarize, zones  # noqa: E402

OPEN = REPO / "tests" / "fixtures" / "spheres_open.tif"
OUT = REPO / "tests" / "fixtures" / "spheres_sun_growing.tif"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sun-hours", type=Path, default=REPO / "output" / "sun_hours")
    a = ap.parse_args(argv)
    with rasterio.open(OPEN) as ref:
        bounds, shape, transform, crs = ref.bounds, ref.shape, ref.transform, ref.crs
    bands = []
    for m in zones.GROWING_MONTHS:
        path = a.sun_hours / summarize.monthly_name(m)
        with rasterio.open(path) as r:
            win = from_bounds(*bounds, r.transform).round_offsets().round_lengths()
            band = r.read(1, window=win).astype(np.float64)
            if band.shape != shape or not r.window_transform(win).almost_equals(transform):
                raise SystemExit(f"{path}: not on the grid of {OPEN.name}")
            if r.nodata is not None:
                band[band == r.nodata] = np.nan
            bands.append(band)
    mean = np.mean(bands, axis=0).astype(np.float32)
    profile = dict(driver="GTiff", width=shape[1], height=shape[0], count=1, dtype="float32",
                   crs=crs, transform=transform, compress="deflate", nodata=-1.0)
    with rasterio.open(OUT, "w", **profile) as out:
        out.write(np.where(np.isnan(mean), -1.0, mean).astype(np.float32), 1)
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"{digest}  {OUT.relative_to(REPO)}  (months {zones.GROWING_MONTHS[0]}-{zones.GROWING_MONTHS[-1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
