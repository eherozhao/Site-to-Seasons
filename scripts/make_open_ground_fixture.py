"""Cut tests/fixtures/spheres_open.tif: where the demo parcel is open ground.

    python scripts/make_open_ground_fixture.py [--terrain build/terrain]

Reads The terrain step's dem.tif and dsm.tif for the Spheres parcel (python -m
s2s.terrain) and tests/fixtures/parcel_spheres.geojson, and writes a uint8
mask on the DEM grid, cropped to the parcel's bounding box plus 2 m:
1 = inside the parcel and DSM - DEM < 0.5 m (open ground), 0 = anything
else. tests/test_plan.py checks plans/demo.geojson against it, so the plan
test needs neither the 300 m occluder raster nor data/raw.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window, from_bounds

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from s2s.grid import FT_PER_M  # noqa: E402
from s2s.parcel import load_parcel  # noqa: E402

OUT = REPO / "tests" / "fixtures" / "spheres_open.tif"
PARCEL = REPO / "tests" / "fixtures" / "parcel_spheres.geojson"
OPEN_BELOW_M = 0.5
MARGIN_M = 2.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--terrain", type=Path, default=REPO / "build" / "terrain")
    a = ap.parse_args(argv)
    parcel = load_parcel(PARCEL).geometry
    with rasterio.open(a.terrain / "dem.tif") as d, rasterio.open(a.terrain / "dsm.tif") as s:
        west, south, east, north = parcel.buffer(MARGIN_M * FT_PER_M).bounds
        win = from_bounds(west, south, east, north, d.transform).round_offsets().round_lengths()
        win = Window(win.col_off, win.row_off, win.width, win.height)
        dem, dsm = d.read(1, window=win), s.read(1, window=win)
        transform = d.window_transform(win)
        profile = dict(
            driver="GTiff", width=dem.shape[1], height=dem.shape[0], count=1, dtype="uint8",
            crs=d.crs, transform=transform, compress="deflate",
        )
    inside = rasterize([(parcel, 1)], out_shape=dem.shape, transform=transform).astype(bool)
    with np.errstate(invalid="ignore"):
        open_ground = inside & ((dsm - dem) < OPEN_BELOW_M)
    with rasterio.open(OUT, "w", **profile) as out:
        out.write(open_ground.astype(np.uint8), 1)
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"{digest}  {OUT.relative_to(REPO)}  ({open_ground.sum() * 0.25:.0f} m2 open)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
