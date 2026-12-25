"""Cut the checked-in test fixtures from data/raw/ (run after fetch_data.py).

    python scripts/make_fixtures.py

Writes:
    tests/fixtures/tile.laz              45 m x 45 m of the Spheres LiDAR clip,
                                         chosen to hold both tall cells (the
                                         Spheres, street trees, a tower edge)
                                         and open ground
    tests/fixtures/mini_parcel.geojson   a synthetic 10 m x 10 m "parcel" at
                                         the centre of that window
    tests/fixtures/parcel_spheres.geojson  copy of the real demo parcel polygon
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from s2s.grid import CRS, FT_PER_M  # noqa: E402
from s2s.site import SITES  # noqa: E402

FIXTURES = REPO / "tests" / "fixtures"
# South-west corner of the window, EPSG:2926 feet; picked by scanning the clip
# for the 45 m square with the most tall cells and ground-only cells.
WINDOW_WEST = 1268890.09
WINDOW_SOUTH = 228288.99
WINDOW_M = 45.0
MINI_PARCEL_M = 10.0


def main() -> int:
    import pdal

    site = SITES["spheres"]
    size = WINDOW_M * FT_PER_M
    east, north = WINDOW_WEST + size, WINDOW_SOUTH + size
    FIXTURES.mkdir(parents=True, exist_ok=True)
    tile = FIXTURES / "tile.laz"
    pipeline = [
        str(REPO / site.lidar_path),
        {"type": "filters.crop", "bounds": f"([{WINDOW_WEST}, {east}], [{WINDOW_SOUTH}, {north}])"},
        {
            "type": "writers.las",
            "filename": str(tile),
            "compression": "laszip",
            "a_srs": CRS,
            "forward": "all",
        },
    ]
    count = pdal.Pipeline(json.dumps(pipeline)).execute()
    print(f"{tile.relative_to(REPO)}: {count} points")

    cx, cy = (WINDOW_WEST + east) / 2, (WINDOW_SOUTH + north) / 2
    half = MINI_PARCEL_M * FT_PER_M / 2
    ring = [
        [cx - half, cy - half],
        [cx + half, cy - half],
        [cx + half, cy + half],
        [cx - half, cy + half],
        [cx - half, cy - half],
    ]
    mini = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": CRS}},
        "features": [
            {
                "type": "Feature",
                "properties": {"PIN": "FIXTURE", "site": "fixture"},
                "geometry": {"type": "Polygon", "coordinates": [ring]},
            }
        ],
    }
    (FIXTURES / "mini_parcel.geojson").write_text(json.dumps(mini, indent=1) + "\n")
    shutil.copyfile(REPO / site.parcel_path, FIXTURES / "parcel_spheres.geojson")

    for p in sorted(FIXTURES.iterdir()):
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        print(f"  sha256 {digest}  {p.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
