"""Cut the scene-build test fixtures: the terrain step's rasters over the fixture tile.

    python scripts/make_scene_fixtures.py

Runs s2s.terrain on tests/fixtures/tile.laz and mini_parcel.geojson with the
buffers shrunk to fit the 45 m tile (5 m for dem/dsm, 15 m for the occluders)
and writes tests/fixtures/terrain/{dem,dsm,dsm_occluders,dem_occluders}.tif, so
the scene tests read real the terrain step output without PDAL.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from s2s.terrain import build_terrain  # noqa: E402

FIXTURES = REPO / "tests" / "fixtures"
OUT = FIXTURES / "terrain"
BUFFER_M = 5.0
OCCLUDER_BUFFER_M = 15.0


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        paths = build_terrain(
            FIXTURES / "mini_parcel.geojson",
            FIXTURES / "tile.laz",
            Path(tmp),
            buffer_m=BUFFER_M,
            occluder_buffer_m=OCCLUDER_BUFFER_M,
        )
        for path in paths.values():
            shutil.copyfile(path, OUT / path.name)
    for p in sorted(OUT.iterdir()):
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        print(f"{digest}  {p.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
