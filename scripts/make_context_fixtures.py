"""Record the footprint and street fixtures.

    python scripts/make_context_fixtures.py

Writes tests/fixtures/context/:

* ``recorded.json``: real responses of the city layers (and OpenStreetMap)
  for small boxes, keyed by request, so tests/test_footprints.py replays
  s2s.footprints offline;
* ``buildings.geojson`` and ``streets.geojson``: s2s.footprints' output over
  the scene fixture (tests/fixtures/terrain), for the scene tests.

Needs the network; run it once and commit the output.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from s2s import footprints as fp  # noqa: E402
from s2s import lookup  # noqa: E402
from s2s.grid import Grid  # noqa: E402

OUT = REPO / "tests" / "fixtures" / "context"
# Small boxes (west, south, east, north) round real sites, in each city's CRS.
BOXES = {
    "seattle": ((1268900.0, 228300.0, 1269030.0, 228430.0), "EPSG:2926"),  # the scene fixture, Spheres block
    "austin": ((3127300.0, 10082280.0, 3127450.0, 10082430.0), "EPSG:2277"),  # 4612 Berkman Dr
    "vancouver": ((492760.0, 5456480.0, 492830.0, 5456550.0), "EPSG:26910"),  # 251 E 11th Ave
}


COORD_DIGITS = 7  # decimals kept in recorded floats: 1 cm in lon/lat, so no long digit run looks like an account ID


def rounded(v):
    """``v`` with every float rounded to COORD_DIGITS decimals."""
    if isinstance(v, float):
        return round(v, COORD_DIGITS)
    if isinstance(v, list):
        return [rounded(x) for x in v]
    if isinstance(v, dict):
        return {k: rounded(x) for k, x in v.items()}
    return v


def key(url: str, params: dict) -> str:
    h = hashlib.sha256((url + "?" + json.dumps(params, sort_keys=True)).encode()).hexdigest()[:16]
    return "-".join(h[i : i + 4] for i in range(0, 16, 4))  # groups of 4: no digit run reads as an account ID


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    recorded: dict[str, dict] = {}

    def get(url, params, what):
        data = lookup.get_json(url, params, what)
        data = rounded(data)
        recorded[key(url, params)] = {"url": url, "what": what, "response": data}
        return data

    for city, (box, crs) in BOXES.items():
        fp.fetch_buildings(city, box, crs, get)
        fp.fetch_streets(city, box, crs, get)
        print(city, "recorded")
    try:
        fp.fetch_overpass(BOXES["austin"][0], "EPSG:2277", "buildings", get)
        print("osm recorded")
    except fp.ContextFailed as exc:
        print(f"osm not recorded: {exc}")
    (OUT / "recorded.json").write_text(json.dumps(recorded, sort_keys=True, indent=0) + "\n")

    grid = Grid.from_raster(REPO / "tests" / "fixtures" / "terrain" / "dsm_occluders.tif")
    w, s, e, n = grid.bounds
    pad = 20.0
    box = (w - pad, s - pad, e + pad, n + pad)
    b, layer = fp.fetch_buildings("seattle", box, grid.crs)
    st, _ = fp.fetch_streets("seattle", box, grid.crs)
    (OUT / "buildings.geojson").write_text(json.dumps(b) + "\n")
    (OUT / "streets.geojson").write_text(json.dumps(st) + "\n")
    for p in sorted(OUT.iterdir()):
        print(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
