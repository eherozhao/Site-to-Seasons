"""Record the King County responses that tests/test_lookup.py replays.

    python scripts/record_lookup_fixtures.py

Needs network; tests never run it. One request per file, through
s2s.lookup.get_json (same User-Agent as a real lookup). Writes
tests/fixtures/lookup/:

    geocode_good.json        "100 Dexter Ave N, Seattle"  -> score 100, Denny Park
    geocode_low.json         "100 Dexter Ave S, Seattle"  -> best 94.95, the N address
    geocode_none.json        "100 Dexter Ave N, Bellevue" -> no candidates
    parcels_good.json        parcel at the good address point
    parcels_none.json        a point in the Dexter Ave N roadway: no parcel
    parcels_boundary.json    a point on the edge parcels 0660000220 and 0660000215 share
    index.json               the query of each file
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from s2s import lookup as L  # noqa: E402

OUT = REPO / "tests" / "fixtures" / "lookup"

GEOCODES = {
    "geocode_good.json": "100 Dexter Ave N, Seattle",
    "geocode_low.json": "100 Dexter Ave S, Seattle",
    "geocode_none.json": "100 Dexter Ave N, Bellevue",
}
# EPSG:2926 feet. The roadway point is west of Denny Park; the boundary point
# is the midpoint of the north-west edge the Spheres parcel 0660000220 shares
# with parcel 0660000215.
POINTS = {
    "parcels_none.json": (1268100.0, 229500.0),
    "parcels_boundary.json": (1268918.1549931616, 228336.03853207082),
}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    index = {}
    for name, address in GEOCODES.items():
        data = L.get_json(L.GEOCODE_URL, L.geocode_params(address), "locator")
        (OUT / name).write_text(json.dumps(data, indent=1) + "\n")
        index[name] = {"url": L.GEOCODE_URL, "params": L.geocode_params(address)}
    good = L.parse_candidates(json.loads((OUT / "geocode_good.json").read_text()))[0]
    points = {"parcels_good.json": (good.x, good.y), **POINTS}
    for name, (x, y) in points.items():
        data = L.get_json(L.PARCELS_URL, L.parcel_params(x, y), "parcels")
        (OUT / name).write_text(json.dumps(data, indent=1) + "\n")
        index[name] = {"url": L.PARCELS_URL, "params": L.parcel_params(x, y)}
        pins = [f["properties"]["PIN"] for f in data.get("features", [])]
        print(f"{name}: {pins}")
    (OUT / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
