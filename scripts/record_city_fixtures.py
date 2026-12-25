"""Record the Austin and Vancouver responses that tests/test_lookup_cities.py replays.

    python scripts/record_city_fixtures.py

Needs network; tests never run it. One request per file, through
s2s.lookup.get_json (same User-Agent and parameters as a real lookup).
Writes tests/fixtures/lookup_cities/:

    austin_geocode.json      "1600 E 6th St, Austin"      City of Austin locator, EPSG:2277
    austin_parcels.json      TCAD parcel at that point
    vancouver_geocode.json   "2290 W 4th Ave, Vancouver"  BC Address Geocoder, EPSG:26910
    vancouver_parcels.json   City of Vancouver parcel at that point
    vancouver_lidarbc.json   LidarBC tiles under the parcel + 310 m
    index.json               the URL and query of each file
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from s2s import geo, sources  # noqa: E402
from s2s import lookup as L  # noqa: E402

OUT = REPO / "tests" / "fixtures" / "lookup_cities"
AUSTIN = "1600 E 6th St, Austin"
VANCOUVER = "2290 W 4th Ave, Vancouver"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    index = {}

    def rec(name, url, params, what):
        data = L.get_json(url, params, what)
        (OUT / name).write_text(json.dumps(data, indent=1) + "\n")
        index[name] = {"url": url, "params": params}
        return data

    a = L.best_candidate(AUSTIN, L.parse_candidates(
        rec("austin_geocode.json", sources.AUSTIN.geocoder.url, L.austin_geocode_params(AUSTIN), "COA")))
    rec("austin_parcels.json", sources.AUSTIN.parcels.url, L.austin_parcel_params(a.x, a.y), "TCAD")

    v = L.best_candidate(VANCOUVER, L.parse_bc_candidates(
        rec("vancouver_geocode.json", sources.VANCOUVER.geocoder.url, L.vancouver_geocode_params(VANCOUVER), "BC")))
    lon, lat = geo.to_lonlat(v.x, v.y, "EPSG:26910")
    data = rec("vancouver_parcels.json", sources.VANCOUVER.parcels.url, L.vancouver_parcel_params(lon, lat), "CoV")
    feat = L.pick_parcel(L.vancouver_features(data), v.x, v.y, None, "site_id")
    bounds = L.lidar_bounds(feat["geometry"], L.FETCH_BUFFER_M, "EPSG:26910")
    rec("vancouver_lidarbc.json", sources.VANCOUVER.lidar.url, L.lidarbc_params(bounds), "LidarBC")

    (OUT / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    print(f"Austin {a.address} ({a.score}); Vancouver {v.address} ({v.score}) -> {feat['properties']['site_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
