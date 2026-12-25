"""One-time download of the demo parcels and their LiDAR into data/raw/.

Run this once before the demo, on a machine with network access:

    python scripts/fetch_data.py            # both sites
    python scripts/fetch_data.py --site spheres

Nothing in s2s/ or tests/ calls this script, and nothing fetches live on
stage. It writes, per site:

    data/raw/<dir>/parcel.geojson   King County parcel polygon, EPSG:2926
    data/raw/<dir>/tile.laz         2021 King County LiDAR, EPSG:2926 horizontal
                                    (US survey feet), Z in metres (NAVD88)

and prints the sha256 of each file for data/README.md.

Sources:
  * Parcels: King County GIS, Property/KingCo_Parcels MapServer layer 0.
  * Addresses: King County GIS, Address/KingCo_ParcelAddress_locator.
  * LiDAR: USGS 3DEP Entwine Point Tile "WA_KingCo_1_2021" on the
    usgs-lidar-public bucket (the 2021 King County acquisition).

The service URLs, the HTTP rules and the LiDAR clip live in s2s.lookup, which
looks up any other King County address the same way.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from s2s.lookup import (  # noqa: E402  (one copy of the service URLs and HTTP rules)
    FETCH_BUFFER_M,
    GEOCODE_URL,
    PARCELS_URL,
    fetch_lidar as _fetch_lidar,
    get_json,
    geocode_params,
    parse_candidates,
    sha256,
)
from s2s.site import SITES, Site  # noqa: E402


def lookup_pin(address: str) -> str:
    candidates = parse_candidates(get_json(GEOCODE_URL, geocode_params(address), "King County address locator"))
    if not candidates or candidates[0].score < 95 or not candidates[0].pin:
        raise SystemExit(f"no confident King County match for {address!r}")
    return candidates[0].pin


def fetch_parcel(site: Site) -> dict:
    pin = lookup_pin(site.address)
    if pin != site.pin:
        raise SystemExit(f"{site.address!r} now resolves to PIN {pin}, expected {site.pin}")
    data = get_json(
        PARCELS_URL,
        {
            "where": f"PIN='{pin}'",
            "outFields": "PIN,MAJOR,MINOR",
            "outSR": 2926,
            "f": "geojson",
        },
        "King County parcels",
    )
    if len(data.get("features", [])) != 1:
        raise SystemExit(f"expected one parcel for PIN {pin}")
    feature = data["features"][0]
    feature["properties"].update({"address": site.address, "site": site.key})
    return {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "EPSG:2926"}},
        "features": [feature],
    }


def fetch_lidar(parcel_fc: dict, out: Path) -> None:
    count = _fetch_lidar(parcel_fc["features"][0]["geometry"], out, FETCH_BUFFER_M)
    print(f"  {out.relative_to(REPO)}: {count} points")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", choices=sorted(SITES), action="append")
    args = ap.parse_args(argv)
    for key in args.site or sorted(SITES):
        site = SITES[key]
        parcel_path = REPO / site.parcel_path
        lidar_path = REPO / site.lidar_path
        parcel_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"{site.key}: {site.address} (PIN {site.pin})")
        fc = fetch_parcel(site)
        parcel_path.write_text(json.dumps(fc, indent=1) + "\n")
        fetch_lidar(fc, lidar_path)
        for p in (parcel_path, lidar_path):
            print(f"  sha256 {sha256(p)}  {p.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
