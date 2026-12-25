"""Parcel polygons: load a stored King County parcel and buffer it in metres.

    python -m s2s.parcel --address "2111 7th Ave, Seattle"

prints the parcel number, area and bounds of the stored polygon. Polygons are
pre-downloaded by scripts/fetch_data.py or cached by s2s.lookup; this module
never fetches.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from s2s import crs as crs_mod
from s2s.grid import CRS
from s2s.site import UnsupportedAddress, resolve

REPO = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Parcel:
    pin: str
    geometry: BaseGeometry  # in ``crs`` units (US survey feet or metres)
    crs: str = CRS
    address: str | None = None

    @property
    def unit_m(self) -> float:
        return crs_mod.unit_m(self.crs)

    @property
    def area_m2(self) -> float:
        return self.geometry.area * self.unit_m * self.unit_m

    def buffered_bounds(self, buffer_m: float) -> tuple[float, float, float, float]:
        """Bounding box of the parcel grown by ``buffer_m`` metres, in CRS units."""
        pad = buffer_m * crs_mod.per_m(self.crs)
        west, south, east, north = self.geometry.bounds
        return (west - pad, south - pad, east + pad, north + pad)


def _crs_name(fc: dict) -> str | None:
    return ((fc.get("crs") or {}).get("properties") or {}).get("name")


def load_parcel(path: str | Path) -> Parcel:
    """Read a one-feature GeoJSON FeatureCollection in one of the CRSs of
    s2s.crs (EPSG:2926, EPSG:2277 or EPSG:26910; the OGC URN form too)."""
    fc = json.loads(Path(path).read_text())
    name = _crs_name(fc)
    if not crs_mod.is_supported(name):
        raise ValueError(f"{path}: parcel must be in one of {crs_mod.SUPPORTED}, found {name!r}")
    features = fc.get("features") or []
    if len(features) != 1:
        raise ValueError(f"{path}: expected one parcel, found {len(features)} features")
    feature = features[0]
    geometry = shape(feature["geometry"])
    if geometry.geom_type not in ("Polygon", "MultiPolygon") or not geometry.is_valid:
        raise ValueError(f"{path}: parcel geometry must be a valid polygon")
    props = feature.get("properties") or {}
    return Parcel(pin=str(props.get("PIN", "")), geometry=geometry, crs=crs_mod.normalize(name),
                  address=props.get("address"))


def for_address(address: str, root: str | Path = REPO) -> Parcel:
    """The stored parcel for a fixed or looked-up address (X2: the address is the input)."""
    site = resolve(address, root=root)
    p = load_parcel(Path(root) / site.parcel_path)
    if p.pin != site.pin:
        raise ValueError(f"{site.parcel_path} holds PIN {p.pin}, expected {site.pin}")
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Show the stored parcel for an address.")
    ap.add_argument("--address", required=True)
    args = ap.parse_args(argv)
    try:
        p = for_address(args.address)
    except (UnsupportedAddress, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    summary = {
        "pin": p.pin,
        "address": p.address,
        "crs": p.crs,
        "area_m2": round(p.area_m2, 1),
        "bounds": [round(v, 2) for v in p.geometry.bounds],
    }
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
