"""Building footprints and street centrelines round a site.

    python -m s2s.footprints --address "2111 7th Ave, Seattle"     # a fixed or cached site
    python -m s2s.footprints --address austin-0219160515 --refresh

The render draws the neighbourhood from these instead of the draped LiDAR
surface: each footprint becomes a building (s2s.neighbourhood), the
centrelines become streets and sidewalks. They are fetched once, for the
occluder extent (parcel + 300 m, decision D1, plus the same 10 m margin as
the LiDAR clip), and cached next to the site's parcel.geojson:

* ``buildings.geojson``: Polygons in the site's CRS, ``source`` and ``id``.
* ``streets.geojson``: LineStrings in the site's CRS, ``kind`` (highway,
  arterial, local, alley) and ``name``.
* ``context.json``: the services, licences, feature counts, fetch date and
  sha256 of both files.

=========  =============================================  ============================================
city       footprints                                     centrelines
=========  =============================================  ============================================
seattle    City of Seattle Building Outlines 2023         City of Seattle Street Network Database
austin     City of Austin building footprints 2017        City of Austin street centerline segments
vancouver  City of Vancouver Building Footprints 2015     City of Vancouver public streets and lanes
=========  =============================================  ============================================

When a city layer fails (an HTTP error or no feature at all), OpenStreetMap
(Overpass API, ODbL) stands in for it. No API keys. s2s.lookup runs this
after caching a new site; this module, s2s.lookup and scripts/fetch_data.py
are the only code that touches the network.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from s2s import crs as crs_mod
from s2s import geo
from s2s import sources as src_table

REPO = Path(__file__).resolve().parents[1]
BUILDINGS_FILE = "buildings.geojson"
STREETS_FILE = "streets.geojson"
CONTEXT_FILE = "context.json"
BUFFER_M = 310.0  # the occluder extent (300 m) + 10 m, as the LiDAR clip
PAGE = 1000  # ArcGIS features per request (every layer here allows at least 1000)
MAX_PAGES = 40
KINDS = ("highway", "arterial", "local", "alley")


class ContextFailed(RuntimeError):
    """Neither the city layer nor OpenStreetMap answered."""


@dataclass(frozen=True)
class Layer:
    name: str
    url: str
    licence: str
    api: str  # "arcgis" (FeatureServer query) or "ods" (Opendatasoft exports)
    fields: str = "*"


OSM = Layer(
    "OpenStreetMap (Overpass API)",
    "https://overpass-api.de/api/interpreter",
    "Open Database Licence (ODbL) 1.0; attribution: (c) OpenStreetMap contributors",
    "overpass",
)
OVERPASS_MIRRORS = (
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)

SEATTLE_NOTE = "City of Seattle open data; no warranty; attribution: City of Seattle"
AUSTIN_NOTE = (
    "City of Austin open data (Communications and Technology Management); for informational purposes, "
    "no warranty; attribution: City of Austin"
)
VANCOUVER_NOTE = "Open Government Licence - Vancouver; attribution: City of Vancouver"

BUILDINGS: dict[str, Layer] = {
    "seattle": Layer(
        "City of Seattle Building Outlines 2023",
        "https://services.arcgis.com/ZOyb2t4B0UYuYNYH/arcgis/rest/services/Building_Outlines_2023/FeatureServer/0/query",
        SEATTLE_NOTE,
        "arcgis",
        "OBJECTID",
    ),
    "austin": Layer(
        "City of Austin building footprints 2017 (UTILITIESCOMMUNICATION_building_footprints_2017)",
        "https://services.arcgis.com/0L95CJ0VTaxqcmED/ArcGIS/rest/services/"
        "UTILITIESCOMMUNICATION_building_footprints_2017/FeatureServer/0/query",
        AUSTIN_NOTE,
        "arcgis",
        "OBJECTID",
    ),
    "vancouver": Layer(
        "City of Vancouver Building Footprints 2015",
        "https://opendata.vancouver.ca/api/explore/v2.1/catalog/datasets/building-footprints-2015/exports/geojson",
        VANCOUVER_NOTE,
        "ods",
    ),
}
STREETS: dict[str, tuple[Layer, ...]] = {
    "seattle": (
        Layer(
            "City of Seattle Street Network Database (SND)",
            "https://services.arcgis.com/ZOyb2t4B0UYuYNYH/arcgis/rest/services/Street_Network_Database_SND/FeatureServer/0/query",
            SEATTLE_NOTE,
            "arcgis",
            "SND_FEACODE,SEGMENT_TYPE,ARTERIAL_CODE,ORD_STNAME_CONCAT",
        ),
    ),
    "austin": (
        Layer(
            "City of Austin street centerline (TRANSPORTATION_street_segment)",
            "https://services.arcgis.com/0L95CJ0VTaxqcmED/ArcGIS/rest/services/TRANSPORTATION_street_segment/FeatureServer/0/query",
            AUSTIN_NOTE,
            "arcgis",
            "ROAD_CLASS,FULL_STREET_NAME",
        ),
    ),
    "vancouver": (
        Layer(
            "City of Vancouver public streets",
            "https://opendata.vancouver.ca/api/explore/v2.1/catalog/datasets/public-streets/exports/geojson",
            VANCOUVER_NOTE,
            "ods",
        ),
        Layer(
            "City of Vancouver lanes",
            "https://opendata.vancouver.ca/api/explore/v2.1/catalog/datasets/lanes/exports/geojson",
            VANCOUVER_NOTE,
            "ods",
        ),
    ),
}


# --- extent -------------------------------------------------------------------------


def extent(geometry: dict, crs: str, buffer_m: float = BUFFER_M) -> tuple[float, float, float, float]:
    """(west, south, east, north) in ``crs`` units: the parcel's box + ``buffer_m``."""
    xs, ys = [], []

    def walk(c):
        if c and isinstance(c[0], (int, float)):
            xs.append(float(c[0]))
            ys.append(float(c[1]))
        else:
            for k in c:
                walk(k)

    walk(geometry["coordinates"])
    pad = buffer_m * crs_mod.per_m(crs)
    return (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)


def lonlat_box(bounds, crs: str) -> tuple[float, float, float, float]:
    """(west, south, east, north) in degrees round a projected box."""
    w, s, e, n = bounds
    pts = [geo.to_lonlat(x, y, crs) for x in (w, e) for y in (s, n)]
    return (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))


# --- requests -----------------------------------------------------------------------


def arcgis_params(bounds, crs: str, fields: str, offset: int = 0) -> dict:
    w, s, e, n = bounds
    wkid = crs.split(":")[1]
    return {
        "where": "1=1",
        "geometry": f"{w},{s},{e},{n}",
        "geometryType": "esriGeometryEnvelope",
        "inSR": wkid,
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": fields,
        "returnGeometry": "true",
        "outSR": wkid,
        "resultOffset": offset,
        "resultRecordCount": PAGE,
        "orderByFields": "OBJECTID",
        "f": "geojson",
    }


def ods_params(box_lonlat) -> dict:
    w, s, e, n = box_lonlat
    return {"where": f"in_bbox(geom, {s:.6f}, {w:.6f}, {n:.6f}, {e:.6f})"}


def overpass_query(box_lonlat, what: str) -> str:
    w, s, e, n = box_lonlat
    bb = f"{s:.6f},{w:.6f},{n:.6f},{e:.6f}"
    if what == "buildings":
        body = f'way["building"]({bb});relation["building"]["type"="multipolygon"]({bb});'
    else:
        body = f'way["highway"]({bb});'
    return f"[out:json][timeout:90];({body});out geom;"


def _get_json(url: str, params: dict, what: str) -> dict:
    from s2s import lookup

    return lookup.get_json(url, params, what)


def fetch_arcgis(layer: Layer, bounds, crs: str, get=_get_json) -> list[dict]:
    """Every feature of ``layer`` in ``bounds``, page by page; GeoJSON in ``crs``."""
    feats: list[dict] = []
    for page in range(MAX_PAGES):
        data = get(layer.url, arcgis_params(bounds, crs, layer.fields, page * PAGE), layer.name)
        got = data.get("features") or []
        feats.extend(got)
        more = data.get("exceededTransferLimit") or (data.get("properties") or {}).get(
            "exceededTransferLimit"
        )
        if not more or not got:
            return feats
    raise ContextFailed(f"{layer.name}: more than {MAX_PAGES * PAGE} features in the extent")


def _project(coords, crs: str):
    if coords and isinstance(coords[0], (int, float)):
        x, y = geo.from_lonlat(coords[0], coords[1], crs)
        return [round(x, 3), round(y, 3)]
    return [_project(c, crs) for c in coords]


def fetch_ods(layer: Layer, bounds, crs: str, get=_get_json) -> list[dict]:
    """The Opendatasoft export of ``layer`` in the extent, projected to ``crs``."""
    data = get(layer.url, ods_params(lonlat_box(bounds, crs)), layer.name)
    out = []
    for f in data.get("features") or []:
        g = f.get("geometry") or {}
        if not g.get("coordinates"):
            continue
        out.append(
            {
                "type": "Feature",
                "properties": f.get("properties") or {},
                "geometry": {"type": g["type"], "coordinates": _project(g["coordinates"], crs)},
            }
        )
    return out


def parse_overpass(data: dict, crs: str, what: str) -> list[dict]:
    """Overpass ``out geom`` elements as GeoJSON features in ``crs``: closed
    building ways (and the outer ways of building relations) as Polygons,
    highway ways as LineStrings with their ``highway`` and ``service`` tags."""
    out = []
    for el in data.get("elements") or []:
        tags = el.get("tags") or {}
        if el.get("type") == "way" and el.get("geometry"):
            ring = [[p["lon"], p["lat"]] for p in el["geometry"]]
            if what == "buildings":
                if len(ring) >= 4 and ring[0] == ring[-1]:
                    out.append(
                        {
                            "type": "Feature",
                            "properties": {"osm_id": el.get("id")},
                            "geometry": {"type": "Polygon", "coordinates": _project([ring], crs)},
                        }
                    )
            elif len(ring) >= 2:
                props = {k: tags.get(k) for k in ("highway", "service", "name")}
                out.append(
                    {
                        "type": "Feature",
                        "properties": props,
                        "geometry": {"type": "LineString", "coordinates": _project(ring, crs)},
                    }
                )
        elif el.get("type") == "relation" and what == "buildings":
            for m in el.get("members") or []:
                g = m.get("geometry")
                if m.get("role") == "outer" and g and len(g) >= 4 and g[0] == g[-1]:
                    ring = [[p["lon"], p["lat"]] for p in g]
                    out.append(
                        {
                            "type": "Feature",
                            "properties": {"osm_id": el.get("id")},
                            "geometry": {"type": "Polygon", "coordinates": _project([ring], crs)},
                        }
                    )
    return out


def fetch_overpass(bounds, crs: str, what: str, get=_get_json) -> list[dict]:
    query = overpass_query(lonlat_box(bounds, crs), what)
    last = None
    for url in OVERPASS_MIRRORS:
        try:
            return parse_overpass(get(url, {"data": query}, f"{OSM.name} {what}"), crs, what)
        except Exception as exc:  # noqa: BLE001 - try the next mirror
            last = exc
    raise ContextFailed(f"{OSM.name}: {last}")


# --- normalising --------------------------------------------------------------------


def _polygons(geometry: dict):
    t = (geometry or {}).get("type")
    if t == "Polygon":
        yield geometry["coordinates"]
    elif t == "MultiPolygon":
        yield from geometry["coordinates"]


def buildings_collection(features: list[dict], crs: str, source: str) -> dict:
    """One Polygon per footprint part, outer ring and holes, in ``crs``."""
    out = []
    for i, f in enumerate(features):
        for j, rings in enumerate(_polygons(f.get("geometry"))):
            rings = [
                [[round(float(x), 3), round(float(y), 3)] for x, y, *_ in r] for r in rings if len(r) >= 4
            ]
            if rings:
                out.append(
                    {
                        "type": "Feature",
                        "properties": {"id": f"{i}.{j}", "source": source},
                        "geometry": {"type": "Polygon", "coordinates": rings},
                    }
                )
    return {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": crs}},
        "features": out,
    }


def street_kind(props: dict, city: str) -> str | None:
    """highway, arterial, local, alley, or None for what is not a street for
    cars (rail, trails, stairs, walkways, driveways)."""
    p = props or {}
    if "highway" in p and p.get("highway") is not None:  # OpenStreetMap
        h = p["highway"]
        if h in ("motorway", "trunk", "motorway_link", "trunk_link"):
            return "highway"
        if h in ("primary", "secondary", "tertiary", "primary_link", "secondary_link", "tertiary_link"):
            return "arterial"
        if h in ("residential", "unclassified", "living_street"):
            return "local"
        if h == "service" and p.get("service") == "alley":
            return "alley"
        return None
    if city == "seattle":
        seg, art, fea = p.get("SEGMENT_TYPE"), p.get("ARTERIAL_CODE"), p.get("SND_FEACODE")
        if seg == 5:
            return "alley"
        if seg in (3, 4) or fea in (9, 13) or art in (4, 5):
            return "highway"
        if seg not in (1, 2, 15, None):
            return None
        return "arterial" if art == 1 or fea == 5 else "local"
    if city == "austin":
        rc = p.get("ROAD_CLASS")
        if rc == 1:
            return "highway"
        if rc in (2, 4, 5):
            return "arterial"
        if rc == 11:
            return "alley"
        if rc in (0, 6, 8, 9, 10, 14, 15, None):
            return "local"
        return None
    if city == "vancouver":
        if p.get("_lane"):
            return "alley"
        use = p.get("streetuse")
        if use in ("Arterial", "Secondary Arterial"):
            return "arterial"
        if use in ("Collector", "Residential", None):
            return "local"
        return None
    return "local"


def _name(p: dict) -> str:
    for k in ("ORD_STNAME_CONCAT", "FULL_STREET_NAME", "hblock", "std_street", "name"):
        if p.get(k):
            return str(p[k])
    return ""


def streets_collection(features: list[dict], crs: str, city: str) -> dict:
    out = []
    for f in features:
        props = f.get("properties") or {}
        kind = street_kind(props, city)
        g = f.get("geometry") or {}
        if g.get("type") == "LineString":
            lines = [g["coordinates"]]
        elif g.get("type") == "MultiLineString":
            lines = g["coordinates"]
        else:
            lines = []
        if kind is None:
            continue
        for line in lines:
            if len(line) >= 2:
                out.append(
                    {
                        "type": "Feature",
                        "properties": {"kind": kind, "name": _name(props)},
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [[round(float(x), 3), round(float(y), 3)] for x, y, *_ in line],
                        },
                    }
                )
    return {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": crs}},
        "features": out,
    }


# --- fetch and cache ----------------------------------------------------------------


def _fetch(layer: Layer, bounds, crs: str, get) -> list[dict]:
    return (
        fetch_arcgis(layer, bounds, crs, get) if layer.api == "arcgis" else fetch_ods(layer, bounds, crs, get)
    )


def fetch_buildings(city: str, bounds, crs: str, get=_get_json, log=print) -> tuple[dict, Layer]:
    layer = BUILDINGS.get(city)
    feats: list[dict] = []
    if layer is not None:
        try:
            feats = _fetch(layer, bounds, crs, get)
        except Exception as exc:  # noqa: BLE001 - fall back to OpenStreetMap
            log(f"s2s footprints: {layer.name} failed ({exc}); trying OpenStreetMap")
            feats = []
    if not feats:
        layer = OSM
        feats = fetch_overpass(bounds, crs, "buildings", get)
    return buildings_collection(feats, crs, layer.name), layer


def fetch_streets(city: str, bounds, crs: str, get=_get_json, log=print) -> tuple[dict, list[Layer]]:
    layers = list(STREETS.get(city, ()))
    feats: list[dict] = []
    used: list[Layer] = []
    try:
        for layer in layers:
            got = _fetch(layer, bounds, crs, get)
            if "lanes" in layer.url:
                for f in got:
                    f.setdefault("properties", {})["_lane"] = True
            feats.extend(got)
            used.append(layer)
    except Exception as exc:  # noqa: BLE001 - fall back to OpenStreetMap
        log(f"s2s footprints: {layers[len(used)].name} failed ({exc}); trying OpenStreetMap")
        feats, used = [], []
    fc = streets_collection(feats, crs, city)
    if not fc["features"]:
        fc = streets_collection(fetch_overpass(bounds, crs, "streets", get), crs, city)
        used = [OSM]
    return fc, used


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_context(
    site_dir: str | Path,
    parcel_geometry: dict,
    crs: str,
    city: str,
    get=_get_json,
    today: date | None = None,
    log=print,
    buffer_m: float = BUFFER_M,
) -> Path:
    """Fetch and write buildings.geojson, streets.geojson and context.json
    into ``site_dir``; return the context.json path."""
    site_dir = Path(site_dir)
    site_dir.mkdir(parents=True, exist_ok=True)
    crs = crs_mod.normalize(crs) or crs
    bounds = extent(parcel_geometry, crs, buffer_m)
    buildings, b_layer = fetch_buildings(city, bounds, crs, get, log)
    streets, s_layers = fetch_streets(city, bounds, crs, get, log)
    paths = {"buildings": site_dir / BUILDINGS_FILE, "streets": site_dir / STREETS_FILE}
    paths["buildings"].write_text(json.dumps(buildings) + "\n")
    paths["streets"].write_text(json.dumps(streets) + "\n")
    rec = {
        "crs": crs,
        "city": city,
        "extent": [round(v, 2) for v in bounds],
        "buffer_m": buffer_m,
        "buildings": {
            "file": BUILDINGS_FILE,
            "count": len(buildings["features"]),
            "source": b_layer.name,
            "url": b_layer.url,
            "licence": b_layer.licence,
        },
        "streets": {
            "file": STREETS_FILE,
            "count": len(streets["features"]),
            "source": "; ".join(s.name for s in s_layers),
            "url": [s.url for s in s_layers],
            "licence": "; ".join(sorted({s.licence for s in s_layers})),
        },
        "sha256": {p.name: _sha256(p) for p in paths.values()},
        "fetched": (today or date.today()).isoformat(),
    }
    out = site_dir / CONTEXT_FILE
    out.write_text(json.dumps(rec, indent=1) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    from s2s.parcel import load_parcel
    from s2s.site import UnsupportedAddress, resolve

    ap = argparse.ArgumentParser(description="Fetch building footprints and streets round a site.")
    ap.add_argument("--address", required=True, help="a fixed or looked-up site: address, PIN or key")
    ap.add_argument("--refresh", action="store_true", help="fetch again even if cached")
    a = ap.parse_args(argv)
    try:
        site = resolve(a.address, root=REPO)
    except UnsupportedAddress as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    parcel_path = REPO / site.parcel_path
    site_dir = parcel_path.parent
    if (site_dir / CONTEXT_FILE).is_file() and not a.refresh:
        print(site_dir / CONTEXT_FILE)
        return 0
    parcel = load_parcel(parcel_path)
    geom = json.loads(parcel_path.read_text())["features"][0]["geometry"]
    city = src_table.city(site.city).key
    try:
        out = write_context(site_dir, geom, parcel.crs, city)
    except Exception as exc:  # noqa: BLE001 - say what failed
        print(f"error: {exc}", file=sys.stderr)
        return 1
    rec = json.loads(out.read_text())
    print(
        f"{rec['buildings']['count']} buildings ({rec['buildings']['source']}), "
        f"{rec['streets']['count']} streets ({rec['streets']['source']}) -> {site_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
