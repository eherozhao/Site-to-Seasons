"""Look up a street address in Seattle, Austin or Vancouver BC and cache it as a site.

    python -m s2s.lookup --address "100 Dexter Ave N, Seattle"
    python -m s2s.lookup --city austin --address "1600 E 6th St, Austin"
    python -m s2s.lookup --city vancouver --address "2290 W 4th Ave, Vancouver"
    python -m s2s.lookup --address "..." --no-lidar     # parcel only, no LiDAR
    python -m s2s.lookup --address "..." --refresh      # fetch again even if cached

Each city's services, CRS and time zone are in s2s.sources. The
King County path is described below; Austin uses the same ArcGIS calls
against the City of Austin locator, the TCAD parcel layer and the Texas
Central 3DEP EPT in EPSG:2277. Vancouver geocodes with the BC Address
Geocoder (straight to EPSG:26910), takes the parcel from the City of
Vancouver's open data (Opendatasoft API) and clips whole LidarBC LAZ tiles,
cached once in data/raw/cache/lidarbc/. Sites outside Seattle are cached as
``data/raw/sites/<city>-<PIN>/``.

Three steps, one request each to King County's public ArcGIS services:

1. Geocode with the ``KingCo_ParcelAddress_locator`` GeocodeServer
   (findAddressCandidates, up to 5 candidates, EPSG:2926). The best candidate
   must score at least ``MIN_SCORE``; below that the lookup fails and lists
   the top candidates so the user can pick one and run again.
2. Query the ``KingCo_Parcels`` layer for the parcel that holds the point. A
   point on a shared boundary touches several parcels: the one whose interior
   holds the point wins, then the locator's own PIN; otherwise it fails.
3. Clip the USGS 3DEP EPT ``WA_KingCo_1_2021`` to parcel + 310 m (the
   occluder extent of decision D1, 300 m, plus a 10 m margin), with PDAL.
   PDAL reads the EPT octree in many range requests; that step is one PDAL
   pipeline, not one HTTP request.

and writes ``data/raw/sites/<PIN>/``: ``parcel.geojson`` (EPSG:2926),
``tile.laz`` and ``site.json`` (address, PIN, centroid lat/lon, source URLs,
fetch date, sha256 of both files). data/raw/ is git-ignored. s2s.site
resolves the cached site by address or PIN with no network.

After the LiDAR, s2s.footprints fetches the building footprints and street
centrelines of the same extent. This
module, s2s.footprints and scripts/fetch_data.py are the only code that
touches the network. No API keys; every request names the project in its User-Agent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from s2s import crs as crs_mod
from s2s import geo
from s2s import sources as src_table
from s2s.grid import CRS
from s2s.site import SITE_FILE, SITES_DIR

REPO = Path(__file__).resolve().parents[1]

GEOCODE_URL = (
    "https://gismaps.kingcounty.gov/arcgis/rest/services/Address/"
    "KingCo_ParcelAddress_locator/GeocodeServer/findAddressCandidates"
)
PARCELS_URL = "https://gismaps.kingcounty.gov/arcgis/rest/services/Property/KingCo_Parcels/MapServer/0/query"
EPT_URL = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/WA_KingCo_1_2021/ept.json"
USER_AGENT = "site-to-seasons/0.1 (parcel lookup)"
TIMEOUT_S = 60

MIN_SCORE = 95.0  # ArcGIS locator score, 0-100. "100 Dexter Ave S" scores 94.95 and matches N
MAX_CANDIDATES = 5
SHOW_CANDIDATES = 3
OCCLUDER_BUFFER_M = 300.0  # D1
FETCH_MARGIN_M = 10.0  # edge pixels of dsm_occluders.tif still have points
FETCH_BUFFER_M = OCCLUDER_BUFFER_M + FETCH_MARGIN_M


class LookupFailed(RuntimeError):
    """The lookup could not produce a site; the message says why and what to do."""


class LowScore(LookupFailed):
    """No candidate scored MIN_SCORE or more. ``candidates`` holds the ones
    the service did return (best first), for the address bar's suggestions."""

    def __init__(self, message: str, candidates=()):
        super().__init__(message)
        self.candidates = list(candidates)


class NoParcel(LookupFailed):
    """No parcel holds the geocoded point."""


class HttpError(LookupFailed):
    """A service returned an HTTP or ArcGIS error."""


@dataclass(frozen=True)
class Candidate:
    address: str
    score: float
    x: float  # in the city's CRS units (EPSG:2926 US survey feet in Seattle)
    y: float
    pin: str | None = None
    city: str | None = None
    postal: str | None = None
    addr_type: str | None = None


@dataclass
class ParcelHit:
    pin: str
    feature: dict  # GeoJSON feature in the city's CRS
    source_url: str


@dataclass
class LookupResult:
    query: str
    candidate: Candidate
    parcel: ParcelHit
    sources: dict = field(default_factory=dict)
    city: str = src_table.DEFAULT_CITY

    @property
    def pin(self) -> str:
        return self.parcel.pin

    @property
    def source(self) -> src_table.CitySource:
        return src_table.city(self.city)

    @property
    def key(self) -> str:
        return src_table.site_key(self.city, self.pin)


# --- HTTP ---------------------------------------------------------------------

def get_json(url: str, params: dict, what: str) -> dict:
    """GET ``url?params`` as JSON, one request. Raises HttpError with the
    service name and status on any HTTP, network or ArcGIS error."""
    full = url + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(full, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:  # noqa: S310 (fixed https hosts)
            data = json.load(resp)
    except urllib.error.HTTPError as exc:
        raise HttpError(f"{what}: HTTP {exc.code} {exc.reason} from {url}") from None
    except urllib.error.URLError as exc:
        raise HttpError(f"{what}: cannot reach {url}: {exc.reason}") from None
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HttpError(f"{what}: {url} did not return JSON ({exc})") from None
    if isinstance(data, dict) and "error" in data:
        err = data["error"] or {}
        raise HttpError(f"{what}: {url} returned error {err.get('code')}: {err.get('message')}")
    return data


# --- Step 1: geocode -------------------------------------------------------------

def geocode_params(address: str) -> dict:
    return {
        "SingleLine": address,
        "outFields": "Match_addr,Addr_type,City,Postal,PIN",
        "maxLocations": MAX_CANDIDATES,
        "outSR": 2926,
        "f": "json",
    }


def parse_candidates(data: dict) -> list[Candidate]:
    """Locator candidates, best score first."""
    out = []
    for c in data.get("candidates") or []:
        attrs = c.get("attributes") or {}
        loc = c.get("location") or {}
        out.append(
            Candidate(
                address=c.get("address") or attrs.get("Match_addr") or "",
                score=float(c.get("score", attrs.get("Score", 0))),
                x=float(loc["x"]),
                y=float(loc["y"]),
                pin=attrs.get("PIN") or None,
                city=attrs.get("City") or None,
                postal=attrs.get("Postal") or None,
                addr_type=attrs.get("Addr_type") or None,
            )
        )
    return sorted(out, key=lambda c: -c.score)


def best_candidate(address: str, candidates: list[Candidate], min_score: float = MIN_SCORE) -> Candidate:
    """The top candidate at or above ``min_score``, else LowScore listing the
    top few so the user can rerun with one of them."""
    if candidates and candidates[0].score >= min_score:
        return candidates[0]
    if not candidates:
        raise LowScore(f"King County's locator found no match for {address!r}; check the spelling and city",
                       [])
    shown = "\n".join(f"  {c.score:6.2f}  {c.address}" for c in candidates[:SHOW_CANDIDATES])
    raise LowScore(
        f"no confident match for {address!r} (best score {candidates[0].score:.2f} < {min_score:g}). "
        f"Top candidates:\n{shown}\nRun again with one of them, for example:\n"
        f'  python -m s2s.lookup --address "{candidates[0].address}"',
        candidates,
    )


def geocode(address: str, min_score: float = MIN_SCORE) -> Candidate:
    if not address.strip():
        raise LowScore("empty address")
    data = get_json(GEOCODE_URL, geocode_params(address), "King County address locator")
    return best_candidate(address, parse_candidates(data), min_score)


# --- Step 2: parcel at the point ---------------------------------------------------

def parcel_params(x: float, y: float) -> dict:
    return {
        "geometry": f"{x},{y}",
        "geometryType": "esriGeometryPoint",
        "inSR": 2926,
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "PIN,MAJOR,MINOR",
        "returnGeometry": "true",
        "outSR": 2926,
        "f": "geojson",
    }


def pick_parcel(
    fc: dict, x: float, y: float, locator_pin: str | None = None, pin_field: str = "PIN",
    registry: str = "King County", crs: str = CRS,
) -> dict:
    """The one parcel feature for point (x, y) from a parcels query response.

    No feature: NoParcel. Several (a point on a shared boundary): the parcel
    whose interior holds the point (the smallest, when stacked polygons such
    as condominium units all hold it), else the locator's PIN, else NoParcel
    naming them all.
    """
    from shapely.geometry import Point, shape

    feats = [f for f in fc.get("features") or [] if (f.get("properties") or {}).get(pin_field)]
    if not feats:
        raise NoParcel(
            f"no {registry} parcel at ({x:.1f}, {y:.1f}) {crs}; the address point may sit in a street "
            "or right-of-way. Try the building's street address instead"
        )
    if len(feats) == 1:
        return feats[0]
    pt = Point(x, y)
    inside = [f for f in feats if shape(f["geometry"]).contains(pt)]
    if len(inside) == 1:
        return inside[0]
    if len(inside) > 1:
        return min(inside, key=lambda f: (round(shape(f["geometry"]).area, 3), str(f["properties"][pin_field])))
    pins = sorted(str(f["properties"][pin_field]) for f in feats)
    if locator_pin and locator_pin in pins:
        return next(f for f in feats if str(f["properties"][pin_field]) == locator_pin)
    raise NoParcel(
        f"the point ({x:.1f}, {y:.1f}) lies on the boundary of parcels {', '.join(pins)}; "
        "give a more specific address"
    )


def find_parcel(candidate: Candidate) -> ParcelHit:
    fc = get_json(PARCELS_URL, parcel_params(candidate.x, candidate.y), "King County parcels")
    feat = pick_parcel(fc, candidate.x, candidate.y, candidate.pin)
    return ParcelHit(pin=str(feat["properties"]["PIN"]), feature=feat, source_url=PARCELS_URL)


def lookup(address: str, min_score: float | None = None, city: str = src_table.DEFAULT_CITY) -> LookupResult:
    """Steps 1 and 2: address -> best candidate -> parcel. Two requests."""
    src = src_table.city(city)
    score = src.min_score if min_score is None else min_score
    if src.key == "seattle":
        candidate = geocode(address, score)
        parcel = find_parcel(candidate)
    elif src.key == "austin":
        candidate = austin_geocode(address, score)
        parcel = austin_parcel(candidate)
    else:
        candidate = vancouver_geocode(address, score)
        parcel = vancouver_parcel(candidate)
    return LookupResult(query=address, candidate=candidate, parcel=parcel, sources=src.sources, city=src.key)


def candidates(address: str, city: str = src_table.DEFAULT_CITY) -> list[Candidate]:
    """The city's geocoder candidates for ``address``, best first, with no
    score threshold: one request. The address bar probes nearby
    house numbers with it. Raises HttpError when the service fails."""
    src = src_table.city(city)
    if src.key == "seattle":
        return parse_candidates(get_json(GEOCODE_URL, geocode_params(address), "King County address locator"))
    if src.key == "austin":
        data = get_json(src.geocoder.url, austin_geocode_params(address), "City of Austin address locator")
        return parse_candidates(data)
    data = get_json(src.geocoder.url, vancouver_geocode_params(address), "BC Address Geocoder")
    cands = parse_bc_candidates(data)
    want = street_direction(address)
    return [c for c in cands if not want or street_direction(c.address) in (want, None)]


# --- Austin: City of Austin locator, TCAD parcels -----------------------------------

AUSTIN_FIELDS = "Match_addr,Addr_type,City,Postal"


def austin_geocode_params(address: str) -> dict:
    return {"SingleLine": address, "outFields": AUSTIN_FIELDS, "maxLocations": MAX_CANDIDATES, "outSR": 2277, "f": "json"}


def austin_geocode(address: str, min_score: float = MIN_SCORE) -> Candidate:
    if not address.strip():
        raise LowScore("empty address")
    data = get_json(src_table.AUSTIN.geocoder.url, austin_geocode_params(address), "City of Austin address locator")
    try:
        return best_candidate(address, parse_candidates(data), min_score)
    except LowScore as exc:
        raise LowScore(str(exc).replace("King County's locator", "the City of Austin locator"),
                       exc.candidates) from None


def austin_parcel_params(x: float, y: float) -> dict:
    return {
        "geometry": f"{x},{y}",
        "geometryType": "esriGeometryPoint",
        "inSR": 2277,
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "PROP_ID,PID_10,SITUS",
        "returnGeometry": "true",
        "outSR": 2277,
        "f": "geojson",
    }


def austin_parcel(candidate: Candidate) -> ParcelHit:
    src = src_table.AUSTIN
    fc = get_json(src.parcels.url, austin_parcel_params(candidate.x, candidate.y), "TCAD parcels")
    feat = pick_parcel(fc, candidate.x, candidate.y, None, src.pin_field, "TCAD", src.crs)
    return ParcelHit(pin=str(feat["properties"][src.pin_field]), feature=feat, source_url=src.parcels.url)


# --- Vancouver: BC Address Geocoder, City of Vancouver parcels ----------------------

BC_PRECISIONS = ("CIVIC_NUMBER", "SITE", "OCCUPANT", "UNIT")


def vancouver_geocode_params(address: str) -> dict:
    return {
        "addressString": address,
        "maxResults": MAX_CANDIDATES,
        "outputSRS": 26910,
        "echo": "false",
        "localityName": "Vancouver",
        "provinceCode": "BC",
    }


def parse_bc_candidates(data: dict) -> list[Candidate]:
    """BC geocoder features as candidates, best score first. Only matches to
    a civic number (or a site in it) in the City of Vancouver count; a block
    or street match has no parcel to find."""
    out = []
    for f in data.get("features") or []:
        p = f.get("properties") or {}
        if p.get("matchPrecision") not in BC_PRECISIONS or (p.get("localityName") or "") != "Vancouver":
            continue
        x, y = (f.get("geometry") or {}).get("coordinates") or (None, None)
        if x is None:
            continue
        out.append(Candidate(address=p.get("fullAddress") or "", score=float(p.get("score") or 0), x=float(x),
                             y=float(y), city=p.get("localityName"), addr_type=p.get("matchPrecision")))
    return sorted(out, key=lambda c: -c.score)


_DIRS = {"e": "e", "east": "e", "w": "w", "west": "w", "n": "n", "north": "n", "s": "s", "south": "s"}


def street_direction(address: str) -> str | None:
    """The E/W/N/S of a Vancouver street address ("2290 W 4th Ave" -> "w")."""
    words = address.split(",")[0].lower().replace(".", " ").split()
    return next((_DIRS[w] for w in words[1:] if w in _DIRS), None)


def vancouver_geocode(address: str, min_score: float = src_table.VANCOUVER.min_score) -> Candidate:
    """The BC geocoder's best match. It scores a match on the wrong side of
    the city ("3290 W 4th Ave" for "3290 E 4th Ave") above 90, so a match
    whose street direction differs from the query's is dropped."""
    if not address.strip():
        raise LowScore("empty address")
    data = get_json(src_table.VANCOUVER.geocoder.url, vancouver_geocode_params(address), "BC Address Geocoder")
    cands = parse_bc_candidates(data)
    want = street_direction(address)
    if want:
        cands = [c for c in cands if street_direction(c.address) in (want, None)]
    try:
        return best_candidate(address, cands, min_score)
    except LowScore as exc:
        raise LowScore(str(exc).replace("King County's locator", "the BC Address Geocoder"),
                       exc.candidates) from None


def vancouver_parcel_params(lon: float, lat: float) -> dict:
    return {"where": f"intersects(geom, geom'POINT({lon:.7f} {lat:.7f})')", "limit": 10}


def _to_crs(coords, crs: str):
    """Nested lon/lat coordinates -> ``crs``, same nesting."""
    if coords and isinstance(coords[0], (int, float)):
        x, y = geo.from_lonlat(coords[0], coords[1], crs)
        return [round(x, 3), round(y, 3)]
    return [_to_crs(c, crs) for c in coords]


def vancouver_features(data: dict, crs: str = "EPSG:26910") -> dict:
    """The Opendatasoft records as a GeoJSON FeatureCollection in ``crs``."""
    feats = []
    for r in data.get("results") or []:
        g = (r.get("geom") or {}).get("geometry") or {}
        if g.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        props = {k: r.get(k) for k in ("site_id", "civic_number", "streetname", "tax_coord")}
        feats.append({"type": "Feature", "properties": props,
                      "geometry": {"type": g["type"], "coordinates": _to_crs(g["coordinates"], crs)}})
    return {"type": "FeatureCollection", "features": feats}


def vancouver_parcel(candidate: Candidate) -> ParcelHit:
    src = src_table.VANCOUVER
    lon, lat = geo.to_lonlat(candidate.x, candidate.y, src.crs)
    data = get_json(src.parcels.url, vancouver_parcel_params(lon, lat), "City of Vancouver parcels")
    fc = vancouver_features(data, src.crs)
    feat = pick_parcel(fc, candidate.x, candidate.y, None, src.pin_field, "City of Vancouver", src.crs)
    return ParcelHit(pin=str(feat["properties"][src.pin_field]), feature=feat, source_url=src.parcels.url)


# --- Step 3: LiDAR -------------------------------------------------------------------

def lidar_bounds(
    geometry: dict, buffer_m: float = FETCH_BUFFER_M, crs: str = CRS
) -> tuple[float, float, float, float]:
    """(west, south, east, north) in ``crs`` units: the parcel's box grown by ``buffer_m``."""
    from shapely.geometry import shape

    minx, miny, maxx, maxy = shape(geometry).bounds
    pad = buffer_m * crs_mod.per_m(crs)
    return (minx - pad, miny - pad, maxx + pad, maxy + pad)


def _writer(out: Path, crs: str) -> dict:
    return {
        "type": "writers.las",
        "filename": str(out),
        "compression": "laszip",
        "a_srs": crs,
        "scale_x": 0.01,
        "scale_y": 0.01,
        "scale_z": 0.01,
        "offset_x": "auto",
        "offset_y": "auto",
        "offset_z": "auto",
    }


def lidar_pipeline(
    bounds: tuple[float, float, float, float], out: Path, ept_url: str = EPT_URL, crs: str = CRS
) -> list[dict]:
    west, south, east, north = bounds
    box = f"([{west}, {east}], [{south}, {north}])"
    if crs != CRS:
        return [
            {"type": "readers.ept", "filename": ept_url, "bounds": f"{box}/{crs}"},
            {"type": "filters.reprojection", "out_srs": crs},
            {"type": "filters.crop", "bounds": box},
            _writer(out, crs),
        ]
    return [
        {"type": "readers.ept", "filename": ept_url, "bounds": box + "/EPSG:2926"},
        {"type": "filters.reprojection", "out_srs": "EPSG:2926"},
        {"type": "filters.crop", "bounds": box},
        {
            "type": "writers.las",
            "filename": str(out),
            "compression": "laszip",
            "a_srs": "EPSG:2926",
            "scale_x": 0.01,
            "scale_y": 0.01,
            "scale_z": 0.01,
            "offset_x": "auto",
            "offset_y": "auto",
            "offset_z": "auto",
        },
    ]


def fetch_lidar(
    geometry: dict, out: Path, buffer_m: float = FETCH_BUFFER_M, city: str = src_table.DEFAULT_CITY,
    cache: Path | None = None,
) -> int:
    """Clip the city's LiDAR to the parcel box + ``buffer_m`` into ``out``; point count."""
    import pdal

    src = src_table.city(city)
    out.parent.mkdir(parents=True, exist_ok=True)
    bounds = lidar_bounds(geometry, buffer_m, src.crs)
    if src.lidar_kind == "lidarbc":
        tiles = lidarbc_fetch(lidarbc_tiles(bounds, src.crs), cache or (REPO / LIDARBC_CACHE))
        pipeline = lidarbc_pipeline(tiles, bounds, out, src.crs)
        where = ", ".join(t.name for t in tiles)
    else:
        pipeline = lidar_pipeline(bounds, out, src.lidar.url, src.crs)
        where = src.lidar.url
    try:
        return int(pdal.Pipeline(json.dumps(pipeline)).execute())
    except RuntimeError as exc:
        raise HttpError(f"{src.lidar.name}: PDAL could not read {where}: {exc}") from None


# --- LidarBC tiles (Vancouver) -----------------------------------------------------------

LIDARBC_CACHE = Path("data") / "raw" / "cache" / "lidarbc"  # repo-relative, git-ignored


def lidarbc_params(bounds: tuple[float, float, float, float], crs: str = "EPSG:26910") -> dict:
    west, south, east, north = bounds
    return {
        "geometry": f"{west},{south},{east},{north}",
        "geometryType": "esriGeometryEnvelope",
        "inSR": crs.split(":")[1],
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "filename,maptile,year,s3Url,projection",
        "returnGeometry": "false",
        "f": "json",
    }


def pick_lidarbc_tiles(data: dict) -> list[dict]:
    """The newest UTM 10 tile of each map tile, by map tile."""
    best: dict[str, dict] = {}
    for f in data.get("features") or []:
        a = f.get("attributes") or {}
        if not a.get("s3Url") or (a.get("projection") or "utm10") != "utm10":
            continue
        tile = a.get("maptile") or a["filename"]
        if tile not in best or int(a.get("year") or 0) > int(best[tile].get("year") or 0):
            best[tile] = a
    return [best[k] for k in sorted(best)]


def lidarbc_tiles(bounds, crs: str = "EPSG:26910") -> list[dict]:
    data = get_json(src_table.VANCOUVER.lidar.url, lidarbc_params(bounds, crs), "LidarBC tile index")
    tiles = pick_lidarbc_tiles(data)
    if not tiles:
        raise HttpError("LidarBC: no point cloud tile covers the site")
    return tiles


def lidarbc_fetch(tiles: list[dict], cache: Path) -> list[Path]:
    """Download each tile once into ``cache``; the local paths."""
    cache.mkdir(parents=True, exist_ok=True)
    out = []
    for t in tiles:
        url = t["s3Url"]
        if not url.startswith("https://nrs.objectstore.gov.bc.ca/"):
            raise HttpError(f"LidarBC: unexpected tile host in {url}")
        path = cache / Path(urllib.parse.urlparse(url).path).name
        if not path.is_file():
            tmp = path.with_suffix(".part")
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=600) as resp, tmp.open("wb") as f:  # noqa: S310
                    while chunk := resp.read(1 << 22):
                        f.write(chunk)
            except urllib.error.URLError as exc:
                tmp.unlink(missing_ok=True)
                raise HttpError(f"LidarBC: cannot download {url}: {exc}") from None
            tmp.rename(path)
        out.append(path)
    return out


def lidarbc_pipeline(tiles: list[Path], bounds, out: Path, crs: str = "EPSG:26910") -> list[dict]:
    """Merge the tiles and crop to ``bounds``. The tiles are NAD83(CSRS) / UTM
    10N; they are read as ``crs`` without a datum shift (see s2s.sources)."""
    west, south, east, north = bounds
    box = f"([{west}, {east}], [{south}, {north}])"
    readers = [{"type": "readers.las", "filename": str(t), "override_srs": crs, "tag": f"t{i}"} for i, t in enumerate(tiles)]
    return [
        *readers,
        {"type": "filters.merge", "inputs": [r["tag"] for r in readers]},
        {"type": "filters.crop", "bounds": box},
        _writer(out, crs),
    ]


# --- Cache ------------------------------------------------------------------------------

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parcel_collection(result: LookupResult) -> dict:
    feat = json.loads(json.dumps(result.parcel.feature))
    props = feat.setdefault("properties", {})
    props.update({"PIN": result.pin, "address": result.candidate.address, "site": result.key})
    return {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": result.source.crs}},
        "features": [feat],
    }


def site_record(result: LookupResult, files: dict[str, Path], fetched: date, points: int | None) -> dict:
    from shapely.geometry import shape

    src = result.source
    geom = shape(result.parcel.feature["geometry"])
    c = geom.centroid
    lon, lat = geo.to_lonlat(c.x, c.y, src.crs)
    cand = result.candidate
    unit = crs_mod.unit_m(src.crs)
    return {
        "address": cand.address,
        "query": result.query,
        "key": result.key,
        "pin": result.pin,
        "pin_label": src.pin_label,
        "city": src.name,  # Seattle, Austin, Vancouver
        "city_key": src.key,
        "postal": cand.postal,
        "score": cand.score,
        "crs": src.crs,
        "timezone": src.timezone,
        "style": src.style,
        "lidar_source": src.lidar_source,
        "vertical_datum": src.vertical_datum,
        ("address_point_ft" if unit != 1.0 else "address_point_m"): [round(cand.x, 2), round(cand.y, 2)],
        "centroid": {"lat": round(lat, 7), "lon": round(lon, 7)},
        "area_m2": round(geom.area * unit * unit, 1),
        "files": {k: p.name for k, p in files.items()},
        "sha256": {p.name: sha256(p) for p in files.values()},
        "lidar_points": points,
        "lidar_buffer_m": FETCH_BUFFER_M if "lidar" in files else None,
        "sources": dict(result.sources),
        "licences": src.licences,
        "fetched": fetched.isoformat(),
    }


def write_site(
    result: LookupResult,
    root: Path = REPO,
    with_lidar: bool = True,
    refresh: bool = False,
    fetch=fetch_lidar,
    today: date | None = None,
) -> Path:
    """Write data/raw/sites/<key>/ (the PIN in Seattle, <city>-<PIN> elsewhere)
    and return its site.json path."""
    site_dir = Path(root) / SITES_DIR / result.key
    site_dir.mkdir(parents=True, exist_ok=True)
    parcel_path = site_dir / "parcel.geojson"
    parcel_path.write_text(json.dumps(parcel_collection(result), indent=1) + "\n")
    files = {"parcel": parcel_path}
    points = None
    if with_lidar:
        tile = site_dir / "tile.laz"
        if refresh or not tile.is_file():
            if fetch is fetch_lidar:
                points = fetch_lidar(result.parcel.feature["geometry"], tile, city=result.city,
                                     cache=Path(root) / LIDARBC_CACHE)
            else:
                points = fetch(result.parcel.feature["geometry"], tile)
        else:
            old = site_dir / SITE_FILE
            if old.is_file():
                points = json.loads(old.read_text()).get("lidar_points")
        files["lidar"] = tile
    record = site_record(result, files, today or date.today(), points)
    out = site_dir / SITE_FILE
    out.write_text(json.dumps(record, indent=1) + "\n")
    return out


def fetch_context(site_dir: Path, result: LookupResult, refresh: bool = False, write=None) -> Path:
    """Building footprints and streets round the site (s2s.footprints), once."""
    from s2s import footprints

    out = Path(site_dir) / footprints.CONTEXT_FILE
    if out.is_file() and not refresh:
        return out
    write = write or footprints.write_context
    return write(site_dir, result.parcel.feature["geometry"], result.source.crs, result.city)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Look up an address and cache its parcel and LiDAR.")
    ap.add_argument("--address", required=True, help='a street address, e.g. "100 Dexter Ave N, Seattle"')
    ap.add_argument("--city", default=src_table.DEFAULT_CITY, choices=sorted(src_table.CITIES))
    ap.add_argument("--no-lidar", action="store_true", help="parcel only; skip the LiDAR clip")
    ap.add_argument("--refresh", action="store_true", help="fetch the LiDAR again even if tile.laz exists")
    ap.add_argument("--min-score", type=float, default=None, help="geocoder score to accept (default: the city's)")
    ap.add_argument("--no-context", action="store_true", help="skip footprints and streets")
    a = ap.parse_args(argv)
    try:
        result = lookup(a.address, a.min_score, a.city)
        print(f"{result.candidate.address} (score {result.candidate.score:.0f}) -> parcel {result.pin}", flush=True)
        site_json = write_site(result, REPO, with_lidar=not a.no_lidar, refresh=a.refresh)
    except LookupFailed as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not a.no_context:
        from s2s import footprints

        try:
            fetch_context(site_json.parent, result, refresh=a.refresh)
        except (LookupFailed, footprints.ContextFailed) as exc:
            print(f"warning: no building footprints or streets: {exc}", file=sys.stderr)
    rec = json.loads(site_json.read_text())
    print(json.dumps({k: rec[k] for k in ("address", "pin", "area_m2", "centroid", "lidar_points")}, indent=1))
    print(site_json.relative_to(REPO) if site_json.is_relative_to(REPO) else site_json)
    print(f'next: python -m s2s.terrain --address "{rec["address"] if a.city == "seattle" else rec["key"]}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
