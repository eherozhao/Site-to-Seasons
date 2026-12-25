"""The per-city source table and the Austin and Vancouver lookups,
replayed offline from tests/fixtures/lookup_cities/ (recorded by
scripts/record_city_fixtures.py). Sockets are blocked."""

from __future__ import annotations

import io
import json
import socket
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import pytest
from shapely.geometry import Point, shape

from s2s import crs, lookup, site, sources
from s2s.parcel import load_parcel

FIX = Path(__file__).resolve().parent / "fixtures" / "lookup_cities"


@pytest.fixture(autouse=True)
def no_sockets(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("tests must not open a socket")

    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)


class Replay:
    """urlopen that serves the recorded file whose URL and query match."""

    def __init__(self):
        self.index = json.loads((FIX / "index.json").read_text())
        self.requests = []

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        url, _, query = req.full_url.partition("?")
        params = dict(urllib.parse.parse_qsl(query))
        for name, rec in self.index.items():
            if rec["url"] == url and {k: str(v) for k, v in rec["params"].items()} == params:
                return io.BytesIO((FIX / name).read_bytes())
        raise AssertionError(f"no recording for {req.full_url}")


@pytest.fixture
def replay(monkeypatch):
    r = Replay()
    monkeypatch.setattr(urllib.request, "urlopen", r)
    return r


# --- the table ----------------------------------------------------------------

def test_every_city_has_its_services_crs_time_zone_and_style():
    assert set(sources.CITIES) == {"seattle", "austin", "vancouver"}
    want = {
        "seattle": ("EPSG:2926", "America/Los_Angeles", "pnw_woodland", "kingcounty.gov", "WA_KingCo_1_2021"),
        "austin": ("EPSG:2277", "America/Chicago", "hill_country", "austintexas.gov", "TX_Central"),
        "vancouver": ("EPSG:26910", "America/Los_Angeles", "pnw_woodland", "gov.bc.ca", "LiDAR_BC"),
    }
    for key, (code, tz, style, geocoder_host, lidar) in want.items():
        c = sources.city(key)
        assert (c.crs, c.timezone, c.style) == (code, tz, style)
        assert crs.is_supported(c.crs)
        assert geocoder_host in c.geocoder.url and lidar in c.lidar.url
        assert c.parcels.url.startswith("https://") and c.lidar.url.startswith("https://")
        assert all(c.licences.values()), key
        assert c.address_example and c.pin_field
    assert "tcad" in sources.AUSTIN.parcels.url.lower()
    assert "opendata.vancouver.ca" in sources.VANCOUVER.parcels.url
    assert "property-parcel-polygons" in sources.VANCOUVER.parcels.url
    assert crs.unit_m(sources.VANCOUVER.crs) == 1.0


def test_city_tags_are_case_insensitive_and_unknown_ones_fail():
    assert sources.city("Austin") is sources.AUSTIN
    assert sources.city(None) is sources.SEATTLE
    with pytest.raises(sources.UnknownCity, match="portland"):
        sources.city("portland")


def test_site_keys_keep_seattle_pins_and_prefix_the_others():
    assert sources.site_key("seattle", "0660000220") == "0660000220"
    assert sources.site_key("austin", "0204080523") == "austin-0204080523"


def test_licences_are_recorded_in_data_readme():
    text = (Path(__file__).resolve().parents[1] / "data" / "README.md").read_text()
    for c in sources.CITIES.values():
        for service in (c.geocoder, c.parcels, c.lidar):
            assert service.licence in text, (c.key, service.name)


# --- Austin -----------------------------------------------------------------

def test_austin_lookup_finds_the_tcad_parcel_in_texas_central_feet(replay):
    r = lookup.lookup("1600 E 6th St, Austin", city="austin")
    assert r.candidate.address == "1600 E 6TH ST, AUSTIN, TX, 78702" and r.candidate.score == 100
    assert r.pin == "0204080523" and r.key == "austin-0204080523"
    assert shape(r.parcel.feature["geometry"]).contains(Point(r.candidate.x, r.candidate.y))
    # EPSG:2277 feet: about 3.1 million east, 10 million north
    assert 3.0e6 < r.candidate.x < 3.2e6 and 1.0e7 < r.candidate.y < 1.02e7
    urls = [q.full_url.split("?")[0] for q in replay.requests]
    assert urls == [sources.AUSTIN.geocoder.url, sources.AUSTIN.parcels.url]
    assert all("site-to-seasons" in q.get_header("User-agent") for q in replay.requests)
    params = dict(urllib.parse.parse_qsl(replay.requests[0].full_url.split("?")[1]))
    assert params["outSR"] == "2277"


def test_austin_site_is_cached_with_its_crs_and_time_zone(replay, tmp_path):
    r = lookup.lookup("1600 E 6th St, Austin", city="austin")
    out = lookup.write_site(r, tmp_path, with_lidar=False, today=date(2026, 12, 3))
    assert out.parent.name == "austin-0204080523"
    rec = json.loads(out.read_text())
    assert rec["crs"] == "EPSG:2277" and rec["timezone"] == "America/Chicago" and rec["style"] == "hill_country"
    assert rec["city"] == "Austin" and rec["city_key"] == "austin" and rec["vertical_datum"] == "NAVD88"
    assert 29.9 < rec["centroid"]["lat"] < 30.6 and -98.1 < rec["centroid"]["lon"] < -97.5
    p = load_parcel(out.parent / "parcel.geojson")
    assert p.crs == "EPSG:2277" and p.pin == "0204080523"
    assert p.area_m2 == pytest.approx(rec["area_m2"], rel=1e-3) and 300 < p.area_m2 < 3000
    s = site.resolve("austin-0204080523", root=tmp_path)
    assert s.city == "Austin" and s.lat == rec["centroid"]["lat"]
    assert site.resolve("1600 E 6th St, Austin TX 78702", root=tmp_path).key == "austin-0204080523"


def test_austin_lidar_reads_the_texas_central_ept_in_feet(tmp_path):
    stages = lookup.lidar_pipeline((1, 2, 3, 4), tmp_path / "t.laz", sources.AUSTIN.lidar.url, "EPSG:2277")
    assert stages[0]["type"] == "readers.ept" and stages[0]["filename"] == sources.AUSTIN.lidar.url
    assert stages[0]["bounds"].endswith("/EPSG:2277")
    assert stages[1] == {"type": "filters.reprojection", "out_srs": "EPSG:2277"}
    assert stages[-1]["a_srs"] == "EPSG:2277"
    box = lookup.lidar_bounds({"type": "Point", "coordinates": [0.0, 0.0]}, 310.0, "EPSG:2277")
    assert box[2] == pytest.approx(310 * 3937 / 1200)


# --- Vancouver --------------------------------------------------------------

def test_vancouver_lookup_finds_the_city_parcel_in_utm_metres(replay):
    r = lookup.lookup("2290 W 4th Ave, Vancouver", city="vancouver")
    assert r.candidate.address == "2290 W 4th Ave, Vancouver, BC" and r.candidate.score >= 90
    assert r.pin == "003409091" and r.key == "vancouver-003409091"
    g = shape(r.parcel.feature["geometry"])
    assert g.contains(Point(r.candidate.x, r.candidate.y))
    # UTM 10N metres
    assert 480000 < r.candidate.x < 500000 and 5450000 < r.candidate.y < 5465000
    assert 100 < g.area < 5000  # square metres: a Kitsilano lot
    urls = [q.full_url.split("?")[0] for q in replay.requests]
    assert urls == [sources.VANCOUVER.geocoder.url, sources.VANCOUVER.parcels.url]


def test_bc_candidates_outside_vancouver_or_without_a_civic_number_are_dropped():
    data = {"features": [
        {"geometry": {"coordinates": [1, 2]}, "properties": {"fullAddress": "A", "score": 99,
                                                             "matchPrecision": "BLOCK", "localityName": "Vancouver"}},
        {"geometry": {"coordinates": [1, 2]}, "properties": {"fullAddress": "B", "score": 98,
                                                             "matchPrecision": "CIVIC_NUMBER", "localityName": "Burnaby"}},
        {"geometry": {"coordinates": [3, 4]}, "properties": {"fullAddress": "C", "score": 92,
                                                             "matchPrecision": "CIVIC_NUMBER", "localityName": "Vancouver"}},
    ]}
    assert [c.address for c in lookup.parse_bc_candidates(data)] == ["C"]


def test_vancouver_lidar_takes_the_newest_lidarbc_tile_of_each_map_tile():
    data = json.loads((FIX / "vancouver_lidarbc.json").read_text())
    tiles = lookup.pick_lidarbc_tiles(data)
    assert len({t["maptile"] for t in tiles}) == len(tiles) >= 1
    assert all(t["year"] == 2025 for t in tiles)
    assert all(t["s3Url"].startswith("https://nrs.objectstore.gov.bc.ca/") for t in tiles)


def test_vancouver_lidar_pipeline_merges_tiles_and_keeps_utm(tmp_path):
    tiles = [tmp_path / "a.laz", tmp_path / "b.laz"]
    stages = lookup.lidarbc_pipeline(tiles, (1, 2, 3, 4), tmp_path / "t.laz")
    assert [s["type"] for s in stages] == ["readers.las", "readers.las", "filters.merge", "filters.crop", "writers.las"]
    assert all(s["override_srs"] == "EPSG:26910" for s in stages[:2])
    assert stages[-1]["a_srs"] == "EPSG:26910"


def test_lidarbc_fetch_reuses_cached_tiles_and_refuses_other_hosts(tmp_path):
    (tmp_path / "x.laz").write_bytes(b"cached")
    got = lookup.lidarbc_fetch([{"s3Url": "https://nrs.objectstore.gov.bc.ca/gdwuts/x.laz"}], tmp_path)
    assert got == [tmp_path / "x.laz"]
    with pytest.raises(lookup.HttpError, match="unexpected tile host"):
        lookup.lidarbc_fetch([{"s3Url": "https://example.com/y.laz"}], tmp_path)


def test_vancouver_site_is_cached_in_metres(replay, tmp_path):
    r = lookup.lookup("2290 W 4th Ave, Vancouver", city="vancouver")
    out = lookup.write_site(r, tmp_path, with_lidar=False, today=date(2026, 12, 3))
    rec = json.loads(out.read_text())
    assert rec["crs"] == "EPSG:26910" and rec["timezone"] == "America/Los_Angeles" and rec["style"] == "pnw_woodland"
    assert rec["vertical_datum"] == "CGVD2013" and "address_point_m" in rec
    assert 49.2 < rec["centroid"]["lat"] < 49.32 and -123.25 < rec["centroid"]["lon"] < -123.0
    p = load_parcel(out.parent / "parcel.geojson")
    assert p.crs == "EPSG:26910" and p.area_m2 == pytest.approx(shape(r.parcel.feature["geometry"]).area)
    assert site.resolve("2290 W 4th Ave, Vancouver, BC", root=tmp_path).key == "vancouver-003409091"


def test_a_bc_match_on_the_other_side_of_the_city_is_refused(monkeypatch):
    data = {"features": [
        {"geometry": {"coordinates": [1, 2]}, "properties": {"fullAddress": "3290 W 4th Ave, Vancouver, BC", "score": 96,
                                                             "matchPrecision": "CIVIC_NUMBER", "localityName": "Vancouver"}},
    ]}
    monkeypatch.setattr(lookup, "get_json", lambda *a, **k: data)
    with pytest.raises(lookup.LowScore):
        lookup.vancouver_geocode("3290 E 4th Ave, Vancouver")
    assert lookup.vancouver_geocode("3290 W 4th Ave, Vancouver").address.startswith("3290 W")
    assert lookup.street_direction("2785 East 4th Ave") == "e" and lookup.street_direction("1990 Barclay St") is None
