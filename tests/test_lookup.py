"""Address -> King County parcel lookup, replayed offline.

Every test runs with sockets blocked. urllib's urlopen is replaced by a
fake that serves the responses recorded by scripts/record_lookup_fixtures.py
from tests/fixtures/lookup/, so the real request building, User-Agent,
error handling and parsing in s2s.lookup all run.
"""

from __future__ import annotations

import io
import json
import shutil
import socket
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import pytest

from s2s import lookup, site

FIX = Path(__file__).resolve().parent / "fixtures" / "lookup"
TILE = Path(__file__).resolve().parent / "fixtures" / "tile.laz"
DENNY_PIN = "1991201077"


def _load(name: str) -> dict:
    return json.loads((FIX / name).read_text())


@pytest.fixture(autouse=True)
def no_sockets(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("tests must not open a socket")

    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)


class FakeServer:
    """Stands in for urlopen: picks a fixture by service and query."""

    def __init__(self, geocode: dict[str, str] | None = None, parcels: str = "parcels_good.json"):
        self.geocode = geocode or {
            "100 Dexter Ave N, Seattle": "geocode_good.json",
            "100 Dexter Ave S, Seattle": "geocode_low.json",
            "100 Dexter Ave N, Bellevue": "geocode_none.json",
        }
        self.parcels = parcels
        self.requests: list[urllib.request.Request] = []

    def __call__(self, req, timeout=None):
        assert isinstance(req, urllib.request.Request), "lookup must send a Request with headers"
        self.requests.append(req)
        url, _, query = req.full_url.partition("?")
        params = dict(urllib.parse.parse_qsl(query))
        if url == lookup.GEOCODE_URL:
            body = (FIX / self.geocode[params["SingleLine"]]).read_bytes()
        elif url == lookup.PARCELS_URL:
            body = (FIX / self.parcels).read_bytes()
        else:
            raise AssertionError(f"unexpected URL {url}")
        return io.BytesIO(body)


@pytest.fixture
def server(monkeypatch):
    fake = FakeServer()
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return fake


# --- good match ---------------------------------------------------------------

def test_good_match_finds_the_parcel_holding_the_address_point(server):
    r = lookup.lookup("100 Dexter Ave N, Seattle")
    assert r.candidate.address == "100 DEXTER AVE N, Seattle, WA, 98109"
    assert r.candidate.score == 100
    assert r.pin == DENNY_PIN
    assert r.parcel.feature["geometry"]["type"] == "Polygon"
    assert r.sources == {"locator": lookup.GEOCODE_URL, "parcels": lookup.PARCELS_URL, "lidar": lookup.EPT_URL}


def test_one_request_per_step_naming_the_project(server):
    lookup.lookup("100 Dexter Ave N, Seattle")
    assert [r.full_url.split("?")[0] for r in server.requests] == [lookup.GEOCODE_URL, lookup.PARCELS_URL]
    for r in server.requests:
        assert "site-to-seasons" in r.get_header("User-agent")
        assert r.full_url.startswith("https://")
        assert "token" not in r.full_url.lower() and "key=" not in r.full_url.lower()


def test_queries_ask_for_epsg_2926(server):
    lookup.lookup("100 Dexter Ave N, Seattle")
    geo_q = dict(urllib.parse.parse_qsl(server.requests[0].full_url.split("?")[1]))
    par_q = dict(urllib.parse.parse_qsl(server.requests[1].full_url.split("?")[1]))
    assert geo_q["outSR"] == "2926" and "PIN" in geo_q["outFields"]
    assert par_q["inSR"] == "2926" and par_q["outSR"] == "2926"
    assert par_q["geometryType"] == "esriGeometryPoint"
    x, y = map(float, par_q["geometry"].split(","))
    assert (round(x), round(y)) == (1268403, 229502)  # the locator's address point


# --- low score ------------------------------------------------------------------

def test_low_score_fails_and_lists_the_candidates(server):
    with pytest.raises(lookup.LowScore) as exc:
        lookup.lookup("100 Dexter Ave S, Seattle")
    msg = str(exc.value)
    assert "94.9" in msg and "< 95" in msg
    assert "100 DEXTER AVE N, Seattle, WA, 98109" in msg
    assert 'python -m s2s.lookup --address "100 DEXTER AVE N, Seattle, WA, 98109"' in msg
    assert len(server.requests) == 1  # no parcel query after a failed geocode


def test_threshold_is_95_and_can_be_lowered_explicitly(server):
    assert lookup.MIN_SCORE == 95
    r = lookup.lookup("100 Dexter Ave S, Seattle", min_score=90)
    assert r.pin == DENNY_PIN


def test_no_candidates_says_so(server):
    with pytest.raises(lookup.LowScore, match="no match"):
        lookup.lookup("100 Dexter Ave N, Bellevue")


def test_best_candidate_is_the_highest_score():
    cands = lookup.parse_candidates(
        {
            "candidates": [
                {"address": "B", "score": 96, "location": {"x": 1, "y": 2}, "attributes": {}},
                {"address": "A", "score": 100, "location": {"x": 3, "y": 4}, "attributes": {"PIN": "1"}},
            ]
        }
    )
    assert lookup.best_candidate("q", cands).address == "A"


# --- no parcel at the point --------------------------------------------------------

def test_no_parcel_at_the_point(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", FakeServer(parcels="parcels_none.json"))
    with pytest.raises(lookup.NoParcel, match="no King County parcel"):
        lookup.lookup("100 Dexter Ave N, Seattle")


def test_recorded_roadway_point_has_no_parcel():
    with pytest.raises(lookup.NoParcel):
        lookup.pick_parcel(_load("parcels_none.json"), 1268100.0, 229500.0)


# --- point on a parcel boundary -------------------------------------------------------

BOUNDARY = (1268918.1549931616, 228336.03853207082)


def test_boundary_point_touches_two_parcels():
    fc = _load("parcels_boundary.json")
    assert sorted(f["properties"]["PIN"] for f in fc["features"]) == ["0660000215", "0660000220"]


def test_boundary_point_takes_the_locators_pin():
    feat = lookup.pick_parcel(_load("parcels_boundary.json"), *BOUNDARY, locator_pin="0660000220")
    assert feat["properties"]["PIN"] == "0660000220"


def test_boundary_point_without_a_locator_pin_fails_naming_both():
    with pytest.raises(lookup.NoParcel) as exc:
        lookup.pick_parcel(_load("parcels_boundary.json"), *BOUNDARY)
    assert "0660000215" in str(exc.value) and "0660000220" in str(exc.value)


def test_point_inside_one_of_several_parcels_takes_that_one():
    # 5 ft south-east of the shared edge, inside 0660000220.
    feat = lookup.pick_parcel(_load("parcels_boundary.json"), BOUNDARY[0] + 4, BOUNDARY[1] - 4)
    assert feat["properties"]["PIN"] == "0660000220"


def test_boundary_end_to_end_uses_the_locator_pin(monkeypatch):
    fake = FakeServer(geocode={"2111 7th Ave, Seattle": "geocode_good.json"}, parcels="parcels_boundary.json")
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    # The good geocode carries PIN 1991201077, which is neither boundary parcel.
    with pytest.raises(lookup.NoParcel, match="boundary"):
        lookup.lookup("2111 7th Ave, Seattle")


# --- HTTP failures --------------------------------------------------------------------

def test_http_error_is_clear(monkeypatch):
    def fail(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    with pytest.raises(lookup.HttpError) as exc:
        lookup.lookup("100 Dexter Ave N, Seattle")
    assert "address locator" in str(exc.value) and "HTTP 503" in str(exc.value)


def test_network_failure_is_clear(monkeypatch):
    def fail(req, timeout=None):
        raise urllib.error.URLError("Name or service not known")

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    with pytest.raises(lookup.HttpError, match="cannot reach"):
        lookup.lookup("100 Dexter Ave N, Seattle")


def test_arcgis_error_body_is_an_error(monkeypatch):
    body = json.dumps({"error": {"code": 400, "message": "Invalid query"}}).encode()
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: io.BytesIO(body))
    with pytest.raises(lookup.HttpError, match="400: Invalid query"):
        lookup.lookup("100 Dexter Ave N, Seattle")


# --- LiDAR box and cache --------------------------------------------------------------

def test_lidar_box_is_parcel_plus_300_m_and_a_margin():
    from shapely.geometry import shape

    geom = _load("parcels_good.json")["features"][0]["geometry"]
    w, s, e, n = shape(geom).bounds
    bw, bs, be, bn = lookup.lidar_bounds(geom)
    pad_ft = (bw - w) * -1
    assert lookup.FETCH_BUFFER_M == 310.0
    assert pad_ft == pytest.approx(310.0 * 3.2808333, rel=1e-6)
    assert (be - e, bn - n, s - bs) == pytest.approx((pad_ft, pad_ft, pad_ft))


def test_lidar_pipeline_reads_the_3dep_ept_and_writes_laz(tmp_path):
    stages = lookup.lidar_pipeline((1, 2, 3, 4), tmp_path / "t.laz")
    assert stages[0]["type"] == "readers.ept" and stages[0]["filename"] == lookup.EPT_URL
    assert "WA_KingCo_1_2021" in lookup.EPT_URL
    assert stages[-1]["type"] == "writers.las" and stages[-1]["compression"] == "laszip"
    assert stages[-1]["a_srs"] == "EPSG:2926"


def _fake_fetch(calls):
    def fetch(geometry, out):
        calls.append(geometry)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(TILE, out)
        return 1234

    return fetch


def test_write_site_caches_parcel_lidar_and_site_json(server, tmp_path):
    calls = []
    r = lookup.lookup("100 Dexter Ave N, Seattle")
    out = lookup.write_site(r, tmp_path, fetch=_fake_fetch(calls), today=date(2026, 12, 3))
    d = tmp_path / "data" / "raw" / "sites" / DENNY_PIN
    assert out == d / "site.json"
    assert sorted(p.name for p in d.iterdir()) == ["parcel.geojson", "site.json", "tile.laz"]
    rec = json.loads(out.read_text())
    assert rec["address"] == "100 DEXTER AVE N, Seattle, WA, 98109"
    assert rec["query"] == "100 Dexter Ave N, Seattle"
    assert rec["pin"] == DENNY_PIN and rec["city"] == "Seattle"
    assert rec["fetched"] == "2026-12-03"
    assert rec["sources"]["locator"] == lookup.GEOCODE_URL and rec["sources"]["lidar"] == lookup.EPT_URL
    assert rec["centroid"]["lat"] == pytest.approx(47.618, abs=0.002)
    assert rec["centroid"]["lon"] == pytest.approx(-122.342, abs=0.002)
    assert rec["area_m2"] == pytest.approx(18723, rel=0.01)  # data/README.md
    assert rec["sha256"]["tile.laz"] == lookup.sha256(d / "tile.laz")
    assert rec["sha256"]["parcel.geojson"] == lookup.sha256(d / "parcel.geojson")
    assert rec["lidar_points"] == 1234 and len(calls) == 1


def test_cached_parcel_loads_as_a_parcel(server, tmp_path):
    from s2s.parcel import load_parcel

    r = lookup.lookup("100 Dexter Ave N, Seattle")
    lookup.write_site(r, tmp_path, with_lidar=False)
    p = load_parcel(tmp_path / "data/raw/sites" / DENNY_PIN / "parcel.geojson")
    assert p.pin == DENNY_PIN and p.address == "100 DEXTER AVE N, Seattle, WA, 98109"


def test_existing_tile_is_reused_unless_refresh(server, tmp_path):
    calls = []
    r = lookup.lookup("100 Dexter Ave N, Seattle")
    lookup.write_site(r, tmp_path, fetch=_fake_fetch(calls))
    lookup.write_site(r, tmp_path, fetch=_fake_fetch(calls))
    assert len(calls) == 1
    rec = json.loads((tmp_path / "data/raw/sites" / DENNY_PIN / "site.json").read_text())
    assert rec["lidar_points"] == 1234
    lookup.write_site(r, tmp_path, fetch=_fake_fetch(calls), refresh=True)
    assert len(calls) == 2


def test_cached_site_resolves_offline_by_pin(server, tmp_path):
    r = lookup.lookup("100 Dexter Ave N, Seattle")
    lookup.write_site(r, tmp_path, with_lidar=False)
    # Denny Park is also a fixed site; with only the lookup cache present the
    # cached files are used.
    s = site.resolve(DENNY_PIN, root=tmp_path)
    assert s.pin == DENNY_PIN and s.parcel_path == f"data/raw/sites/{DENNY_PIN}/parcel.geojson"
    assert site.resolve("100 Dexter Ave N, Seattle", root=tmp_path) == s


# --- CLI ----------------------------------------------------------------------------

def test_cli_writes_the_site_and_prints_the_next_step(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lookup, "REPO", tmp_path)
    assert lookup.main(["--address", "100 Dexter Ave N, Seattle", "--no-lidar"]) == 0
    out = capsys.readouterr().out
    assert DENNY_PIN in out and 'python -m s2s.terrain --address "100 DEXTER AVE N' in out
    assert (tmp_path / "data/raw/sites" / DENNY_PIN / "site.json").is_file()


def test_cli_exits_1_with_the_candidates_on_a_low_score(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lookup, "REPO", tmp_path)
    assert lookup.main(["--address", "100 Dexter Ave S, Seattle"]) == 1
    err = capsys.readouterr().err
    assert "100 DEXTER AVE N" in err and "94.9" in err
    assert not (tmp_path / "data").exists()


# --- network boundary -----------------------------------------------------------------

NETWORK_IMPORTS = ("urllib.request", "http.client", "import requests", "import socket", "urlopen")


@pytest.mark.parametrize("module", ["site", "parcel", "terrain", "scene", "plan", "viewer", "sun", "calendar", "shade"])
def test_only_lookup_touches_the_geodata_services(module):
    src = (Path(lookup.__file__).parent / f"{module}.py").read_text()
    assert not any(s in src for s in NETWORK_IMPORTS), f"s2s/{module}.py must stay offline"
    assert "gismaps.kingcounty.gov" not in src and "usgs-lidar-public" not in src


def test_fetch_data_reuses_the_lookup_services():
    src = (Path(lookup.__file__).parents[1] / "scripts" / "fetch_data.py").read_text()
    assert "from s2s.lookup import" in src
    assert "gismaps.kingcounty.gov" not in src  # one copy of each URL, in s2s.lookup
