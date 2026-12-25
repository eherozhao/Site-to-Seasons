"""Building footprints and street centrelines, replayed from real
responses recorded by scripts/make_context_fixtures.py. No network."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from s2s import footprints as fp
from s2s import lookup

FIX = Path(__file__).resolve().parent / "fixtures" / "context"
RECORDED = json.loads((FIX / "recorded.json").read_text())
BOXES = {
    "seattle": ((1268900.0, 228300.0, 1269030.0, 228430.0), "EPSG:2926"),
    "austin": ((3127300.0, 10082280.0, 3127450.0, 10082430.0), "EPSG:2277"),
    "vancouver": ((492760.0, 5456480.0, 492830.0, 5456550.0), "EPSG:26910"),
}


def _key(url, params):
    h = hashlib.sha256((url + "?" + json.dumps(params, sort_keys=True)).encode()).hexdigest()[:16]
    return "-".join(h[i : i + 4] for i in range(0, 16, 4))  # groups of 4: no digit run reads as an account ID


def replay(calls=None, fail=()):
    """A get_json that answers from the recording; URLs containing any of
    ``fail`` raise as a dead service would."""

    def get(url, params, what):
        if calls is not None:
            calls.append((url, params))
        if any(f in url for f in fail):
            raise lookup.HttpError(f"{what}: HTTP 503")
        hit = RECORDED.get(_key(url, params))
        if hit is None:
            raise lookup.HttpError(f"{what}: not recorded")
        return hit["response"]

    return get


def _touches(coords, box):
    """The coordinates' bounding box meets ``box`` (both in the site's CRS)."""
    w, s, e, n = box
    xs, ys = [c[0] for c in coords], [c[1] for c in coords]
    return min(xs) <= e and max(xs) >= w and min(ys) <= n and max(ys) >= s


@pytest.mark.parametrize("city", sorted(BOXES))
def test_footprints_come_from_the_city_layer_in_the_site_crs(city):
    box, crs = BOXES[city]
    fc, layer = fp.fetch_buildings(city, box, crs, replay())
    assert layer is fp.BUILDINGS[city]
    assert fc["crs"]["properties"]["name"] == crs and fc["features"]
    for f in fc["features"]:
        assert f["geometry"]["type"] == "Polygon" and f["properties"]["source"] == layer.name
        ring = f["geometry"]["coordinates"][0]
        assert ring[0] == ring[-1] and len(ring) >= 4
        assert _touches(ring, box), ring[:2]  # a footprint crossing the box edge comes whole


@pytest.mark.parametrize("city", sorted(BOXES))
def test_streets_carry_a_kind_and_stay_in_the_site_crs(city):
    box, crs = BOXES[city]
    fc, layers = fp.fetch_streets(city, box, crs, replay())
    assert layers == list(fp.STREETS[city])
    assert fc["features"]
    for f in fc["features"]:
        assert f["properties"]["kind"] in fp.KINDS
        assert _touches(f["geometry"]["coordinates"], box)


def test_vancouver_lanes_are_alleys():
    box, crs = BOXES["vancouver"]
    fc, _ = fp.fetch_streets("vancouver", box, crs, replay())
    assert "alley" in {f["properties"]["kind"] for f in fc["features"]}


def test_a_dead_city_layer_falls_back_to_openstreetmap():
    box, crs = BOXES["austin"]
    calls, logs = [], []
    fc, layer = fp.fetch_buildings(
        "austin", box, crs, replay(calls, fail=("UTILITIESCOMMUNICATION",)), logs.append
    )
    assert layer is fp.OSM and "ODbL" in layer.licence
    assert fc["features"] and all(f["geometry"]["type"] == "Polygon" for f in fc["features"])
    assert any("trying OpenStreetMap" in m for m in logs)
    assert [u for u, _ in calls][
        -1
    ] in fp.OVERPASS_MIRRORS  # the first mirror was not recorded: the second answered


def test_arcgis_pages_until_the_transfer_limit_clears():
    seen = []

    def get(url, params, what):
        seen.append(params["resultOffset"])
        page = params["resultOffset"] // fp.PAGE
        feat = {
            "type": "Feature",
            "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]},
        }
        return {"features": [feat], "properties": {"exceededTransferLimit": page < 2}}

    feats = fp.fetch_arcgis(fp.BUILDINGS["seattle"], (0, 0, 1, 1), "EPSG:2926", get)
    assert seen == [0, fp.PAGE, 2 * fp.PAGE] and len(feats) == 3


@pytest.mark.parametrize(
    "city,props,kind",
    [
        ("seattle", {"SEGMENT_TYPE": 5, "ARTERIAL_CODE": 0, "SND_FEACODE": 1}, "alley"),
        ("seattle", {"SEGMENT_TYPE": 1, "ARTERIAL_CODE": 1, "SND_FEACODE": 5}, "arterial"),
        ("seattle", {"SEGMENT_TYPE": 1, "ARTERIAL_CODE": 0, "SND_FEACODE": 1}, "local"),
        ("seattle", {"SEGMENT_TYPE": 9, "ARTERIAL_CODE": 0, "SND_FEACODE": 85}, None),  # railroad
        ("austin", {"ROAD_CLASS": 6}, "local"),
        ("austin", {"ROAD_CLASS": 4}, "arterial"),
        ("austin", {"ROAD_CLASS": 12}, None),  # driveway
        ("vancouver", {"streetuse": "Residential"}, "local"),
        ("vancouver", {"streetuse": "Secondary Arterial"}, "arterial"),
        ("vancouver", {"_lane": True}, "alley"),
        ("austin", {"highway": "residential"}, "local"),  # OpenStreetMap, any city
        ("austin", {"highway": "footway"}, None),
        ("austin", {"highway": "service", "service": "alley"}, "alley"),
    ],
)
def test_street_kinds(city, props, kind):
    assert fp.street_kind(props, city) == kind


def test_write_context_caches_files_with_sources_and_checksums(tmp_path):
    box, crs = BOXES["seattle"]
    w, s, e, n = box
    parcel = {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, s]]]}
    out = fp.write_context(tmp_path, parcel, crs, "seattle", replay(), today=date(2026, 12, 3), buffer_m=0.0)
    rec = json.loads(out.read_text())
    assert out.name == fp.CONTEXT_FILE and rec["fetched"] == "2026-12-03"
    assert rec["buildings"]["source"] == fp.BUILDINGS["seattle"].name and rec["buildings"]["count"] >= 1
    assert "City of Seattle" in rec["buildings"]["licence"] and rec["streets"]["count"] >= 1
    for name in (fp.BUILDINGS_FILE, fp.STREETS_FILE):
        assert rec["sha256"][name] == hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    assert rec["extent"] == pytest.approx(list(box), abs=0.01)


def test_licences_are_recorded_in_data_readme():
    readme = (Path(__file__).resolve().parents[1] / "data" / "README.md").read_text()
    for layer in [*fp.BUILDINGS.values(), *(lay for ls in fp.STREETS.values() for lay in ls), fp.OSM]:
        assert layer.name in readme, layer.name


def test_lookup_fetches_the_context_once(tmp_path):
    class R:
        parcel = type("P", (), {"feature": {"geometry": {"type": "Polygon", "coordinates": []}}})()
        source = type("S", (), {"crs": "EPSG:2926"})()
        city = "seattle"

    calls = []

    def write(site_dir, geom, crs, city):
        calls.append((crs, city))
        (Path(site_dir) / fp.CONTEXT_FILE).write_text("{}")
        return Path(site_dir) / fp.CONTEXT_FILE

    lookup.fetch_context(tmp_path, R(), write=write)
    lookup.fetch_context(tmp_path, R(), write=write)
    assert calls == [("EPSG:2926", "seattle")]
