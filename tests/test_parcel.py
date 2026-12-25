"""parcel polygons load from disk in EPSG:2926 and buffer in metres."""

import json

import pytest
from shapely.geometry import box

from s2s import parcel
from s2s.grid import FT_PER_M
from s2s.site import UnsupportedAddress


def test_loads_the_spheres_parcel_fixture(fixtures):
    p = parcel.load_parcel(fixtures / "parcel_spheres.geojson")
    assert p.pin == "0660000220"
    assert p.crs == "EPSG:2926"
    assert p.geometry.is_valid
    # About 1,808 m2 (19,463 sq ft US survey).
    assert p.area_m2 == pytest.approx(1808, rel=0.01)


def test_buffered_bounds_are_in_feet_for_a_metre_buffer(fixtures):
    p = parcel.load_parcel(fixtures / "parcel_spheres.geojson")
    west, south, east, north = p.geometry.bounds
    bw, bs, be, bn = p.buffered_bounds(30.0)
    pad = 30.0 * FT_PER_M
    assert (bw, bs, be, bn) == pytest.approx((west - pad, south - pad, east + pad, north + pad))


def test_rejects_a_parcel_in_another_crs(tmp_path, fixtures):
    fc = json.loads((fixtures / "parcel_spheres.geojson").read_text())
    fc["crs"] = {"type": "name", "properties": {"name": "EPSG:4326"}}
    bad = tmp_path / "bad.geojson"
    bad.write_text(json.dumps(fc))
    with pytest.raises(ValueError, match="EPSG:2926"):
        parcel.load_parcel(bad)


def test_rejects_more_than_one_feature(tmp_path, fixtures):
    fc = json.loads((fixtures / "parcel_spheres.geojson").read_text())
    fc["features"] = fc["features"] * 2
    bad = tmp_path / "two.geojson"
    bad.write_text(json.dumps(fc))
    with pytest.raises(ValueError, match="one parcel"):
        parcel.load_parcel(bad)


def test_for_address_reads_the_stored_polygon(tmp_path, fixtures):
    # Point the demo site at the fixture instead of data/raw/.
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "parcel.geojson").write_text(
        (fixtures / "parcel_spheres.geojson").read_text()
    )
    p = parcel.for_address("2111 7th Ave, Seattle", root=tmp_path)
    assert p.pin == "0660000220"


def test_for_address_rejects_other_addresses(tmp_path):
    with pytest.raises(UnsupportedAddress):
        parcel.for_address("1600 Pennsylvania Ave", root=tmp_path)


def test_for_address_checks_the_stored_pin(tmp_path, fixtures):
    fc = json.loads((fixtures / "parcel_spheres.geojson").read_text())
    fc["features"][0]["properties"]["PIN"] = "9999999999"
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "parcel.geojson").write_text(json.dumps(fc))
    with pytest.raises(ValueError, match="0660000220"):
        parcel.for_address("2111 7th Ave, Seattle", root=tmp_path)


def test_mini_parcel_fixture_is_a_small_square(fixtures):
    p = parcel.load_parcel(fixtures / "mini_parcel.geojson")
    assert p.geometry.equals(box(*p.geometry.bounds))
    assert p.area_m2 == pytest.approx(100, rel=0.01)
