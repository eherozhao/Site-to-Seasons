"""an address resolves to one stored King County parcel, offline."""

import pytest

from s2s import site
from s2s.site import UnsupportedAddress


@pytest.fixture(autouse=True)
def empty_repo(tmp_path_factory, monkeypatch):
    """Resolve against an empty data/raw/, not whatever this checkout has cached."""
    monkeypatch.setattr(site, "REPO", tmp_path_factory.mktemp("repo"))


@pytest.mark.parametrize(
    "address",
    [
        "2111 7th Ave, Seattle",
        "2111 7TH AVE, Seattle, WA, 98121",
        "  2111 Seventh Avenue,  seattle wa ",
        "2111 7th Ave",
    ],
)
def test_demo_address_resolves_to_spheres_parcel(address):
    s = site.resolve(address)
    assert s.key == "spheres"
    assert s.pin == "0660000220"
    assert s.parcel_path == "data/raw/parcel.geojson"
    assert s.lidar_path == "data/raw/tile.laz"


def test_fallback_address_resolves_to_denny_park():
    s = site.resolve("100 Dexter Ave N, Seattle")
    assert s.key == "denny_park"
    assert s.pin == "1991201077"


@pytest.mark.parametrize("address", ["2112 7th Ave, Seattle", "2111 7th Ave, Tacoma", "1 Main St", ""])
def test_other_addresses_are_rejected(address):
    with pytest.raises(UnsupportedAddress):
        site.resolve(address)


def test_unsupported_address_is_a_value_error():
    assert issubclass(UnsupportedAddress, ValueError)


def test_default_site_is_the_spheres_block():
    assert site.default_site({}).key == "spheres"


def test_fallback_is_chosen_by_config():
    assert site.default_site({"S2S_SITE": "denny_park"}).key == "denny_park"


def test_unknown_configured_site_is_rejected():
    with pytest.raises(UnsupportedAddress):
        site.default_site({"S2S_SITE": "pike_place"})


def test_resolution_needs_no_network(monkeypatch):
    import socket

    def no_network(*args, **kwargs):
        raise AssertionError("site resolution must not open a socket")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    assert site.resolve("2111 7th Ave, Seattle").key == "spheres"


# --- Looked-up sites cached under data/raw/sites/<PIN>/ --------------

import json  # noqa: E402

CAL_ANDERSON = {
    "address": "1635 11TH AVE, Seattle, WA, 98122",
    "query": "1635 11th Ave, Seattle",
    "pin": "6003500490",
    "city": "Seattle",
    "centroid": {"lat": 47.617, "lon": -122.319},
    "files": {"parcel": "parcel.geojson", "lidar": "tile.laz"},
}


@pytest.fixture
def cache(tmp_path):
    d = tmp_path / "data" / "raw" / "sites" / CAL_ANDERSON["pin"]
    d.mkdir(parents=True)
    (d / "site.json").write_text(json.dumps(CAL_ANDERSON))
    return tmp_path


@pytest.mark.parametrize(
    "address",
    [
        "1635 11th Ave, Seattle",
        "1635 11TH AVE, Seattle, WA, 98122",
        "1635 11th Avenue seattle wa",
        "1635 11th Ave",
        "6003500490",
    ],
)
def test_cached_site_resolves_by_address_or_pin(cache, address):
    s = site.resolve(address, root=cache)
    assert s.pin == "6003500490"
    assert s.address == "1635 11TH AVE, Seattle, WA, 98122"
    assert s.parcel_path == "data/raw/sites/6003500490/parcel.geojson"
    assert s.lidar_path == "data/raw/sites/6003500490/tile.laz"
    assert (s.lat, s.lon) == (47.617, -122.319)


@pytest.mark.parametrize("address", ["1635 11th Ave W, Seattle", "1635 11th Ave, Kent", "1636 11th Ave, Seattle"])
def test_cached_site_needs_the_same_street_and_city(cache, address):
    with pytest.raises(UnsupportedAddress):
        site.resolve(address, root=cache)


def test_fixed_sites_still_resolve_with_a_cache(cache):
    assert site.resolve("2111 7th Ave, Seattle", root=cache).key == "spheres"
    assert site.resolve("100 Dexter Ave N", root=cache).key == "denny_park"
    assert site.resolve("0660000220", root=cache).key == "spheres"


def _cached_denny(root):
    d = root / "data/raw/sites/1991201077"
    d.mkdir(parents=True)
    (d / "site.json").write_text(
        json.dumps({**CAL_ANDERSON, "pin": "1991201077", "address": "100 DEXTER AVE N, Seattle, WA, 98109"})
    )


def test_fixed_table_wins_over_a_cached_copy(tmp_path):
    _cached_denny(tmp_path)
    fixed = tmp_path / "data/raw/denny_park/parcel.geojson"
    fixed.parent.mkdir(parents=True)
    fixed.write_text("{}")
    assert site.resolve("100 Dexter Ave N, Seattle", root=tmp_path).key == "denny_park"
    assert site.resolve("1991201077", root=tmp_path).key == "denny_park"


def test_fixed_site_falls_back_to_its_cached_copy_when_not_downloaded(tmp_path):
    _cached_denny(tmp_path)
    s = site.resolve("100 Dexter Ave N, Seattle", root=tmp_path)
    assert s.key == "1991201077"
    assert s.parcel_path == "data/raw/sites/1991201077/parcel.geojson"
    assert site.resolve("1991201077", root=tmp_path).parcel_path == s.parcel_path


def test_fixed_site_without_any_files_still_resolves(tmp_path):
    assert site.resolve("100 Dexter Ave N", root=tmp_path).key == "denny_park"


def test_uncached_address_says_how_to_look_it_up(tmp_path):
    with pytest.raises(UnsupportedAddress) as exc:
        site.resolve("400 Broad St, Seattle", root=tmp_path)
    assert 'python -m s2s.lookup --address "400 Broad St, Seattle"' in str(exc.value)


def test_a_broken_site_json_is_skipped(cache):
    bad = cache / "data/raw/sites/0000000000"
    bad.mkdir()
    (bad / "site.json").write_text("{not json")
    assert [s.pin for s in site.cached_sites(cache)] == ["6003500490"]


def test_configured_site_may_be_a_cached_pin(cache):
    assert site.default_site({"S2S_SITE": "6003500490"}, root=cache).pin == "6003500490"


def test_cache_resolution_needs_no_network(cache, monkeypatch):
    import socket

    def no_network(*args, **kwargs):
        raise AssertionError("site resolution must not open a socket")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    assert site.resolve("1635 11th Ave, Seattle", root=cache).pin == "6003500490"


def test_site_module_is_blender_safe():
    from tests.blender_safe import assert_blender_safe

    assert_blender_safe("s2s.site")


# --- The house letter ------------------------------------------------------


@pytest.mark.parametrize("a, b, same", [
    ("123C NW Example St", "123 C NW EXAMPLE ST, Seattle, WA, 98101", True),
    ("123 c NW Example Street, Seattle", "123C NW EXAMPLE ST", True),
    ("123B NW Example St", "123 C NW EXAMPLE ST", False),
    ("123 NW Example St", "123 C NW EXAMPLE ST", False),
    ("100 E Olive Way", "100 OLIVE WAY", False),  # E is a direction, not a letter
    ("2111 Seventh Avenue, Seattle WA 98121", "2111 7TH AVE", True),
])
def test_a_house_letter_joins_its_number(a, b, same):
    assert (site.normalize_address(a) == site.normalize_address(b)) is same


def test_house_number_splits_number_letter_and_street():
    t = site._tokens
    assert site.house_number(t("123C NW Example St")) == ("123", "c", ["nw", "example", "st"])
    assert site.house_number(t("123 C NW Example St")) == ("123", "c", ["nw", "example", "st"])
    assert site.house_number(t("100 E Olive Way")) == ("100", "", ["e", "olive", "way"])
    assert site.house_number(t("NW Example St")) == ("", "", ["nw", "example", "st"])
