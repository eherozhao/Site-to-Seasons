"""Readable site titles (s2s.labels)."""

from __future__ import annotations

import pytest

from s2s import labels


@pytest.mark.parametrize("address,city,want", [
    ("4612 Berkman Dr, Austin", "Austin", "4612 Berkman Dr"),
    ("4612 BERKMAN DR, AUSTIN, TX, 78723", "Austin", "4612 BERKMAN DR"),
    ("2111 7TH AVE, Seattle, WA, 98121", "Seattle", "2111 7TH AVE"),
    ("251 E 11th Ave, Vancouver, BC", "Vancouver", "251 E 11th Ave"),
    ("5400 Ballard Ave NW, Seattle", "Seattle", "5400 Ballard Ave NW"),
    ("1 Main St", "Seattle", "1 Main St"),
])
def test_street_drops_the_city_state_and_postcode(address, city, want):
    assert labels.street(address, city) == want


def test_the_title_is_the_place_name_when_there_is_one():
    lab = labels.label("2101 N Northlake Way, Seattle", "Seattle", "Gas Works Park", "Wallingford", "1249700185")
    assert lab == {"title": "Gas Works Park", "place": "Wallingford, Seattle", "street": "2101 N Northlake Way",
                   "named": True, "pin": "1249700185"}


def test_the_title_falls_back_to_the_street_address():
    for name in (None, "", "  "):
        lab = labels.label("4612 Berkman Dr, Austin", "Austin", name, "Mueller", "0219160515")
        assert lab["title"] == "4612 Berkman Dr" and lab["named"] is False
        assert lab["place"] == "Mueller, Austin"


def test_the_place_line_is_the_city_alone_without_a_neighbourhood():
    assert labels.place(None, "Austin") == "Austin"
    assert labels.place("", "Austin") == "Austin"
    assert labels.place("Austin", "Austin") == "Austin"
    assert labels.place("Kitsilano", "Vancouver") == "Kitsilano, Vancouver"


def test_labels_use_only_the_standard_library():
    import ast
    from pathlib import Path

    tree = ast.parse(Path(labels.__file__).read_text())
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert mods <= {"__future__", "re"}
