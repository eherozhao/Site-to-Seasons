"""Planting styles as data files (plants/styles/*.yaml)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from s2s import plants, sources, styles, zones
from tests.blender_safe import assert_blender_safe

NAMES = ("hill_country", "meadow", "pnw_woodland")


def test_the_three_styles_have_files():
    assert styles.names() == NAMES


@pytest.mark.parametrize("name", NAMES)
def test_each_style_file_is_complete(name):
    st = styles.load_style(name)
    assert st.name == name and st.title and st.description
    # Every pick list names palette entries, and each tier has a list.
    assert set(st.pick) == set(styles.PICK_KEYS)
    for key, picks in st.pick.items():
        assert picks and all(k in st.palette for k in picks), key
    cats = plants.load_categories(style=st)
    for p in st.palette.values():
        assert p.category in plants.CATEGORY_KEYS
        cats[p.category].habit(p.habit)  # the habit exists (shared or the style's own)
        assert p.spacing_m > 0 and p.species and p.zones and p.role
    for trees, cat in ((st.canopy, "canopy_tree"), (st.understory, "understory_tree")):
        assert trees.trees and trees.zones
        for habit, species in trees.trees:
            cats[cat].habit(habit)
            assert species
    hs = st.hardscape
    assert hs["path"]["surface"] in styles.SURFACES and hs["path"]["width_m"] > 0
    assert hs["bench"]["material"] in styles.BENCH_MATERIALS and hs["boulder"]["sizes_m"]
    assert all(k in st.look for k in styles.LOOK_KEYS)
    # Seasonal colour for every habit the style uses.
    for p in st.palette.values():
        h = cats[p.category].habit(p.habit)
        assert all(h.look(season).color for season in plants.SEASONS)


@pytest.mark.parametrize("name", NAMES)
def test_every_sun_tier_has_a_plant_that_fits_it(name):
    st = styles.load_style(name)
    hours = {"shade": 1.5, "part": 3.5, "sun": max(st.bright_h, 3.0) + 0.1, "full": 9.0}
    for tier, h in hours.items():
        if tier == "sun" and st.bright_h >= zones.FULL_SUN_H:
            continue  # no separate brighter part-sun tier
        for edge in ("", "_edge"):
            picks = st.pick[tier + edge]
            ok = [k for k in picks if st.fits(st.palette[k].category, st.palette[k].habit, h)]
            ok += [k for k in st.fallback if st.fits(st.palette[k].category, st.palette[k].habit, h)]
            assert ok, (name, tier + edge)


@pytest.mark.parametrize("name", ("pnw_woodland", "meadow"))
def test_seattle_styles_keep_unit_2d_zone_rules(name):
    st = styles.load_style(name)
    for p in st.palette.values():
        if p.habit in (st.habits.get(p.category) or {}):
            continue  # the style's own habit, with its own rule
        assert p.zones == zones.allowed(p.category, p.habit), p.key


def test_hill_country_turns_the_sun_rule_round():
    st = styles.load_style("hill_country")
    # Canopy trees go on the sunny ground to make shade, never only in shade.
    assert "full_sun" in st.canopy.zones and "shade" not in st.canopy.zones
    assert st.allowed("canopy_tree", "live_oak") == st.canopy.zones
    # The shade-tolerant plants go under the trees.
    under = {st.palette[k].habit for k in st.pick["canopy"]}
    assert {"yaupon", "turks_cap", "inland_sea_oats"} <= under
    for k in st.pick["canopy"]:
        assert "shade" in st.palette[k].zones
    # The open sunny cells keep the grasses and flowers (bunchgrass
    # led, with bluebonnet and gayfeather; the low daisies edge the path).
    full = {st.palette[k].habit for k in st.pick["full"]}
    assert {"little_bluestem", "lindheimer_muhly", "sideoats_grama", "gulf_muhly", "salvia_greggii",
            "bluebonnet", "gayfeather"} <= full
    keys = list(st.pick["full"])
    grass = {"little_bluestem", "lindheimer", "sideoats", "gulf_muhly"}
    assert sum(k in grass for k in keys) > len(keys) / 2
    assert {"blackfoot_daisy", "damianita"} <= {st.palette[k].habit for k in st.pick["full_edge"]}
    # Agave and prickly pear only on the sunniest cells.
    assert set(st.accents["keys"]) == {"agave", "prickly_pear"} and st.accents["min_hours"] >= zones.FULL_SUN_H
    for k in st.accents["keys"]:
        assert st.palette[k].zones == {"full_sun"}
    assert not st.canopy_shadow_check


def test_hill_country_species_and_hardscape():
    st = styles.load_style("hill_country")
    text = " ".join(p.species_for("full") + p.species_for("shade") for p in st.palette.values())
    text += " ".join(s for _, s in st.canopy.trees + st.understory.trees)
    for name in ("live oak", "cedar elm", "mountain laurel", "cenizo", "agarita", "yaupon", "Gulf muhly",
                 "Lindheimer muhly", "sideoats grama", "blackfoot daisy", "Salvia greggii", "damianita",
                 "lantana", "prickly pear", "agave", "Turk's cap", "inland sea oats"):
        assert name.lower() in text.lower(), name
    assert "limestone" in st.hardscape["path"]["reason"].lower()
    assert "limestone" in st.hardscape["boulder"]["reason"].lower()


def test_hill_country_seasons_are_dry_gold_bloom_plumes_and_evergreen():
    cats = plants.load_categories(style="hill_country")
    muhly = cats["perennial"].habit("gulf_muhly")
    r, g, b = muhly.look("fall").accent
    assert r > g and b > g  # pink plumes in fall
    sideoats = cats["perennial"].habit("sideoats_grama").look("summer").color
    assert sideoats[0] > sideoats[2] + 0.15  # dry-season gold
    oak = cats["canopy_tree"].habit("live_oak")
    assert oak.look("winter").foliage > 0.9  # keeps its leaves
    assert cats["canopy_tree"].habit("cedar_elm").look("winter").foliage < 0.1
    daisy = cats["perennial"].habit("blackfoot_daisy").look("spring")
    assert daisy.accent != daisy.color  # in bloom


def test_hill_country_light_is_warm_hard_and_clear():
    hill, wood = styles.load_style("hill_country").look, styles.load_style("pnw_woodland").look
    assert hill["sun_energy"] > wood["sun_energy"] and hill["sun_angle_deg"] < wood["sun_angle_deg"]
    assert hill["mist_max"] < wood["mist_max"] and hill["fill_strength"] < wood["fill_strength"]
    r, g, b = (int(hill["sky_zenith"][i: i + 2], 16) for i in (1, 3, 5))
    assert b > r + 40  # a clear, deep sky


def test_the_city_picks_the_style():
    assert styles.for_city("austin").name == "hill_country"
    assert styles.for_city("seattle").name == "pnw_woodland"
    assert styles.for_city("vancouver").name == "pnw_woodland"
    for c in sources.CITIES.values():
        assert c.key in styles.load_style(c.style).cities


@pytest.mark.parametrize("name", NAMES)
def test_blenders_yaml_reader_reads_each_style_like_pyyaml(name):
    path = styles.STYLES_DIR / f"{name}.yaml"
    assert plants.parse_yaml_subset(path.read_text()) == yaml.safe_load(path.read_text())


def test_a_style_habit_may_not_replace_a_shared_one(tmp_path):
    src = (styles.STYLES_DIR / "hill_country.yaml").read_text()
    bad = src.replace("    live_oak:\n      label: Texas live oak", "    conifer:\n      label: Texas live oak")
    bad = bad.replace("name: hill_country", "name: clash")
    (tmp_path / "clash.yaml").write_text(bad)
    st = styles.load_style("clash", tmp_path)
    with pytest.raises(plants.CategoryError, match="conifer"):
        plants.load_categories(style=st)


@pytest.mark.parametrize("cut,match", [
    ("  canopy: [\"agarita\"", "pick"),
    ("look:", "look"),
])
def test_an_incomplete_style_is_an_error(tmp_path, cut, match):
    src = (styles.STYLES_DIR / "hill_country.yaml").read_text().replace("name: hill_country", "name: broken")
    lines = src.split("\n")
    if cut == "look:":
        lines = lines[: lines.index("look:")]
    else:
        lines = [ln for ln in lines if not ln.startswith(cut)]
    (tmp_path / "broken.yaml").write_text("\n".join(lines))
    with pytest.raises(styles.StyleError, match=match):
        styles.load_style("broken", tmp_path)


def test_styles_run_in_blenders_python():
    assert_blender_safe("s2s.styles")
    assert_blender_safe("s2s.sources")


def test_style_readme_lists_the_keys():
    text = (styles.STYLES_DIR / "README.md").read_text()
    for key in ("palette", "pick", "canopy", "understory", "hardscape", "habits", "look", "accents", "bright_h"):
        assert f"`{key}`" in text
    assert Path(styles.STYLES_DIR / "hill_country.yaml").is_file()
