"""six plant categories, their growth curves and seasonal looks."""

import copy

import pytest
import yaml

from s2s import plants
from tests.blender_safe import assert_blender_safe

SIX = ["canopy_tree", "understory_tree", "large_shrub", "small_shrub", "perennial", "groundcover"]
SEASONS = ["spring", "summer", "fall", "winter"]


@pytest.fixture(scope="module")
def cats():
    return plants.load_categories(plants.DEFAULT_CATEGORIES)


def test_the_six_spec_categories_in_order(cats):
    assert list(cats) == SIX
    assert [c.index for c in cats.values()] == list(range(6))


def test_mature_sizes_sit_in_the_spec_ranges(cats):
    # (Placeholders for the practitioner to correct).
    ranges = {
        "canopy_tree": ((15, 25), (8, 12), 20),
        "understory_tree": ((5, 8), (4, 6), 10),
        "large_shrub": ((2.5, 4), (2, 3), 6),
        "small_shrub": ((0.6, 1.5), (0.6, 1.2), 4),
        "perennial": ((0.3, 1.2), (0.3, 0.9), 2),
        "groundcover": ((0.1, 0.3), (0.3, 3.0), 3),
    }
    for key, ((h0, h1), (s0, s1), years) in ranges.items():
        c = cats[key]
        assert h0 <= c.mature_height_m <= h1, key
        assert s0 <= c.mature_spread_m <= s1, key
        assert c.years_to_maturity >= years if key == "canopy_tree" else c.years_to_maturity == years, key


def test_canopy_tree_reaches_about_60_percent_at_year_10(cats):
    c = cats["canopy_tree"]
    assert c.growth_fraction(10) == pytest.approx(0.6, abs=0.03)
    assert c.height_m(10) == pytest.approx(0.6 * c.mature_height_m, rel=0.05)


@pytest.mark.parametrize("key", SIX)
def test_growth_is_monotonic_and_ends_at_maturity(cats, key):
    c = cats[key]
    years = [y / 4 for y in range(0, 4 * 40)]
    h = [c.height_m(y) for y in years]
    s = [c.spread_m(y) for y in years]
    assert all(b >= a for a, b in zip(h, h[1:]))
    assert all(b >= a for a, b in zip(s, s[1:]))
    assert 0 < c.height_m(0) < c.mature_height_m
    assert c.height_m(c.years_to_maturity) == pytest.approx(c.mature_height_m)
    assert c.height_m(c.years_to_maturity + 15) == pytest.approx(c.mature_height_m)
    assert c.spread_m(c.years_to_maturity) == pytest.approx(c.mature_spread_m)


def test_growth_years_0_3_10_differ_for_every_category(cats):
    for c in cats.values():
        h0, h3, h10 = (c.height_m(y) for y in (0, 3, 10))
        assert h0 < h3 <= h10, c.key


def test_negative_years_are_rejected(cats):
    with pytest.raises(ValueError):
        cats["canopy_tree"].height_m(-1)


@pytest.mark.parametrize("key", SIX)
def test_every_category_has_a_look_for_every_season(cats, key):
    c = cats[key]
    for season in SEASONS:
        look = c.look(season)
        assert len(look.color) == 3 and all(0 <= v <= 1 for v in look.color)
        assert 0 < look.foliage <= 1
        assert 0 < look.height_factor <= 1
    with pytest.raises(ValueError):
        c.look("monsoon")


def test_seasonal_looks_follow_the_spec(cats):
    # Deciduous canopy loses its leaves, perennials die back, groundcover is evergreen.
    canopy, perennial, ground = cats["canopy_tree"], cats["perennial"], cats["groundcover"]
    assert canopy.look("winter").foliage < 0.5 <= canopy.look("summer").foliage
    assert canopy.look("fall").color != canopy.look("summer").color
    assert perennial.look("winter").height_factor < 0.5
    assert ground.leaf == "evergreen"
    assert ground.look("winter").foliage == ground.look("summer").foliage
    assert cats["understory_tree"].look("spring").color != cats["understory_tree"].look("summer").color


def _raw():
    return yaml.safe_load(plants.DEFAULT_CATEGORIES.read_text())


def _write(tmp_path, doc):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(doc, sort_keys=False))
    return p


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda d: d["categories"].pop("groundcover"), "six"),
        (lambda d: d["categories"]["canopy_tree"].pop("mature_height_m"), "mature_height_m"),
        (lambda d: d["categories"]["canopy_tree"].update(form="blob"), "form"),
        (lambda d: d["categories"]["canopy_tree"].update(leaf="sometimes"), "leaf"),
        (lambda d: d["categories"]["canopy_tree"].update(planted_fraction=1.5), "planted_fraction"),
        (lambda d: d["categories"]["canopy_tree"]["looks"].pop("winter"), "winter"),
        (lambda d: d["categories"]["canopy_tree"]["looks"]["fall"].update(color="orange"), "color"),
        (lambda d: d["categories"]["canopy_tree"].update(mature_height_m=-3), "mature_height_m"),
    ],
)
def test_schema_errors_name_the_problem(tmp_path, mutate, match):
    doc = copy.deepcopy(_raw())
    mutate(doc)
    with pytest.raises(plants.CategoryError, match=match):
        plants.load_categories(_write(tmp_path, doc))


def test_fallback_yaml_reader_matches_pyyaml():
    # Blender has no PyYAML; plants.py carries a reader for the subset the file uses.
    text = plants.DEFAULT_CATEGORIES.read_text()
    assert plants.parse_yaml_subset(text) == yaml.safe_load(text)


def test_fallback_yaml_reader_refuses_what_it_cannot_read():
    with pytest.raises(plants.CategoryError):
        plants.parse_yaml_subset("a: &anchor 1\nb: *anchor\n")
    with pytest.raises(plants.CategoryError):
        plants.parse_yaml_subset("a:\n  - 1\n  - 2\n")


def test_runs_in_blenders_python():
    assert_blender_safe("s2s.plants")


# --- Habits, accents and the naturalistic forms ----------------------

def _rgb(c):
    return tuple(round(v * 255) for v in c)


def test_forms_include_the_naturalistic_shapes():
    assert set(plants.FORMS) >= {"tree", "mound", "tuft", "mat", "flower", "fern"}


def test_a_category_without_habits_has_its_own_default(cats):
    c = cats["canopy_tree"]
    h = c.habit(None)
    assert h.form == "tree" and h.height_scale == 1.0
    assert h.look("summer") == c.look("summer")


def test_perennial_habits_make_a_meadow(cats):
    p = cats["perennial"]
    assert {"grass", "low_grass", "tall_grass", "fern"} <= set(p.habits)
    flowers = [k for k in p.habits if k.startswith("flower_")]
    assert len(flowers) >= 3  # drifts in a few colours
    assert p.habit("grass").form == "tuft"
    assert p.habit("fern").form == "fern"
    assert all(p.habit(k).form == "flower" for k in flowers)
    assert p.habit("low_grass").height_scale < 1 < p.habit("tall_grass").height_scale
    blooms = {p.habit(k).look("summer").accent for k in flowers}
    assert len(blooms) == len(flowers)
    for k in flowers:
        assert p.habit(k).look("summer").accent != p.habit(k).look("summer").color


def test_unknown_habit_is_an_error(cats):
    with pytest.raises(ValueError, match="habit"):
        cats["perennial"].habit("cactus")


def test_winter_is_straw_grass_and_bare_trees(cats):
    grass = cats["perennial"].habit("grass").look("winter")
    r, g, b = _rgb(grass.color)
    assert r > g > b and r > 150  # straw, not green
    for key in ("canopy_tree", "understory_tree"):
        assert cats[key].look("winter").foliage <= 0.1, key


def test_fall_is_warm(cats):
    for key in ("canopy_tree", "understory_tree"):
        r, g, b = _rgb(cats[key].look("fall").color)
        assert r > g > b, key
    r, g, b = _rgb(cats["perennial"].habit("grass").look("fall").color)
    assert r > g > b


def test_ferns_and_groundcover_stay_green_in_winter(cats):
    for look in (cats["perennial"].habit("fern").look("winter"), cats["groundcover"].look("winter")):
        r, g, b = _rgb(look.color)
        assert g > r and g > b


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda d: d["categories"]["perennial"]["habits"]["fern"].update(form="blob"), "form"),
        (lambda d: d["categories"]["perennial"]["habits"]["tall_grass"].update(height_scale=0), "height_scale"),
        (lambda d: d["categories"]["perennial"]["habits"]["fern"]["looks"].pop("winter"), "winter"),
        (lambda d: d["categories"]["perennial"]["habits"]["flower_violet"]["looks"]["summer"].update(accent="x"), "accent"),
    ],
)
def test_habit_schema_errors_name_the_problem(tmp_path, mutate, match):
    doc = copy.deepcopy(_raw())
    mutate(doc)
    with pytest.raises(plants.CategoryError, match=match):
        plants.load_categories(_write(tmp_path, doc))
