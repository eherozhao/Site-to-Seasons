"""s2s.batch (site list, layout, runs, index) and s2s.ranking, offline. The
pipeline is faked; tests/fixtures/batch/index.json is a recorded index."""

from __future__ import annotations

import copy
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from s2s import batch, pipeline, ranking, sources

FIX = Path(__file__).resolve().parent / "fixtures"
REPO = Path(__file__).resolve().parents[1]


# --- the site list ----------------------------------------------------------------

def test_the_site_list_covers_the_three_cities():
    sites = batch.read_sites()
    assert 10 <= len(sites) <= 30
    by = {c: [s for s in sites if s.city == c] for c in sources.CITIES}
    assert all(len(v) >= 3 for v in by.values())
    assert any("2111 7th Ave" in s.address for s in by["seattle"])
    assert any("Dexter Ave N" in s.address for s in by["seattle"])
    assert all(s.note or s.neighbourhood for s in sites)  # The neighbourhood took over the note


def test_site_lines_are_checked(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("# c\n\naustin | 1600 E 6th St, Austin | East\nAustin|6000 Mesa Dr, Austin\n")
    s = batch.read_sites(p)
    assert [(x.city, x.address, x.note) for x in s] == [("austin", "1600 E 6th St, Austin", "East"),
                                                        ("austin", "6000 Mesa Dr, Austin", "")]
    p.write_text("portland | 1 Main St\n")
    with pytest.raises(sources.UnknownCity):
        batch.read_sites(p)
    p.write_text("austin | 1 Main St\naustin | 1 Main St\n")
    with pytest.raises(batch.BatchError, match="twice"):
        batch.read_sites(p)


def test_layout_is_city_then_pin(tmp_path):
    p = batch.site_paths("Austin", "0204080523", tmp_path)
    assert p.out == tmp_path / "output" / "sites" / "austin" / "0204080523"
    assert p.build == tmp_path / "build" / "sites" / "austin" / "0204080523"
    assert p.scene.name == "site.blend" and p.plan.name == "plan.geojson" and p.rel == "austin/0204080523"


@pytest.mark.parametrize("q,m,ok", [
    ("2111 7th Ave, Seattle", "2111 7TH AVE, Seattle, WA, 98121", True),
    ("1904 Dexter St, Austin", "1904 DEXTER, AUSTIN, TX, 78704", True),  # no street type in the answer
    ("2511 Nob Hill Ave N, Seattle", "2511 NOB HILL PL N, Seattle, WA, 98109", False),
    ("2201 Westlake Ave N, Seattle", "2201 WESTLAKE AVE, Seattle, WA, 98121", False),
    ("100 Dexter Ave S, Seattle", "100 DEXTER AVE N, Seattle, WA, 98109", False),
    ("2290 W 4th Ave, Vancouver", "2290 W 4th Ave, Vancouver, BC", True),
    ("2290 W 4th Ave, Vancouver", "2292 W 4th Ave, Vancouver, BC", False),
    # A house number is a number and an optional letter, written either way
    ("123C NW Example St, Seattle", "123 C NW EXAMPLE ST, Seattle, WA, 98101", True),
    ("123 C NW Example St, Seattle", "123 C NW EXAMPLE ST, Seattle, WA, 98101", True),
    ("123c NW Example St", "123C NW EXAMPLE ST, Seattle, WA, 98101", True),
    ("123C NW Example St, Seattle", "123 B NW EXAMPLE ST, Seattle, WA, 98101", False),
    ("123B NW Example St, Seattle", "123 C NW EXAMPLE ST, Seattle, WA, 98101", False),
    ("123 NW Example St, Seattle", "123 C NW EXAMPLE ST, Seattle, WA, 98101", False),
    ("123C NW Example St, Seattle", "123 NW EXAMPLE ST, Seattle, WA, 98101", False),
    ("123C NW Example St, Seattle", "125 C NW EXAMPLE ST, Seattle, WA, 98101", False),
    ("123C NW Example St, Seattle", "123 C NE EXAMPLE ST, Seattle, WA, 98102", False),
    ("123C NW Example St, Seattle", "123 C NW EXAMPLE PL, Seattle, WA, 98101", False),
    ("123C NW Example St, Seattle", "123 C NW SAMPLE ST, Seattle, WA, 98101", False),
    ("100 E Olive Way, Seattle", "100 E OLIVE WAY, Seattle, WA, 98102", True),  # E is the direction
    ("100 E Olive Way, Seattle", "100 OLIVE WAY, Seattle, WA, 98101", False),
])
def test_the_geocoder_must_answer_the_street_asked_for(q, m, ok):
    assert batch.same_street(q, m) is ok


@pytest.mark.parametrize("q,m,near", [
    ("123 NW Example St, Seattle", "123 C NW EXAMPLE ST, Seattle, WA, 98101", True),  # only the letter differs
    ("123B NW Example St, Seattle", "123 C NW EXAMPLE ST, Seattle, WA, 98101", True),
    ("2511 Nob Hill Ave N, Seattle", "2511 NOB HILL PL N, Seattle, WA, 98109", True),  # only the type differs
    ("2201 Westlake Ave N, Seattle", "2201 WESTLAKE AVE, Seattle, WA, 98121", False),  # the direction differs
    ("100 Dexter Ave S, Seattle", "100 DEXTER AVE N, Seattle, WA, 98109", False),
    ("123 NW Example St, Seattle", "125 NW EXAMPLE ST, Seattle, WA, 98101", False),  # another house
    ("123 NW Example St, Seattle", "123 NW SAMPLE ST, Seattle, WA, 98101", False),  # another street
])
def test_a_near_match_differs_only_in_the_letter_or_the_street_type(q, m, near):
    assert batch.near_street(q, m) is near
    assert not batch.same_street(q, m)


def test_every_batch_site_still_matches_its_geocoded_address():
    """The address in batch/sites.txt and the locator's answer match for every site."""
    from s2s.site import normalize_address

    index = json.loads((REPO / "tests" / "fixtures" / "batch" / "index.json").read_text())
    lines = {s.address for s in batch.read_sites(REPO / "batch" / "sites.txt")}
    seen = 0
    for r in index["sites"]:
        if not r.get("matched"):
            continue
        seen += 1
        assert batch.same_street(r["address"], r["matched"]), (r["address"], r["matched"])
        if r["address"] in lines and r["city"] == "seattle":
            assert normalize_address(r["address"]) == normalize_address(r["matched"]) or \
                "dexter" in r["address"].lower()
    assert seen == len(index["sites"])


class _Result:
    def __init__(self, address, area_ft2):
        from s2s import lookup

        self.candidate = lookup.Candidate(address=address, score=100, x=0, y=0)
        self.pin = "X"
        self.source = sources.SEATTLE
        side = area_ft2 ** 0.5
        self.parcel = lookup.ParcelHit("X", {"geometry": {"type": "Polygon", "coordinates": [
            [[0, 0], [side, 0], [side, side], [0, side], [0, 0]]]}}, "")


def test_parks_and_wrong_streets_are_dropped_with_the_reason(tmp_path):
    big = lambda *a: _Result("1 PARK AVE, Seattle", 30000 * 10.76)  # noqa: E731
    wrong = lambda *a: _Result("2 PARK AVE, Seattle", 400 * 10.76)  # noqa: E731
    state = {"sites": {}}
    e = batch.prepare_site(batch.SiteLine("seattle", "1 Park Ave, Seattle"), state, tmp_path, log=lambda *_: None,
                           look=big, write=lambda *a: pytest.fail("must not cache"))
    assert e["status"] == "dropped" and "park or campus" in e["reason"]
    e = batch.prepare_site(batch.SiteLine("seattle", "1 Park Ave, Seattle", line=2), state, tmp_path,
                           log=lambda *_: None, look=wrong)
    assert e["status"] == "dropped" and "different street" in e["reason"]


# --- runs, faked ---------------------------------------------------------------------

def _prepared(tmp_path, n=3):
    state = {"sites": {}}
    for i in range(n):
        city = ("seattle", "austin", "vancouver")[i % 3]
        pin = f"P{i}"
        paths = batch.site_paths(city, pin, tmp_path)
        paths.terrain.mkdir(parents=True)
        for f in ("dem.tif", "dsm.tif", "dsm_occluders.tif"):
            (paths.terrain / f).write_bytes(b"x")
        paths.plan.write_text("{}")
        parcel = tmp_path / "data" / "raw" / "sites" / pin / "parcel.geojson"
        parcel.parent.mkdir(parents=True)
        parcel.write_text("{}")
        state["sites"][f"{city}|{i} Main St"] = {
            "city": city, "address": f"{i} Main St", "status": "prepared", "pin": pin, "key": pin,
            "cityName": sources.city(city).name, "runs": [], "style": sources.city(city).style,
            "parcel": f"data/raw/sites/{pin}/parcel.geojson",
        }
    return state


QUIET = lambda *_: None  # noqa: E731
STEPS_DONE = {"prepare": 1, "shade": 180, "summarize": 1, "render": 12}
SUN = {"seattle": 2.4, "austin": 8.9, "vancouver": 4.2}


class FakeRun:
    """Stands in for s2s.pipeline.run_site; a PIN in ``fail`` fails once."""

    def __init__(self, fail=()):
        self.fail, self.calls = set(fail), []

    def __call__(self, terrain, site, city, out, **kw):
        self.calls.append({"city": city, "out": Path(out), "site": Path(site), **kw})
        if Path(out).name in self.fail:
            self.fail.discard(Path(out).name)
            raise pipeline.PipelineError("blender failed")
        for rel in ("render/render_summer_y10.png", "render/render_winter_y0.png"):
            _write_png(Path(out) / rel, __import__("numpy").random.default_rng(len(rel)).integers(0, 255, (3, 12, 16)))
        (Path(out) / "sun_hours").mkdir(parents=True, exist_ok=True)
        (Path(out) / "sun_hours" / "sun_hours_annual.png").write_bytes(b"x")
        return {"status": "SUCCEEDED", "steps": dict(STEPS_DONE), "seconds": {"prepare": 1.0, "shade": 2.0}}


@pytest.fixture
def staged(monkeypatch):
    """viewer.stage writes a stub page with the city's sun."""
    from s2s import site, viewer

    def stage(out, parcel=None, site=None, **kw):
        g = SUN[Path(out).parent.name]
        (out / "index.html").write_text("<!doctype html>")
        (out / "viewer.json").write_text(json.dumps({"parcelSun": {
            "medianGrowing": g, "medianAnnual": g * 0.6, "shares": {"fullSun": 0.2, "partSun": 0.5, "shade": 0.3}}}))
        return out / "index.html"

    monkeypatch.setattr(site, "resolve", lambda *a, **k: None)
    monkeypatch.setattr(viewer, "stage", stage)


def test_every_prepared_site_runs_once_at_16_samples_50_percent(tmp_path, staged):
    state, run = _prepared(tmp_path), FakeRun()
    assert batch.run_all(state, tmp_path, QUIET, run, stylize=True) == 3
    assert sorted(c["city"] for c in run.calls) == ["austin", "seattle", "vancouver"]
    for c in run.calls:
        assert (c["samples"], c["percent"], c["stylize"], c["year"]) == (16, 50, True, batch.YEAR)
        assert c["out"].parent.name == c["city"] and c["plan"].is_file() and (c["site"] / "parcel.geojson").is_file()
    assert batch.run_all(state, tmp_path, QUIET, run) == 0  # finished sites are not run again


def test_a_failed_site_does_not_stop_the_others_and_runs_again_next_time(tmp_path, staged):
    state, run, saves = _prepared(tmp_path), FakeRun(fail={"P1"}), []
    assert batch.run_all(state, tmp_path, QUIET, run, checkpoint=lambda: saves.append(1)) == 2
    aus = state["sites"]["austin|1 Main St"]
    assert aus["status"] == "failed" and "blender failed" in aus["reason"] and len(saves) == 3
    assert batch.build_index(state, tmp_path)["totals"]["failed"] == 1
    assert batch.run_all(state, tmp_path, QUIET, run) == 1
    assert [r["status"] for r in aus["runs"]] == ["FAILED", "SUCCEEDED"] and aus["finished"]


def test_only_limits_the_run_to_the_named_sites(tmp_path, staged):
    state, run = _prepared(tmp_path), FakeRun()
    assert batch.run_all(state, tmp_path, QUIET, run, only={"austin|1 Main St"}) == 1
    assert [c["city"] for c in run.calls] == ["austin"]


def test_the_state_file_is_git_ignored(tmp_path):
    p = batch.save_state(_prepared(tmp_path, 1), tmp_path)
    assert p == tmp_path / "build" / "batch" / "state.json"
    assert "build/" in (REPO / ".gitignore").read_text().split()


def _finished(tmp_path):
    """Three finished sites and one dropped."""
    state = _prepared(tmp_path)
    assert batch.run_all(state, tmp_path, QUIET, FakeRun()) == 3
    state["sites"]["vancouver|9 Gone St"] = {"city": "vancouver", "address": "9 Gone St", "status": "dropped",
                                             "reason": "LowScore: no match", "runs": []}
    return state


def test_index_ranks_by_growing_season_sun_with_totals(tmp_path, staged):
    state = _finished(tmp_path)
    path = batch.write_index(state, tmp_path)
    idx = json.loads(path.read_text())
    assert path == tmp_path / "output" / "sites" / "index.json"
    assert [r["city"] for r in idx["sites"]] == ["austin", "vancouver", "seattle"]
    assert [r["rank"] for r in idx["sites"]] == [1, 2, 3]
    assert [r["verdict"] for r in idx["sites"]] == ["Full sun", "Part sun", "Shade"]
    r = idx["sites"][0]
    for k in ("address", "city", "style", "pin", "areaM2", "parcelSun", "run", "viewer", "annualPng", "summerY10"):
        assert k in r, k
    assert r["style"] == "hill_country" and r["run"]["state"] == "SUCCEEDED" and r["run"]["tasks"] == STEPS_DONE
    assert r["viewer"] == "austin/P1/index.html" and r["summerY10"] == "austin/P1/render/render_summer_y10.png"
    t = idx["totals"]
    assert (t["cities"], t["sites"], t["dropped"], t["succeeded"], t["tasks"]) == (3, 3, 1, 3, 3 * 194)
    assert idx["dropped"] == [{"address": "9 Gone St", "city": "vancouver", "cityName": "Vancouver", "note": "",
                               "status": "dropped", "reason": "LowScore: no match",
                               "name": "", "neighbourhood": "", "title": "9 Gone St", "place": "Vancouver"}]
    assert (tmp_path / "output" / "sites" / "index.html").is_file()


# --- the ranking page ---------------------------------------------------------------

class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags, self.rows, self.links, self.imgs, self.buttons = [], [], [], [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.tags.append(tag)
        if tag == "tr" and "data-city" in a:
            self.rows.append(a["data-city"])
        if tag in ("a", "link"):
            self.links.append(a.get("href"))
        if tag in ("img", "script"):
            self.imgs.append(a.get("src"))
        if tag == "button" and "data-city" in a:  # the filters, not the address bar
            self.buttons.append(a.get("data-city"))


def _fixture_index():
    return json.loads((FIX / "batch" / "index.json").read_text())


def test_the_ranking_page_builds_from_the_recorded_index(tmp_path):
    idx = _fixture_index()
    html = ranking.write_page(idx, tmp_path).read_text()
    p = _Page()
    p.feed(html)
    assert p.rows == [r["city"] for r in idx["sites"]]
    assert set(p.buttons) == {"all"} | {r["city"] for r in idx["sites"]}
    for r in idx["sites"]:
        if r.get("viewer"):
            assert r["viewer"] in p.links
        for k in ("annualPng", "summerY10"):
            if r.get(k):
                assert r[k] in p.imgs
    assert 'class="totals"' not in html
    assert '<base href="../">' in html and html == (tmp_path / "ranking" / "index.html").read_text()
    assert (tmp_path / "index.html").read_text().count("Explore the sites") == 1  # the Home page


def test_the_page_is_offline_and_uses_system_fonts():
    html = ranking.page(_fixture_index())
    assert not re.search(r"""(src|href)=["']?(https?:)?//""", html)
    assert "@import" not in html and "@font-face" not in html and "fonts.googleapis" not in html
    assert "system-ui" in html


def test_the_page_escapes_what_it_shows():
    idx = copy.deepcopy(_fixture_index())
    idx["sites"][0]["matched"] = '<script>alert("x")</script>'
    idx["sites"][0]["note"] = '" onmouseover="x'
    html = ranking.page(idx)
    assert "<script>alert" not in html and '" onmouseover="x' not in html


def test_the_recorded_index_follows_the_layout():
    idx = _fixture_index()
    assert idx["totals"]["cities"] >= 2 and idx["totals"]["sites"] == len(idx["sites"])
    meds = [r["parcelSun"]["medianGrowing"] for r in idx["sites"] if r.get("parcelSun")]
    assert meds == sorted(meds, reverse=True)
    for r in idx["sites"]:
        assert r["dir"] == f"{r['city']}/{r['pin']}"
        for k in ("viewer", "annualPng", "summerY10"):
            assert r.get(k) is None or r[k].startswith(r["dir"] + "/")
        assert r["style"] == sources.city(r["city"]).style


def test_state_survives_a_failed_write(tmp_path, monkeypatch):
    real = Path.write_text
    calls = {"n": 0}

    def flaky(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(38, "Function not implemented")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "write_text", flaky)
    p = batch.save_state({"sites": {"a": 1}}, tmp_path, sleep=lambda s: None)
    assert json.loads(p.read_text()) == {"sites": {"a": 1}} and calls["n"] == 2


# --- Readable titles, landmark sites, the back link ------------------------

def test_site_lines_carry_a_curated_name_and_neighbourhood(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("seattle | 2101 N Northlake Way, Seattle | Gas Works Park | Wallingford | a park\n"
                 "austin | 4612 Berkman Dr, Austin |  | Mueller\n"
                 "austin | 1600 E 6th St, Austin | East\n")
    a, b, c = batch.read_sites(p)
    assert (a.name, a.neighbourhood, a.note) == ("Gas Works Park", "Wallingford", "a park")
    assert (b.name, b.neighbourhood, b.note) == ("", "Mueller", "")
    assert (c.name, c.neighbourhood, c.note) == ("", "", "East")  # The batch's three columns: the note


def test_every_listed_site_has_a_neighbourhood_and_each_city_has_landmarks():
    sites = batch.read_sites()
    assert all(s.neighbourhood for s in sites), [s.address for s in sites if not s.neighbourhood]
    for city in sources.CITIES:
        named = [s for s in sites if s.city == city and s.name]
        assert len(named) >= 3, city
    names = {s.name for s in sites}
    assert {"Amazon Spheres", "Denny Park"} <= names


def test_index_records_carry_the_title_place_and_pin(tmp_path, staged):
    state = _finished(tmp_path)
    state["sites"]["austin|1 Main St"].update(name="Republic Square", neighbourhood="Downtown")
    state["sites"]["seattle|0 Main St"].update(neighbourhood="Ballard")
    idx = batch.build_index(state, tmp_path)
    by = {r["address"]: r for r in idx["sites"]}
    assert by["1 Main St"]["title"] == "Republic Square" and by["1 Main St"]["place"] == "Downtown, Austin"
    assert by["1 Main St"]["name"] == "Republic Square" and by["1 Main St"]["neighbourhood"] == "Downtown"
    assert by["0 Main St"]["title"] == "0 Main St" and by["0 Main St"]["place"] == "Ballard, Seattle"
    assert by["2 Main St"]["title"] == "2 Main St" and by["2 Main St"]["place"] == "Vancouver"
    assert idx["dropped"][0]["title"] == "9 Gone St"


def test_labels_follow_the_site_list_without_rerunning_anything(tmp_path, staged):
    state = _finished(tmp_path)
    lines = [batch.SiteLine("austin", "1 Main St", name="Republic Square", neighbourhood="Downtown")]
    assert batch.refresh_labels(state, lines) == 1
    e = state["sites"]["austin|1 Main St"]
    assert (e["name"], e["neighbourhood"], e["status"]) == ("Republic Square", "Downtown", "succeeded")


def test_the_ranking_page_shows_titles_places_and_the_pin_as_small_print():
    idx = copy.deepcopy(_fixture_index())
    r = idx["sites"][0]
    r.update(name="Gas Works Park", neighbourhood="Wallingford", title="Gas Works Park",
             place="Wallingford, Seattle", matched="2101 N NORTHLAKE WAY, Seattle, WA, 98103")
    html = ranking.page(idx)
    row = re.search(r'<tr data-city="[a-z]+">.*?</tr>', html, re.S).group(0)
    assert "<b>Gas Works Park</b>" in row
    assert '<div class="place">Wallingford, Seattle</div>' in row
    assert re.search(r'<div class="small">[^<]*parcel ' + re.escape(r["pin"]), row)
    # a site without a name is titled by its street address, not the geocoder's upper-case answer
    r2 = idx["sites"][1]
    for k in ("name", "title", "place", "neighbourhood"):
        r2.pop(k, None)
    rows = re.findall(r'<tr data-city="[a-z]+">.*?</tr>', ranking.page(idx), re.S)
    from s2s import labels
    assert f"<b>{labels.street(r2['address'], r2['cityName'])}</b>" in rows[1]


def test_a_run_stages_the_viewer_with_its_title_and_a_back_link(tmp_path, monkeypatch):
    from s2s import site, viewer

    seen = {}
    state = _prepared(tmp_path, 1)
    e = state["sites"]["seattle|0 Main St"]
    e.update(name="Gas Works Park", neighbourhood="Wallingford", runs=[{"status": "SUCCEEDED"}])
    monkeypatch.setattr(site, "resolve", lambda *a, **k: None)
    monkeypatch.setattr(viewer, "stage", lambda out, **kw: seen.update(out=out, **kw))
    batch.stage_viewer(e, tmp_path)
    assert seen["out"] == tmp_path / "output" / "sites" / "seattle" / "P0"
    assert seen["back"] == "../../ranking/index.html"
    assert (seen["out"] / seen["back"]).resolve() == (tmp_path / "output" / "sites" / "ranking" / "index.html").resolve()
    assert seen["label"]["title"] == "Gas Works Park" and seen["label"]["place"] == "Wallingford, Seattle"
    assert seen["label"]["pin"] == "P0"


def test_the_stage_command_restages_finished_sites_only(tmp_path, staged, monkeypatch):
    state = _finished(tmp_path)
    state["sites"]["seattle|0 Main St"]["finished"] = False
    done = []
    monkeypatch.setattr(batch, "stage_viewer", lambda e, root=None: done.append(e["address"]))
    assert batch.stage_all(state, tmp_path, log=lambda *_: None) == 2
    assert sorted(done) == ["1 Main St", "2 Main St"]


def test_parcels_over_20000_m2_are_dropped():
    """"drop any parcel over about 20,000 m2"; Denny Park (18,723 m2) stays."""
    assert batch.MAX_AREA_M2 == 20000.0
    big = lambda *a: _Result("1 PARK AVE, Seattle", 21000 * 10.7639)  # noqa: E731
    e = batch.prepare_site(batch.SiteLine("seattle", "1 Park Ave, Seattle"), {"sites": {}}, Path("/nonexistent"),
                           log=lambda *_: None, look=big, write=lambda *a: pytest.fail("must not cache"))
    assert e["status"] == "dropped" and "21,000 m2" in e["reason"]


def test_the_scene_draws_the_neighbourhood_when_its_files_are_cached(tmp_path):
    """With buildings.geojson next to the parcel and dem_occluders.tif
    in the terrain, scene.py gets the footprint, street and ground arguments;
    without them it renders the LiDAR surface as before."""
    terrain_dir, site = tmp_path / "terrain", tmp_path / "site"
    terrain_dir.mkdir()
    site.mkdir()
    parcel = site / "parcel.geojson"
    args = batch.scene_args(tmp_path, terrain_dir, parcel, tmp_path / "plan.geojson", tmp_path / "site.blend")
    assert "--buildings" not in args and "--occluders" in args
    (terrain_dir / "dem_occluders.tif").write_text("")
    (site / "buildings.geojson").write_text("")
    (site / "streets.geojson").write_text("")
    args = batch.scene_args(tmp_path, terrain_dir, parcel, tmp_path / "plan.geojson", tmp_path / "site.blend")
    for flag, name in (("--buildings", "buildings.geojson"), ("--streets", "streets.geojson"),
                       ("--dem-occluders", "dem_occluders.tif")):
        assert Path(args[args.index(flag) + 1]).name == name


# --- Mostly-building sites and blank renders ---------------------

@pytest.mark.parametrize("plantable,area,garden", [
    (35.8, 3330.7, False),   # austin 0105001001, 500 W 2nd St: 1.1% of the parcel
    (19.0, 200.0, False),    # under 20 m2
    (26.8, 244.3, True),     # vancouver 003409091: a small yard, 11%
    (40.0, 579.3, True),     # Waterfall Garden Park: 6.9%
    (None, 500.0, True),     # not known yet: no verdict
])
def test_mostly_building_needs_little_ground_or_a_small_share(plantable, area, garden):
    assert (batch.GARDEN_MIN_M2, batch.GARDEN_MIN_SHARE) == (20.0, 0.05)
    assert batch.has_garden({"plantable_m2": plantable, "area_m2": area}) is garden


def test_the_thresholds_are_named_in_the_site_list():
    text = batch.SITES_FILE.read_text()
    assert "20 m2" in text and "5%" in text and "Mostly building" in text


def _write_png(path, rgb):
    import numpy as np
    import rasterio

    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(rgb, np.uint8)
    with rasterio.open(path, "w", driver="PNG", width=a.shape[2], height=a.shape[1], count=3, dtype="uint8") as d:
        d.write(a)


def test_index_marks_a_mostly_building_site_and_hides_its_renders(tmp_path, staged):
    state = _finished(tmp_path)
    state["sites"]["austin|1 Main St"].update(plantable_m2=35.8, area_m2=3330.7)
    idx = batch.build_index(state, tmp_path)
    r = next(r for r in idx["sites"] if r["address"] == "1 Main St")
    assert r["garden"] is False and r["gardenNote"] == batch.NO_GARDEN
    assert r["summerY10"] is None and r["parcelSun"] and r["verdict"]  # sun numbers still shown
    assert r["blankRenders"] == [] and r["check"] == "ok"  # renders of a no-garden site are not judged
    assert idx["totals"]["noGarden"] == 1


def test_a_blank_render_is_listed_and_fails_the_site_check(tmp_path, staged):
    import numpy as np

    state = _finished(tmp_path)
    for e in state["sites"].values():
        e.update(plantable_m2=100.0, area_m2=400.0)
    out = batch.site_paths("seattle", "P0", tmp_path).out
    rng = np.random.default_rng(3)
    for p in (out / "render").glob("*.png"):
        _write_png(p, rng.integers(0, 255, (3, 12, 16)))
    _write_png(out / "render" / "render_winter_y0.png", np.full((3, 12, 16), 160))
    idx = batch.build_index(state, tmp_path)
    r = next(r for r in idx["sites"] if r["pin"] == "P0")
    assert [b["file"] for b in r["blankRenders"]] == ["render/render_winter_y0.png"]
    assert r["check"] == "fail" and r["run"]["problems"] >= 1
    assert idx["totals"]["blankRenderSites"] == ["seattle/P0"]
    html = ranking.page(idx)
    row = next(x for x in re.findall(r'<tr data-city="[a-z]+">.*?</tr>', html, re.S) if "parcel P0" in x)
    assert "1 blank render" in row


def test_the_ranking_page_says_mostly_building_instead_of_a_render():
    idx = copy.deepcopy(_fixture_index())
    r = idx["sites"][0]
    r.update(garden=False, gardenNote=batch.NO_GARDEN, summerY10=None)
    row = re.findall(r'<tr data-city="[a-z]+">.*?</tr>', ranking.page(idx), re.S)[0]
    assert batch.NO_GARDEN in row and "render_summer_y10" not in row
    assert r["verdict"] in row  # the sun verdict stays


def test_a_mostly_building_site_is_staged_without_renders(tmp_path, monkeypatch):
    from s2s import site, viewer

    seen = {}
    state = _prepared(tmp_path, 1)
    e = state["sites"]["seattle|0 Main St"]
    e.update(plantable_m2=10.0, area_m2=3000.0)
    monkeypatch.setattr(site, "resolve", lambda *a, **k: None)
    monkeypatch.setattr(viewer, "stage", lambda out, **kw: seen.update(kw))
    batch.stage_viewer(e, tmp_path)
    assert seen["garden"] == {"designed": False, "note": batch.NO_GARDEN}


def test_prepare_skips_the_plan_and_run_of_a_mostly_building_site(tmp_path, monkeypatch):
    """A site that trips the threshold gets no plan and no run, but
    keeps its locally computed growing-season sun for the ranking."""
    import numpy as np

    from s2s import plangen, site, terrain
    from s2s.grid import Grid

    paths = batch.site_paths("austin", "B1", tmp_path)
    paths.terrain.mkdir(parents=True)
    (paths.terrain / "dem_occluders.tif").write_bytes(b"x")
    pdir = tmp_path / "data" / "raw" / "sites" / "austin-B1"
    pdir.mkdir(parents=True)
    for f in ("parcel.geojson", "context.json"):
        (pdir / f).write_text("{}")

    class P:
        area_m2, crs = 3000.0, "EPSG:2277"

    st = site.Site("austin-B1", "x", "500 W 2ND ST", "B1", str(pdir.relative_to(tmp_path) / "parcel.geojson"), "t.laz",
                   "Austin")
    monkeypatch.setattr(batch, "resolve_site", lambda *a, **k: st)
    monkeypatch.setattr("s2s.parcel.load_parcel", lambda p: P())
    monkeypatch.setattr(batch, "context_paths", lambda p: {"context": pdir / "context.json"})
    hours = np.full((4, 4), 7.0, np.float32)
    sun = plangen.SiteSun(Grid(0, 0, 1, 4, 4, "EPSG:2277"), hours, np.ones((4, 4), bool), "America/Chicago")
    monkeypatch.setattr(plangen, "growing_sun", lambda *a, **k: sun)
    monkeypatch.setattr(plangen, "plantable_m2", lambda parcel, s: 30.0)
    monkeypatch.setattr(plangen, "parcel_sun", lambda parcel, s: {"medianGrowing": 7.0, "medianAnnual": None,
                                                                  "shares": {"fullSun": 1.0, "partSun": 0.0, "shade": 0.0}})
    monkeypatch.setattr(plangen, "generate", lambda *a, **k: pytest.fail("no plan for a mostly-building site"))
    monkeypatch.setattr(terrain, "build_terrain", lambda *a, **k: None)
    state = {"sites": {}}
    e = batch.prepare_site(batch.SiteLine("austin", "500 W 2nd St, Austin"), state, tmp_path, log=lambda *_: None,
                           context=lambda *a: None)
    assert e["status"] == "no_garden" and e["plantable_m2"] == 30.0 and e["localSun"]["medianGrowing"] == 7.0
    assert batch.run_all(state, tmp_path, QUIET, lambda *a, **k: pytest.fail("no run")) == 0
    r = batch.build_index(state, tmp_path)["sites"][0]
    assert r["garden"] is False and r["parcelSun"]["medianGrowing"] == 7.0 and r["verdict"] == "Full sun"


def test_reset_clears_a_site_for_a_rebuild(tmp_path, staged):
    state = _finished(tmp_path)
    e = state["sites"]["seattle|0 Main St"]
    paths = batch.site_paths("seattle", "P0", tmp_path)
    for f in ("plan.geojson", "plan_design.md", "plan_sun_growing.tif"):
        (paths.build / f).write_text("x")
    keep = batch.reset_site(e, tmp_path)
    assert not paths.plan.exists() and not (paths.build / "plan_design.md").exists()
    assert (paths.terrain / "dem.tif").exists()  # terrain is kept
    assert not paths.out.exists() and (keep / "index.html").is_file()  # old outputs moved aside, not deleted
    assert keep == tmp_path / "build" / "batch" / "before_rebuild" / "seattle" / "P0"
    assert e["runs"] == [] and e["finished"] is False and e["status"] is None and "plantable_m2" not in e
    e["status"] = "prepared"  # what prepare does
    assert batch.run_all(state, tmp_path, QUIET, FakeRun()) == 1


# --- The lot verdict and the near-wall check in index.json ---------------------------

def test_index_records_the_lot_verdict_and_the_near_wall_check(tmp_path, staged):
    state = _finished(tmp_path)
    for e in state["sites"].values():
        e.update(plantable_m2=100.0, area_m2=400.0)
    e = next(e for e in state["sites"].values() if e.get("pin") == "P0")
    e["lot"] = {"verdict": "little_garden", "badge": "Small garden", "reason": "Only 54 m² is open ground: expect a "
                "small courtyard planting.", "plantableM2": 54.0, "cameraMode": "eye_level",
                "planCameraNearWallShare": 0.2, "levelNearWallShare": 0.2}
    out = batch.site_paths("seattle", "P0", tmp_path).out
    (out / "render" / "render_summer_y10.json").write_text(json.dumps({"nearWallShare": 0.62}))
    idx = batch.build_index(state, tmp_path)
    r = next(r for r in idx["sites"] if r["pin"] == "P0")
    assert r["lot"]["verdict"] == "little_garden" and r["lot"]["badge"] == "Small garden"
    assert r["nearWall"] == {"share": 0.62, "source": "render", "max": 0.35, "check": "fail"}
    assert idx["totals"]["nearWallSites"] == ["seattle/P0"] and idx["totals"]["lots"]["little_garden"] == 1
    html = ranking.page(idx)
    row = next(x for x in re.findall(r'<tr data-city="[a-z]+">.*?</tr>', html, re.S) if "parcel P0" in x)
    assert 'class="lot little_garden"' in row and ">Small garden<" in row and "62% of the view is a wall" in row


def test_the_ranking_page_shows_a_tight_lot_badge_and_none_for_an_open_lot():
    idx = copy.deepcopy(_fixture_index())
    idx["sites"][0]["lot"] = {"verdict": "tight", "badge": "Tight lot", "reason": "enclosed"}
    idx["sites"][1]["lot"] = {"verdict": "ok", "badge": None, "reason": "open"}
    rows = re.findall(r'<tr data-city="[a-z]+">.*?</tr>', ranking.page(idx), re.S)
    assert '<span class="lot tight" title="enclosed">Tight lot</span>' in rows[0]
    assert 'class="lot' not in rows[1]


# --- prepare ---


def _garden_site(tmp_path, monkeypatch):
    import numpy as np

    from s2s import plangen, site, terrain
    from s2s.grid import Grid

    paths = batch.site_paths("seattle", "G1", tmp_path)
    paths.terrain.mkdir(parents=True)
    (paths.terrain / "dem_occluders.tif").write_bytes(b"x")
    pdir = tmp_path / "data" / "raw" / "sites" / "seattle-G1"
    pdir.mkdir(parents=True)
    for f in ("parcel.geojson", "context.json"):
        (pdir / f).write_text("{}")

    class P:
        area_m2, crs = 900.0, "EPSG:2926"

    st = site.Site("seattle-G1", "x", "1 GARDEN ST", "G1", str(pdir.relative_to(tmp_path) / "parcel.geojson"), "t.laz",
                   "Seattle")
    monkeypatch.setattr(batch, "resolve_site", lambda *a, **k: st)
    monkeypatch.setattr("s2s.parcel.load_parcel", lambda p: P())
    monkeypatch.setattr(batch, "context_paths", lambda p: {"context": pdir / "context.json",
                                                            "buildings": pdir / "b", "streets": pdir / "s"})
    sun = plangen.SiteSun(Grid(0, 0, 1, 4, 4, "EPSG:2926"), np.full((4, 4), 7.0, np.float32), np.ones((4, 4), bool),
                          "America/Los_Angeles")
    monkeypatch.setattr(plangen, "growing_sun", lambda *a, **k: sun)
    monkeypatch.setattr(plangen, "plantable_m2", lambda parcel, s: 400.0)

    class Plan:
        plantable_m2, zone_shares = 400.0, {"full_sun": 1.0}

    def gen(terrain_dir, parcel, style, out, year, sun=None):
        Path(out).write_text('{"plan": "local"}')
        return Plan()

    monkeypatch.setattr(plangen, "generate", gen)
    monkeypatch.setattr(terrain, "build_terrain", lambda *a, **k: None)
    return paths


def test_prepare_draws_the_plan_and_leaves_the_scene_to_the_pipeline(tmp_path, monkeypatch):
    paths = _garden_site(tmp_path, monkeypatch)
    state = {"sites": {}}
    e = batch.prepare_site(batch.SiteLine("seattle", "1 Garden St, Seattle"), state, tmp_path, log=QUIET,
                           context=lambda *a: None)
    assert e["status"] == "prepared" and paths.plan.is_file() and not paths.scene.exists()


def test_index_and_stage_keep_only_the_listed_sites():
    state = {"sites": {"seattle|1 A St": {"city": "seattle"}, "austin|2 B St": {"city": "austin"}}}
    kept = batch.listed(state, [batch.SiteLine("austin", "2 B St")])
    assert list(kept["sites"]) == ["austin|2 B St"] and len(state["sites"]) == 2


def test_stage_moves_unlisted_site_dirs_out_of_output(tmp_path):
    """A site page staged earlier but no longer listed (an
    old address-bar site, a dropped lot) must not stay servable under
    output/sites. prune_unlisted moves it to build/batch/unlisted/ and keeps
    the listed sites and the shared pages."""
    sites = tmp_path / batch.OUTPUT_SITES
    for d in ("seattle/1731800300", "seattle/0000000001", "vancouver/000000002", "stylize", "austin"):
        (sites / d).mkdir(parents=True, exist_ok=True)
    (sites / "seattle/0000000001/lib.js").write_text("old")
    (sites / "index.html").write_text("x")
    state = {"sites": {"seattle|211 W Highland Dr, Seattle": {"city": "seattle", "pin": "1731800300"}}}
    moved = batch.prune_unlisted(state, tmp_path)
    assert sorted(moved) == ["seattle/0000000001", "vancouver/000000002"]
    assert (sites / "seattle/1731800300").is_dir() and (sites / "stylize").is_dir() and (sites / "index.html").is_file()
    assert not (sites / "seattle/0000000001").exists() and not (sites / "vancouver/000000002").exists()
    assert (tmp_path / batch.UNLISTED / "seattle/0000000001/lib.js").read_text() == "old"
    assert batch.prune_unlisted(state, tmp_path) == []


@pytest.mark.parametrize("address", ["2111 7th Ave, Seattle", "100 Dexter Ave N, Seattle"])
def test_a_fixed_site_without_its_files_is_looked_up(tmp_path, address):
    """A fresh clone has no data/raw/: the fixed sites are downloaded too."""
    asked = []

    def look(*a):
        asked.append(a[0])
        raise batch.BatchError("no network")

    e = batch.prepare_site(batch.SiteLine("seattle", address), {"sites": {}}, tmp_path, log=QUIET, look=look)
    assert asked == [address] and e["status"] == "dropped" and "no network" in e["reason"]
