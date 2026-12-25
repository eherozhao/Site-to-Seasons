"""The address bar's address format, retries, suggestions and
plain-English messages, offline. A fake locator stands in for King County's,
the City of Austin's and the BC services."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from s2s import address as addr
from s2s import batch, lookup, ranking, serve, sources
from s2s.site import normalize_address

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- a fake locator


class FakeLocator:
    """``answers`` maps a normalised street (city per key) to (matched address,
    score); anything else has no candidate. Records every query."""

    def __init__(self, root: Path, answers: dict, down: set = frozenset(), no_parcel: set = frozenset(),
                 low: dict | None = None):
        self.root, self.answers, self.down, self.no_parcel = root, answers, down, no_parcel
        self.low = low or {}  # street -> [candidates] the service returns below the score
        self.queries: list[str] = []
        self.probes: list[str] = []

    def _answer(self, address, city):
        if addr.split_unit(address)[1]:
            return None  # like King County's: an address with a unit is not in the index
        return self.answers.get((city, normalize_address(address)))

    def look(self, address, min_score, city):
        self.queries.append(address)
        if city in self.down:
            raise lookup.HttpError(f"King County address locator: HTTP 502 Bad Gateway from https://x/{city}")
        src = sources.city(city)
        a = self._answer(address, city)
        if a is None or a[1] < src.min_score:
            low = self.low.get((city, normalize_address(address)), [])
            raise lookup.LowScore(f"King County's locator found no match for {address!r}", low)
        if normalize_address(address) in self.no_parcel:
            raise lookup.NoParcel("no King County parcel at (1.0, 2.0) EPSG:2926")
        matched, score = a
        return _Result(matched, score, city)

    def write(self, result, root):
        d = Path(root) / "data" / "raw" / "sites" / result.pin
        d.mkdir(parents=True, exist_ok=True)
        (d / "site.json").write_text(json.dumps({"address": result.candidate.address, "pin": result.pin,
                                                 "city": sources.city(result.city).name}))
        return d / "site.json"

    def candidates(self, address, city):
        self.probes.append(address)
        if city in self.down:
            raise lookup.HttpError("down")
        a = self._answer(address, city)
        if a is None:
            return []
        return [lookup.Candidate(address=a[0], score=a[1], x=0, y=0, city=sources.city(city).name)]


class _Result:
    def __init__(self, matched, score, city):
        self.candidate = lookup.Candidate(address=matched, score=score, x=0, y=0, city=sources.city(city).name)
        self.city = city
        self.pin = str(abs(hash(matched)) % 10**10).zfill(10)
        self.source = sources.city(city)
        self.parcel = lookup.ParcelHit(self.pin, {"geometry": {"type": "Polygon", "coordinates": [
            [[0, 0], [60, 0], [60, 60], [0, 60], [0, 0]]]}}, "")


SEATTLE = {
    ("seattle", "123c nw example st"): ("123 C NW EXAMPLE ST, Seattle, WA, 98101", 99.98),
    ("seattle", "123a nw example st"): ("123 A NW EXAMPLE ST, Seattle, WA, 98101", 100.0),
    ("seattle", "121 nw example st"): ("121 NW EXAMPLE ST, Seattle, WA, 98101", 100.0),
    ("seattle", "125 nw example st"): ("125 NW EXAMPLE ST, Seattle, WA, 98101", 100.0),
    ("seattle", "1635 11th ave"): ("1635 11TH AVE, Seattle, WA, 98122", 100.0),
    ("seattle", "2511 nob hill ave n"): ("2511 NOB HILL PL N, Seattle, WA, 98109", 98.0),
    ("seattle", "2201 westlake ave n"): ("2201 WESTLAKE AVE, Seattle, WA, 98121", 97.0),
    ("austin", "4612 berkman dr"): ("4612 BERKMAN DR, AUSTIN, TX, 78723", 100.0),
    ("vancouver", "1100 melville st"): ("1100 Melville St, Vancouver, BC", 95.0),
}


@pytest.fixture
def fake(tmp_path):
    return FakeLocator(tmp_path, dict(SEATTLE))


@pytest.fixture
def prep(tmp_path, fake):
    return serve.LocalPrep(tmp_path, log=lambda m: None, look=fake.look, write=fake.write,
                           candidates=fake.candidates)


def no_internal_words(text: str) -> None:
    for w in serve.INTERNAL:
        assert w.lower() not in text.lower(), (w, text)


# ---------------------------------------------------------------- the city from the list


def test_the_picked_city_is_appended_when_the_address_has_none(tmp_path):
    from tests.test_serve import FakeRenderer, FakePrep

    eng = serve.Engine(tmp_path, prep=FakePrep(tmp_path), renderer=FakeRenderer(), clock=lambda: 1.0)
    assert eng.submit("123C NW Example St", "seattle").address == "123C NW Example St, Seattle"
    assert eng.submit("4612 Berkman Dr", "austin").address == "4612 Berkman Dr, Austin"
    assert eng.submit("1100 Melville St", "vancouver").address == "1100 Melville St, Vancouver"
    assert eng.submit("2400 NW 60th St, Apt 4", "seattle").address == "2400 NW 60th St, Apt 4, Seattle"
    # a typed city, state or ZIP is kept as typed
    assert eng.submit("1635 11th Ave, Seattle, WA 98122", "seattle").address == "1635 11th Ave, Seattle, WA 98122"
    assert eng.submit("500 Garden St, 98109", "seattle").address == "500 Garden St, 98109"
    # "auto" appends nothing
    assert eng.submit("6000 Mesa Dr", "auto").address == "6000 Mesa Dr"


def test_a_typed_city_that_disagrees_with_the_list_is_still_refused(engine_):
    with pytest.raises(serve.Rejected) as err:
        engine_.submit("4612 Berkman Dr, Austin", "seattle")
    msg = str(err.value)
    assert "says Austin" in msg and "city list says Seattle" in msg
    no_internal_words(msg)


@pytest.fixture
def engine_(tmp_path):
    from tests.test_serve import FakeRenderer, FakePrep

    return serve.Engine(tmp_path, prep=FakePrep(tmp_path), renderer=FakeRenderer(), clock=lambda: 1.0)


# ---------------------------------------------------------------- the unit rewrites


@pytest.mark.parametrize("raw, rest, unit", [
    ("123 NW Example ST, Unit C, Seattle", "123 NW Example ST, Seattle", "C"),
    ("123 NW Example ST Unit C", "123 NW Example ST", "C"),
    ("123 NW Example St #C, Seattle", "123 NW Example St, Seattle", "C"),
    ("123 NW Example St, #C", "123 NW Example St", "C"),
    ("1635 11th Ave Apt 2", "1635 11th Ave", "2"),
    ("1635 11th Ave, Apt. 2, Seattle", "1635 11th Ave, Seattle", "2"),
    ("500 Pine St Suite 300", "500 Pine St", "300"),
    ("1635 11th Ave, Seattle", "1635 11th Ave, Seattle", None),
    ("123C NW Example St", "123C NW Example St", None),
])
def test_units_are_found_in_either_place(raw, rest, unit):
    assert addr.split_unit(raw) == (rest, unit)


def test_retry_forms_move_the_letter_then_drop_the_unit():
    assert addr.retry_forms("123 NW Example ST, Unit C, Seattle") == [
        ("123C NW Example ST, Seattle", "letter"), ("123 NW Example ST, Seattle", "no unit")]
    assert addr.retry_forms("1635 11th Ave, Apt 2") == [("1635 11th Ave", "no unit")]
    assert addr.retry_forms("123B NW Example St, Unit C") == [("123B NW Example St", "no unit")]  # letter already there
    assert addr.retry_forms("1635 11th Ave, Seattle") == []


def test_the_owners_unit_c_address_is_found_as_the_letter_form(prep, fake):
    city, st, found_as, form = prep.resolve("123 NW Example ST, Unit C, Seattle", ["seattle"])
    assert fake.queries == ["123 NW Example ST, Unit C, Seattle", "123C NW Example ST, Seattle"]  # in order
    assert city == "seattle" and found_as == "123 C NW EXAMPLE ST" and form == "123C NW Example ST, Seattle"
    assert st.address.startswith("123 C NW EXAMPLE ST")


def test_the_letter_form_typed_directly_is_found_with_no_rewrite(prep, fake):
    city, st, found_as, form = prep.resolve("123C NW Example St, Seattle", ["seattle"])
    assert fake.queries == ["123C NW Example St, Seattle"] and found_as is None
    city, st, found_as, form = prep.resolve("123 C NW Example St, Seattle", ["seattle"])
    assert found_as is None and st.address.startswith("123 C NW EXAMPLE ST")


def test_the_unit_is_dropped_when_it_is_not_a_letter(prep, fake):
    city, st, found_as, form = prep.resolve("1635 11th Ave, Apt 2, Seattle", ["seattle"])
    assert fake.queries == ["1635 11th Ave, Apt 2, Seattle", "1635 11th Ave, Seattle"]
    assert found_as == "1635 11TH AVE"


def test_a_retry_below_the_score_or_on_another_street_is_not_accepted(tmp_path):
    low = FakeLocator(tmp_path, {("seattle", "123c nw example st"): ("123 C NW EXAMPLE ST, Seattle, WA, 98101", 94.0),
                                 ("seattle", "123 nw example st"): ("125 NW EXAMPLE ST, Seattle, WA, 98101", 99.0)})
    p = serve.LocalPrep(tmp_path, log=lambda m: None, look=low.look, write=low.write, candidates=low.candidates)
    with pytest.raises(serve.Rejected) as err:
        p.resolve("123 NW Example ST, Unit C, Seattle", ["seattle"])
    assert low.queries == ["123 NW Example ST, Unit C, Seattle", "123C NW Example ST, Seattle", "123 NW Example ST, Seattle"]
    assert "couldn't find that address in Seattle" in str(err.value)
    # the letter form answered with another letter is another house
    other = FakeLocator(tmp_path, {("seattle", "123c nw example st"): ("123 B NW EXAMPLE ST, Seattle, WA, 98101", 100.0)})
    p = serve.LocalPrep(tmp_path, log=lambda m: None, look=other.look, write=other.write,
                        candidates=other.candidates)
    with pytest.raises(serve.Rejected):
        p.resolve("123 NW Example ST, Unit C, Seattle", ["seattle"])


def test_retries_reuse_normalise_and_never_put_raw_text_in_a_path(prep, fake, tmp_path):
    prep.resolve("123 NW Example ST, Unit C, Seattle", ["seattle"])
    for q in fake.queries:
        assert serve.normalise(q) == q
    made = [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")]
    assert all("example" not in p.lower() for p in made), made


# ---------------------------------------------------------------- misses


def test_a_miss_suggests_up_to_three_addresses_on_the_same_street(prep, fake):
    with pytest.raises(serve.Rejected) as err:
        prep.resolve("123 NW Example St, Seattle", ["seattle"])
    e = err.value
    assert str(e).startswith("We couldn't find that address in Seattle. Try the house number and street, like 219 2nd Ave S.")
    assert [s["address"] for s in e.suggestions] == ["123 A NW EXAMPLE ST", "123 C NW EXAMPLE ST", "121 NW EXAMPLE ST"]
    assert all(s["use"] and s["city"] == "seattle" for s in e.suggestions)
    assert len(fake.probes) <= 8
    no_internal_words(str(e))


def test_low_score_candidates_on_the_same_street_come_first(tmp_path):
    cand = lookup.Candidate(address="125 NW EXAMPLE ST, Seattle, WA, 98101", score=80, x=0, y=0, city="Seattle")
    far = lookup.Candidate(address="123 NE EXAMPLE ST, Seattle, WA, 98102", score=85, x=0, y=0, city="Seattle")
    f = FakeLocator(tmp_path, {}, low={("seattle", "123 nw example st"): [far, cand]})
    p = serve.LocalPrep(tmp_path, log=lambda m: None, look=f.look, write=f.write, candidates=f.candidates)
    with pytest.raises(serve.Rejected) as err:
        p.resolve("123 NW Example St, Seattle", ["seattle"])
    assert [s["address"] for s in err.value.suggestions] == ["125 NW EXAMPLE ST"]  # NE is another street


def test_a_near_match_is_offered_with_use_it(prep):
    with pytest.raises(serve.Rejected) as err:
        prep.resolve("2511 Nob Hill Ave N, Seattle", ["seattle"])
    assert str(err.value) == "We found a different address, 2511 NOB HILL PL N. Is that the one you meant?"
    assert err.value.suggestions == [{"address": "2511 NOB HILL PL N", "city": "seattle", "use": True}]


def test_another_street_is_a_suggestion_only(prep):
    with pytest.raises(serve.Rejected) as err:
        prep.resolve("2201 Westlake Ave N, Seattle", ["seattle"])
    assert str(err.value) == ("We found 2201 WESTLAKE AVE, which isn't the address you typed. Check the house "
                              "number, street name and direction, like 219 2nd Ave S.")
    assert err.value.suggestions == [{"address": "2201 WESTLAKE AVE", "city": "seattle", "use": False}]
    no_internal_words(str(err.value))


def test_a_service_that_is_down_says_try_again(tmp_path):
    f = FakeLocator(tmp_path, dict(SEATTLE), down={"seattle"})
    p = serve.LocalPrep(tmp_path, log=lambda m: None, look=f.look, write=f.write, candidates=f.candidates)
    with pytest.raises(serve.Rejected) as err:
        p.resolve("123 NW Example ST, Unit C, Seattle", ["seattle"])
    assert str(err.value) == "King County's address service isn't answering right now. Try again in a minute."
    assert f.queries == ["123 NW Example ST, Unit C, Seattle"]  # no retries against a service that is down


def test_no_parcel_and_auto_misses_are_plain_english(tmp_path):
    f = FakeLocator(tmp_path, dict(SEATTLE), no_parcel={"1635 11th ave"})
    logged = []
    p = serve.LocalPrep(tmp_path, log=logged.append, look=f.look, write=f.write, candidates=f.candidates)
    with pytest.raises(serve.Rejected) as err:
        p.resolve("1635 11th Ave, Seattle", ["seattle"])
    assert "no single parcel holds it" in str(err.value)
    assert any("NoParcel" in m for m in logged)  # the detail goes to the log
    with pytest.raises(serve.Rejected) as err:
        p.resolve("9 Nowhere Pl", ["austin", "seattle", "vancouver"])
    assert str(err.value).startswith("We couldn't find that address in Seattle, Austin or Vancouver BC.")


def test_each_city_uses_its_own_service_and_score(prep, fake):
    assert prep.resolve("4612 Berkman Dr, Austin", ["austin"])[0] == "austin"
    assert prep.resolve("1100 Melville St, Vancouver", ["vancouver"])[0] == "vancouver"  # 95 >= 90
    with pytest.raises(serve.Rejected) as err:
        prep.resolve("1102 Melville St, Vancouver", ["vancouver"])
    assert "Vancouver BC" in str(err.value) and "1100 Melville St" in str(err.value)


# ---------------------------------------------------------------- the engine and HTTP


def test_the_engine_shows_the_form_used_and_keys_the_site_by_it(tmp_path):
    from tests.test_serve import FakeRenderer, FakePrep

    class Prep(FakePrep):
        def resolve(self, address, cities):
            from tests.test_serve import FakeSite

            self.calls.append(f"resolve {address}")
            return "seattle", FakeSite("seattle", "0000000001", "123 C NW EXAMPLE ST, Seattle, WA, 98101"), \
                "123 C NW EXAMPLE ST", "123C NW Example ST, Seattle"

    eng = serve.Engine(tmp_path, prep=Prep(tmp_path), renderer=FakeRenderer(), clock=lambda: 1.0)
    r = eng.submit("123 NW Example ST, Unit C", "seattle")
    while eng.fast_once():
        pass
    pub = eng.get(r.id).public()
    assert pub["notice"] == "Found it as 123 C NW EXAMPLE ST." and pub["state"] == "render_queue"
    assert "seattle|123C NW Example ST, Seattle" in batch.load_state(tmp_path)["sites"]
    live = json.loads((tmp_path / "output/sites/seattle/0000000001/live.json").read_text())
    assert live["notice"] == "Found it as 123 C NW EXAMPLE ST."


def test_a_rejection_carries_its_suggestions_to_the_browser(tmp_path):
    from tests.test_serve import FakeRenderer, FakePrep

    class Prep(FakePrep):
        def resolve(self, address, cities):
            raise serve.Rejected(serve.say("near", found="123 C NW EXAMPLE ST"),
                                 [{"address": "123 C NW EXAMPLE ST", "city": "seattle", "use": True}])

    eng = serve.Engine(tmp_path, prep=Prep(tmp_path), renderer=FakeRenderer(), clock=lambda: 1.0)
    r = eng.submit("123 NW Example St", "seattle")
    eng.fast_once()
    pub = eng.get(r.id).public()
    assert pub["state"] == "rejected" and pub["label"] == "We found a different address, 123 C NW EXAMPLE ST. " \
                                                         "Is that the one you meant?"
    assert pub["suggestions"] == [{"address": "123 C NW EXAMPLE ST", "city": "seattle", "use": True}]


def test_an_unexpected_failure_is_plain_english_and_logged(tmp_path):
    from tests.test_serve import FakeRenderer, FakePrep

    class Prep(FakePrep):
        def terrain(self, e, st):
            raise RuntimeError("pdal: Traceback (most recent call last) in /home/x/build")

    logged = []
    eng = serve.Engine(tmp_path, prep=Prep(tmp_path), renderer=FakeRenderer(), clock=lambda: 1.0, log=logged.append)
    r = eng.submit("1635 11th Ave", "seattle")
    eng.fast_once()
    pub = eng.get(r.id).public()
    assert pub["state"] == "failed"
    assert pub["label"] == ("Something went wrong while building the ground from the LiDAR. Try again in a few "
                            "minutes; if it keeps happening, try another address.")
    no_internal_words(pub["label"])
    assert "/home/x" not in json.dumps(pub)
    assert any("RuntimeError" in m for m in logged)


def test_a_missing_blender_and_a_failed_run_are_plain_english(tmp_path):
    from tests.test_serve import FakeRenderer, FakePrep

    class Off(FakeRenderer):
        def ready(self):
            return "Blender not found (set S2S_BLENDER)"

    eng = serve.Engine(tmp_path, prep=FakePrep(tmp_path), renderer=Off(), clock=lambda: 1.0, log=lambda m: None)
    r = eng.submit("1635 11th Ave", "seattle")
    eng.fast_once()
    eng.render_once()
    lab = eng.get(r.id).label
    assert lab.startswith("The plan is ready, but this server can't find Blender")
    no_internal_words(lab)
    eng2 = serve.Engine(tmp_path / "b", prep=FakePrep(tmp_path / "b"), renderer=FakeRenderer(), clock=lambda: 1.0,
                        log=lambda m: None)
    r2 = eng2.submit("1635 11th Ave", "seattle")
    eng2.fast_once()
    eng2.render_once()
    eng2.renderer.status = "FAILED"
    eng2.render_once()
    assert eng2.get(r2.id).label == serve.MESSAGES["run_failed"]


# ---------------------------------------------------------------- every message


def test_every_message_is_plain_english_with_no_internal_words():
    for text in serve.MESSAGES.values():
        no_internal_words(text)
    for text in serve.LABELS.values():
        no_internal_words(text)
    for raw in ["", "11th Ave", "1635 $(id) Ave", "x" * 200, "1635 11th\x00 Ave", 12]:
        with pytest.raises(serve.Rejected) as err:
            serve.normalise(raw)
        no_internal_words(str(err.value))
        assert str(err.value)[0].isupper() and str(err.value).endswith(".")
    with pytest.raises(serve.Rejected) as err:
        serve.normalise("1635 $(id) Ave")
    assert "remove $ ( )" in str(err.value)
    for a, c in [("1 Main St, Portland, OR", "auto"), ("1 Main St", "portland"),
                 ("1635 11th Ave, Seattle", "austin")]:
        with pytest.raises(serve.Rejected) as err:
            serve.cities_for(a, c)
        no_internal_words(str(err.value))
    with pytest.raises(serve.Rejected) as err:
        serve.check_city("seattle", "10500 NE 8TH ST, BELLEVUE, WA", "BELLEVUE")
    assert str(err.value).startswith("10500 NE 8TH ST is in Bellevue, not Seattle, so it is outside the area")


# ---------------------------------------------------------------- the page


def _bar() -> str:
    return ranking.page({"totals": {}, "sites": []})


def test_the_bar_shows_the_hint_the_pattern_and_a_placeholder_per_city():
    html = _bar()
    assert __import__("html").escape(addr.HINT) in html
    assert 'placeholder="219 2nd Ave S"' in html  # Seattle first, with no city in it
    for city, example in addr.EXAMPLES.items():
        assert f'data-example="{example}"' in html and f'value="{city}"' in html
    assert "&lt;house number&gt;[letter] &lt;street name and type&gt;" in html
    for line in addr.HELP:
        assert __import__("html").escape(line) in html
    # the city list is required and Seattle, not "auto", is the default
    sel = re.search(r"<select[^>]*>.*?</select>", html, re.S).group(0)
    assert "required" in sel and re.search(r'<option value="seattle"[^>]*selected', sel)
    assert not re.search(r'<option value="auto"[^>]*selected', sel)
    # keyboard and screen readers: a real button that controls the help, which is labelled
    assert re.search(r'<button type="button"[^>]*aria-expanded="false"[^>]*aria-controls="address-help"', html)
    assert re.search(r'id="address-help"[^>]*role="region"[^>]*aria-label="Address format"', html)
    assert 'aria-describedby="address-hint address-warn"' in html and 'aria-live="polite"' in html


def test_the_page_logic_is_inlined_from_address_bar_js():
    html = _bar()
    src = (REPO / "s2s" / "address_bar.js").read_text()
    assert src.strip() in html


NODE = __import__("shutil").which("node")


@pytest.mark.skipif(NODE is None, reason="node is not on PATH")
def test_address_bar_js_in_node():
    import subprocess

    p = subprocess.run([NODE, "--test", str(REPO / "tests" / "address_bar.test.js")], capture_output=True,
                       text=True, timeout=60)
    assert p.returncode == 0, p.stdout + p.stderr


