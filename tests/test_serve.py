"""The address bar's local server (s2s.serve), offline.

A fake prep (lookup, terrain, sun, plan) and a fake renderer (submit,
progress, cancel) stand in for the network and Blender; the engine is stepped
by hand, so nothing waits on a thread.
"""

from __future__ import annotations

import json
import socket
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from s2s import batch, serve

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures"

RUN_ID = "fedcba9876543210"


# ---------------------------------------------------------------- fakes


class FakeSite:
    def __init__(self, city: str, pin: str, address: str):
        self.city, self.pin, self.address = city, pin, address


class FakePrep:
    """Resolves a few known streets; writes a stub viewer for the stage step."""

    STREETS = {
        ("seattle", "1635 11th ave"): "1234567890",
        ("seattle", "2400 nw 60th st"): "2222222222",
        ("austin", "4612 berkman dr"): "0219160515",
        ("seattle", "500 garden st"): "3333333333",  # mostly building
    }

    def __init__(self, root: Path):
        self.root = root
        self.calls: list[str] = []

    def resolve(self, address: str, cities: list[str]):
        from s2s.site import normalize_address

        self.calls.append(f"resolve {address}")
        street = normalize_address(address)
        for c in cities:
            pin = self.STREETS.get((c, street))
            if pin:
                return c, FakeSite(c, pin, address.upper())
        raise serve.Rejected(f"no parcel found for {address!r}")

    def describe(self, e, city, st):
        e.update(key=st.pin, pin=st.pin, matched=st.address, style="pnw_woodland", cityName=city.title(),
                 dir=f"{city}/{st.pin}", area_m2=600.0)

    def terrain(self, e, st):
        self.calls.append("terrain")

    def context(self, e, st):
        self.calls.append("context")

    def sun(self, e, st):
        self.calls.append("sun")
        e["localSun"] = {"medianGrowing": 6.5, "shares": {"fullSun": 0.6, "partSun": 0.3, "shade": 0.1}}
        e["plantable_m2"] = 5.0 if st.pin == "3333333333" else 300.0
        return batch.has_garden(e)

    def plan(self, e, st):
        self.calls.append("plan")

    def stage(self, e):
        self.calls.append("stage")
        out = batch.site_paths(e["city"], e["pin"], self.root).out
        out.mkdir(parents=True, exist_ok=True)
        (out / "index.html").write_text("<!doctype html><title>site</title>")
        (out / "viewer.json").write_text(json.dumps({"parcelSun": e.get("localSun")}))

    def scene(self, e, st):
        self.calls.append("scene")

    def index(self, state):
        self.calls.append("index")
        out = self.root / batch.OUTPUT_SITES
        out.mkdir(parents=True, exist_ok=True)
        (out / "index.json").write_text(json.dumps({"sites": [k for k in state["sites"]]}))


class FakeRenderer:
    def __init__(self):
        self.submitted: list[str] = []
        self.canceled: list[str] = []
        self.counts = {"shade": (0, 180), "summarize": (0, 1), "render": (0, 12)}
        self.status = "RUNNING"

    def ready(self):
        return None

    def submit(self, e):
        run = f"{len(self.submitted):016x}" if self.submitted else RUN_ID
        self.submitted.append(e["pin"])
        e["runs"].append({"status": "RUNNING"})
        return run

    def progress(self, run_id):
        return {"status": self.status, "steps": {k: {"done": d, "total": t, "failed": 0}
                                                 for k, (d, t) in self.counts.items()}}

    def cancel(self, run_id):
        self.canceled.append(run_id)
        self.status = "CANCELED"


@pytest.fixture
def engine(tmp_path: Path):
    return serve.Engine(tmp_path, prep=FakePrep(tmp_path), renderer=FakeRenderer(), clock=lambda: 1000.0)


def run_fast(engine):
    while engine.fast_once():
        pass


# ---------------------------------------------------------------- input


@pytest.mark.parametrize("raw, want", [
    ("  1635   11th Ave ,  Seattle ", "1635 11th Ave, Seattle"),
    ("4612 Berkman Dr, Austin, TX 78723", "4612 Berkman Dr, Austin, TX 78723"),
    ("2290 W 4th Ave, Vancouver, BC", "2290 W 4th Ave, Vancouver, BC"),
])
def test_addresses_are_normalised(raw, want):
    assert serve.normalise(raw) == want


@pytest.mark.parametrize("raw", [
    "", "   ", "Seattle", "11th Ave, Seattle",  # no house number
    "1635 11th Ave; rm -rf /", "1635 $(whoami) Ave", "1635 `id` St", "1635 11th Ave | cat",
    "1635 11th Ave\nSeattle", "../../etc/passwd", "1635 11th Ave <script>", "x" * 200,
    "1635 11th Ave, Seattle\x00", 1635, None,
])
def test_malformed_input_is_rejected(raw):
    with pytest.raises(serve.Rejected):
        serve.normalise(raw)


@pytest.mark.parametrize("address, city, want", [
    ("1635 11th Ave, Seattle", "auto", ["seattle"]),
    ("1635 11th Ave, Seattle, WA 98122", "auto", ["seattle"]),
    ("4612 Berkman Dr, Austin, TX", "auto", ["austin"]),
    ("2290 W 4th Ave, Vancouver, BC", "auto", ["vancouver"]),
    ("1635 11th Ave", "auto", ["seattle", "austin", "vancouver"]),
    ("1635 11th Ave", "austin", ["austin"]),
    ("1635 11th Ave, Seattle", "seattle", ["seattle"]),
    ("1635 11th Ave, Apt 4, Seattle", "auto", ["seattle"]),
])
def test_the_city_comes_from_the_picker_or_the_address(address, city, want):
    assert serve.cities_for(address, city) == want


@pytest.mark.parametrize("address, city", [
    ("1120 SW 5th Ave, Portland, OR", "auto"),
    ("10500 NE 8th St, Bellevue, WA", "auto"),
    ("500 Main St, Vancouver, WA", "auto"),  # Vancouver, Washington
    ("1 Infinite Loop, Cupertino", "auto"),
    ("1635 11th Ave, Seattle", "austin"),  # the picker and the address disagree
    ("1635 11th Ave", "portland"),  # not a picker choice
])
def test_addresses_outside_the_three_cities_are_rejected(address, city, engine):
    with pytest.raises(serve.Rejected) as err:
        engine.submit(address, city)
    assert "Seattle" in str(err.value) and "Austin" in str(err.value) and "Vancouver" in str(err.value)
    assert not engine.prep.calls  # rejected before any lookup


def test_a_lookup_outside_the_city_is_rejected(tmp_path):
    with pytest.raises(serve.Rejected, match="outside"):
        serve.check_city("seattle", "10500 NE 8TH ST, BELLEVUE, WA", "BELLEVUE")
    serve.check_city("seattle", "1635 11TH AVE, SEATTLE, WA", "SEATTLE")
    serve.check_city("austin", "4612 BERKMAN DR, AUSTIN", None)


def test_paths_come_only_from_the_resolved_pin(engine, tmp_path):
    r = engine.submit("1635 11th Ave, Seattle", "auto")
    run_fast(engine)
    r = engine.get(r.id)
    assert r.site["dir"] == "seattle/1234567890"
    made = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert all("11th" not in p.lower() and "ave" not in p.lower() for p in made), made
    with pytest.raises(serve.Rejected):
        serve.safe_pin("../../etc")
    with pytest.raises(serve.Rejected):
        serve.safe_pin("12345;rm")
    assert serve.safe_pin("0219160515") == "0219160515"


# ---------------------------------------------------------------- the flow


def test_submit_fast_phase_progress_and_done(engine, tmp_path):
    r = engine.submit("1635 11th Ave, Seattle", "auto")
    assert r.state == "waiting"
    assert engine.fast_once()
    r = engine.get(r.id)
    # fast phase: lookup, terrain, footprints, local sun, plan, then the page, then the scene
    assert engine.prep.calls[1:] == ["terrain", "context", "sun", "plan", "stage", "scene"]
    assert r.viewer == "seattle/1234567890/index.html"
    assert r.state == "render_queue" and r.position == 1
    assert "fast" in r.timings and "scene" in r.timings
    live = json.loads((tmp_path / "output/sites/seattle/1234567890/live.json").read_text())
    assert live["id"] == r.id and live["state"] == "render_queue"

    engine.render_once()  # submit
    r = engine.get(r.id)
    assert r.state == "rendering" and engine.renderer.submitted == ["1234567890"]
    assert r.progress["shade"] == {"done": 0, "total": 180}

    engine.renderer.status = "RUNNING"
    engine.renderer.counts["shade"] = (90, 180)
    engine.render_once()
    r = engine.get(r.id)
    assert r.progress["shade"] == {"done": 90, "total": 180}
    assert "making the sun maps and renders" in r.label
    live = json.loads((tmp_path / "output/sites/seattle/1234567890/live.json").read_text())
    assert live["progress"]["shade"]["done"] == 90

    engine.renderer.counts.update(shade=(180, 180), summarize=(1, 1))
    engine.render_once()  # the sun maps land: the viewer is restaged with them
    r = engine.get(r.id)
    assert r.outputs == 1 and engine.prep.calls.count("stage") == 2
    engine.render_once()
    assert engine.prep.calls.count("stage") == 2  # only once

    engine.renderer.counts["render"] = (12, 12)
    engine.renderer.status = "SUCCEEDED"
    engine.render_once()
    r = engine.get(r.id)
    assert r.state == "done"
    assert "render" in r.timings and "total" in r.timings
    assert engine.prep.calls[-1] == "index"  # added to the ranking
    state = batch.load_state(tmp_path)
    e = state["sites"]["seattle|1635 11th Ave, Seattle"]
    assert e["finished"] and e["pin"] == "1234567890" and e["note"] == serve.NOTE
    assert engine.current is None


def test_only_one_render_at_a_time_and_the_queue_shows_places(engine):
    a = engine.submit("1635 11th Ave, Seattle", "auto")
    b = engine.submit("2400 NW 60th St, Seattle", "auto")
    c = engine.submit("4612 Berkman Dr, Austin", "auto")
    assert [engine.get(x.id).position for x in (a, b, c)] == [1, 2, 3]
    run_fast(engine)
    assert [engine.get(x.id).state for x in (a, b, c)] == ["render_queue"] * 3
    engine.render_once()
    assert engine.renderer.submitted == ["1234567890"]
    engine.renderer.status = "RUNNING"
    engine.render_once()
    engine.render_once()
    assert engine.renderer.submitted == ["1234567890"]  # b waits
    assert engine.get(b.id).position == 1 and engine.get(c.id).position == 2
    assert "number 1 in the queue" in engine.get(b.id).label  # The address bar wording
    engine.renderer.status = "SUCCEEDED"
    engine.render_once()
    assert engine.get(a.id).state == "done"
    engine.renderer.status = "RUNNING"
    engine.render_once()
    assert engine.renderer.submitted == ["1234567890", "2222222222"]
    assert engine.get(c.id).position == 1
    st = engine.status()
    assert st["current"]["id"] == b.id and [q["id"] for q in st["queue"]] == [c.id]


def test_an_existing_site_is_reused_not_resubmitted(engine, tmp_path):
    state = batch.load_state(tmp_path)
    state["sites"]["austin|4612 Berkman Dr, Austin"] = {
        "city": "austin", "address": "4612 Berkman Dr, Austin", "pin": "0219160515", "finished": True,
        "status": "succeeded", "runs": [{"status": "SUCCEEDED"}], "dir": "austin/0219160515"}
    batch.save_state(state, tmp_path)
    viewer = tmp_path / "output/sites/austin/0219160515/index.html"
    viewer.parent.mkdir(parents=True)
    viewer.write_text("<!doctype html>")
    eng = serve.Engine(tmp_path, prep=FakePrep(tmp_path), renderer=FakeRenderer())
    r = eng.submit("4612  berkman drive, Austin, TX", "auto")  # spelled differently
    assert r.state == "done" and r.reused and r.viewer == "austin/0219160515/index.html"
    assert not eng.prep.calls and not eng.renderer.submitted
    # the same parcel by another address string is caught after the lookup, before any work
    FakePrep.STREETS[("austin", "4612 berkman dr unit b")] = "0219160515"
    try:
        r2 = eng.submit("4612 Berkman Dr Unit B, Austin", "auto")
        run_fast(eng)
        r2 = eng.get(r2.id)
        assert r2.state == "done" and r2.reused and eng.prep.calls == ["resolve 4612 Berkman Dr Unit B, Austin"]
    finally:
        del FakePrep.STREETS[("austin", "4612 berkman dr unit b")]
    assert not eng.renderer.submitted


def test_a_second_request_for_the_same_address_joins_the_first(engine):
    a = engine.submit("1635 11th Ave, Seattle", "auto")
    b = engine.submit("1635 11TH AVENUE, seattle", "seattle")
    assert b.id == a.id
    run_fast(engine)
    engine.render_once()
    c = engine.submit("1635 11th Ave", "seattle")
    assert c.id == a.id and not engine.prep.calls.count("resolve 1635 11th Ave")


def test_a_mostly_building_parcel_gets_its_sun_and_no_render(engine):
    r = engine.submit("500 Garden St, Seattle", "auto")
    run_fast(engine)
    r = engine.get(r.id)
    assert r.state == "done" and r.garden is False
    assert "plan" not in engine.prep.calls and "scene" not in engine.prep.calls
    assert engine.prep.calls[-1] == "index"
    engine.render_once()
    assert not engine.renderer.submitted


def test_a_lookup_failure_fails_the_request_with_its_reason(engine):
    r = engine.submit("999 Nowhere Pl, Seattle", "auto")
    run_fast(engine)
    r = engine.get(r.id)
    assert r.state == "rejected" and "no parcel found" in r.error


def test_cancel_stops_the_running_pipeline(engine):
    a = engine.submit("1635 11th Ave, Seattle", "auto")
    b = engine.submit("2400 NW 60th St, Seattle", "auto")
    run_fast(engine)
    engine.render_once()
    assert engine.cancel(b.id).state == "canceled"  # queued: just leaves the queue
    assert engine.renderer.canceled == []
    assert engine.cancel(a.id).state == "canceling"
    assert engine.renderer.canceled == [RUN_ID]
    engine.render_once()
    assert engine.get(a.id).state == "canceled" and engine.current is None
    with pytest.raises(KeyError):
        engine.cancel("0123456789ab")  # not ours
    engine.render_once()
    assert engine.renderer.submitted == ["1234567890"]  # b never ran


def test_errors_do_not_show_local_folders():
    out = serve.scrub(f"FileNotFoundError: {serve.REPO}/data/raw/x.tif {Path.home()}/y")
    assert str(serve.REPO) not in out and str(Path.home()) not in out and "FileNotFoundError" in out


# ---------------------------------------------------------------- HTTP


@pytest.fixture
def server(engine, tmp_path):
    sites = tmp_path / batch.OUTPUT_SITES
    sites.mkdir(parents=True)
    (sites / "index.html").write_text("<!doctype html><title>ranking</title>")
    srv = serve.make_server(engine, 0)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def call(srv, method, path, body=None, headers=None):
    port = srv.server_address[1]
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    h = {"Content-Type": "application/json"} if body is not None else {}
    h.update(headers or {})
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_server_binds_127_0_0_1_only(server):
    assert server.server_address[0] == "127.0.0.1"
    assert server.socket.family == socket.AF_INET


def test_there_is_no_option_to_bind_another_interface():
    src = (REPO / "s2s" / "serve.py").read_text()
    assert "0.0.0.0" not in src and "--host" not in src and "--bind" not in src and "'::'" not in src
    with pytest.raises(SystemExit):
        serve.parse_args(["--host", "0.0.0.0"])
    with pytest.raises(SystemExit):
        serve.parse_args(["--bind", "0.0.0.0"])
    assert serve.HOST == "127.0.0.1"


def test_api_flow_over_http(server, engine):
    code, text = call(server, "GET", "/")
    assert code == 200 and "ranking" in text
    code, text = call(server, "POST", "/api/generate", {"address": "1635 11th Ave, Seattle", "city": "auto"})
    assert code == 202, text
    rid = json.loads(text)["id"]
    run_fast(engine)
    code, text = call(server, "GET", f"/api/requests/{rid}")
    r = json.loads(text)
    assert code == 200 and r["state"] == "render_queue" and r["viewer"] == "seattle/1234567890/index.html"
    code, text = call(server, "GET", "/seattle/1234567890/live.json")
    assert code == 200 and json.loads(text)["id"] == rid
    engine.render_once()
    code, text = call(server, "GET", "/api/status")
    st = json.loads(text)
    assert code == 200 and st["current"]["id"] == rid and st["current"]["progress"]["render"]["total"] == 12
    code, text = call(server, "POST", f"/api/requests/{rid}/cancel", {})
    assert code == 200 and json.loads(text)["state"] == "canceling"


@pytest.mark.parametrize("body, want", [
    ({"address": "1120 SW 5th Ave, Portland, OR"}, "outside"),
    ({"address": "1635 11th Ave; rm -rf /"}, "letters"),
    ({"address": 12}, "text"),
    ({"city": "seattle"}, "address"),
    (b"not json", "JSON"),
    (b"[1, 2]", "object"),
])
def test_bad_requests_get_400_with_a_message(server, body, want):
    code, text = call(server, "POST", "/api/generate", body)
    assert code == 400 and want.lower() in json.loads(text)["error"].lower()


def test_cross_site_and_rebinding_requests_are_refused(server):
    body = {"address": "1635 11th Ave, Seattle"}
    code, _ = call(server, "POST", "/api/generate", body, {"Origin": "https://evil.example"})
    assert code == 403
    code, _ = call(server, "POST", "/api/generate", body, {"Host": "evil.example:80"})
    assert code == 403
    code, _ = call(server, "GET", "/api/status", None, {"Host": "rebind.example"})
    assert code == 403
    code, _ = call(server, "POST", "/api/generate", json.dumps(body).encode(), {"Content-Type": "text/plain"})
    assert code == 415
    code, _ = call(server, "POST", "/api/generate", b"x" * (serve.MAX_BODY + 1))
    assert code == 413
    code, _ = call(server, "POST", "/api/requests/../../x/cancel", {})
    assert code == 404


def test_the_run_id_stays_on_the_server(server, engine):
    call(server, "POST", "/api/generate", {"address": "1635 11th Ave, Seattle"})
    run_fast(engine)
    engine.render_once()
    rid = engine.status()["current"]["id"]
    for path in ("/api/status", f"/api/requests/{rid}", "/seattle/1234567890/live.json"):
        assert RUN_ID not in call(server, "GET", path)[1]


def test_the_ranking_page_has_the_address_bar():
    from s2s import ranking

    html = ranking.page({"totals": {}, "sites": []})
    assert 'id="address-form"' in html and 'name="address"' in html
    for c in ("auto", "seattle", "austin", "vancouver"):
        assert f'value="{c}"' in html
    assert "/api/generate" in html and "python -m s2s.serve" in html


# --- The lot notice in the fast phase -------------------------------------------

TIGHT_LOT = {"verdict": "tight", "badge": "Tight lot", "viewClear": True, "cameraMode": "overhead", "plantableM2": 55.1,
             "plantableShare": 0.117, "areaM2": 469.2, "levelNearWallShare": 0.8, "levelPlantingShare": 0.4,
             "reason": "This lot is tightly enclosed by buildings, so we'll show your garden from above instead of "
                       "at eye level.", "thresholds": {"nearWallMax": 0.35}, "planCameraNearWallShare": 0.1,
             "source": "plan"}


def test_the_lot_verdict_is_in_live_json_before_the_renders(engine, tmp_path):
    seen = []

    def assess(e, st):
        seen.append(list(engine.prep.calls))
        return dict(TIGHT_LOT, secret="x")  # an extra key never reaches the browser

    engine.prep.assess = assess
    real_scene = engine.prep.scene

    def scene(e, st):  # live.json already holds the notice while Blender builds the scene
        live = json.loads((tmp_path / "output/sites/seattle/1234567890/live.json").read_text())
        seen.append(live["lot"])
        real_scene(e, st)

    engine.prep.scene = scene
    r = engine.submit("1635 11th Ave, Seattle", "auto")
    engine.fast_once()
    assert seen[0][-1] == "sun" and seen[1][-1] == "plan"  # after the local sun, again with the plan's camera
    lot = seen[2]
    assert lot["verdict"] == "tight" and lot["badge"] == "Tight lot" and lot["reason"] == TIGHT_LOT["reason"]
    assert set(lot) == set(serve.LOT_KEYS) and "secret" not in lot and "planCameraNearWallShare" not in lot
    assert engine.renderer.submitted == []  # before any render
    r = engine.get(r.id)
    assert r.public()["lot"] == lot
    e = batch.load_state(tmp_path)["sites"]["seattle|1635 11th Ave, Seattle"]
    assert e["lot"]["verdict"] == "tight"


def test_a_failed_assess_only_loses_the_notice(engine):
    engine.prep.assess = lambda e, st: (_ for _ in ()).throw(RuntimeError("no terrain"))
    r = engine.submit("1635 11th Ave, Seattle", "auto")
    engine.fast_once()
    r = engine.get(r.id)
    assert r.state == "render_queue" and r.lot is None


def test_a_mostly_building_site_keeps_its_message_and_gets_no_render(engine):
    engine.prep.assess = lambda e, st: {"verdict": "mostly_building", "badge": "Mostly building",
                                        "reason": batch.NO_GARDEN + ": only 5 m² of open ground"}
    r = engine.submit("500 Garden St, Seattle", "auto")
    engine.fast_once()
    r = engine.get(r.id)
    assert r.state == "done" and batch.NO_GARDEN in r.label and r.lot["verdict"] == "mostly_building"
    assert engine.renderer.submitted == []


def test_the_local_renderer_runs_the_pipeline_and_reports_progress(tmp_path):
    import time

    from s2s import pipeline

    seen, go = {}, threading.Event()

    def run(terrain, site, city, out, *, on_progress, cancel, **kw):
        seen.update(city=city, out=out, stylize=kw.get("stylize", False))
        on_progress("shade", 90, 180)
        go.wait(5)
        if cancel.is_set():
            raise pipeline.Canceled()
        return {"steps": {"shade": 180}, "seconds": {"shade": 1.0}}

    def wait(r, rid):
        for _ in range(200):
            if r.progress(rid)["status"] != "RUNNING":
                break
            time.sleep(0.01)
        return r.progress(rid)["status"]

    r = serve.LocalRenderer(tmp_path, run)
    e = {"city": "seattle", "pin": "1234567890", "runs": [], "parcel": "data/raw/sites/1/parcel.geojson"}
    rid = r.submit(e)
    for _ in range(200):
        if r.progress(rid)["steps"]:
            break
        time.sleep(0.01)
    assert r.progress(rid) == {"status": "RUNNING", "steps": {"shade": {"done": 90, "total": 180}}, "error": None}
    go.set()
    assert wait(r, rid) == "SUCCEEDED" and seen["city"] == "seattle" and seen["stylize"] is False
    assert e["runs"][-1]["steps"] == {"shade": 180}
    go.clear()
    rid = r.submit(e)
    r.cancel(rid)
    go.set()
    assert wait(r, rid) == "CANCELED"
    q = serve.Request("r1", "1 Main St", ["seattle"], 0.0, state="rendering")
    assert q.label.startswith("Plan ready; making the sun maps and renders… prepare 0/1, shade 0/180")
    assert "stylize" not in q.label


# ---------------------------------------------------------------- The live beat on a dropped public site


def test_the_address_bar_example_is_waterfall_garden_park_not_the_campus_parcel():
    """the example address is one we dropped, so typing it works."""
    from s2s import address as addr
    from s2s import ranking, sources

    assert addr.EXAMPLES["seattle"] == "219 2nd Ave S" and "219 2nd Ave S" in addr.HINT
    assert sources.city("seattle").address_example == "219 2nd Ave S, Seattle"
    html = ranking.page({"totals": {}, "sites": []})
    assert 'placeholder="219 2nd Ave S"' in html and "123C NW Example St" in html
    js = (REPO / "s2s" / "address_bar.js").read_text()
    for text in [*serve.MESSAGES.values(), html, js, addr.HINT, *addr.HELP]:
        assert "1635 11th Ave" not in text
    assert "219 2nd Ave S" in serve.MESSAGES["empty"] and "219 2nd Ave S" in serve.MESSAGES["no_number"]


def _gathered(tmp_path: Path, key: str, city: str, address: str, pin: str, staged: bool) -> None:
    state = batch.load_state(tmp_path)
    state["sites"][key] = {"city": city, "address": address, "pin": pin, "finished": True, "status": "succeeded",
                           "name": "A Named Park", "neighbourhood": "Downtown",
                           "runs": [{"status": "SUCCEEDED"}], "dir": f"{city}/{pin}"}
    batch.save_state(state, tmp_path)
    if staged:
        v = tmp_path / f"output/sites/{city}/{pin}/index.html"
        v.parent.mkdir(parents=True, exist_ok=True)
        v.write_text("<!doctype html>")


def test_a_dropped_site_whose_viewer_is_not_staged_runs_the_fast_phase_again(tmp_path):
    """A site in state.json that `batch stage --sites` moved to build/batch/unlisted/ is new
    for the address bar (its old page is not served); a staged demo site keeps its reuse."""
    FakePrep.STREETS[("seattle", "219 2nd ave s")] = "5247800655"
    try:
        _gathered(tmp_path, "seattle|219 2nd Ave S, Seattle", "seattle", "219 2nd Ave S, Seattle", "5247800655",
                  staged=False)
        _gathered(tmp_path, "austin|4612 Berkman Dr, Austin", "austin", "4612 Berkman Dr, Austin", "0219160515",
                  staged=True)
        eng = serve.Engine(tmp_path, prep=FakePrep(tmp_path), renderer=FakeRenderer(), clock=lambda: 1000.0)
        kept = eng.submit("4612 Berkman Dr", "austin")
        assert kept.state == "done" and kept.reused  # the demo site: no work
        r = eng.submit("219 2nd Ave S", "seattle")
        assert r.state == "waiting" and not r.reused
        run_fast(eng)
        r = eng.get(r.id)
        assert [c for c in eng.prep.calls if c in ("terrain", "context", "sun", "plan", "stage")] == \
            ["terrain", "context", "sun", "plan", "stage"]
        assert r.state == "render_queue" and r.viewer == "seattle/5247800655/index.html" and not r.reused
        assert (tmp_path / "output/sites/seattle/5247800655/live.json").is_file()
        e = batch.load_state(tmp_path)["sites"]["seattle|219 2nd Ave S, Seattle"]
        assert e["finished"] is False  # its outputs are not in output/sites any more
        assert e["name"] == "A Named Park" and r.site["title"] == "A Named Park"  # the batch's name is kept
    finally:
        del FakePrep.STREETS[("seattle", "219 2nd ave s")]


def test_without_blender_the_plan_stays_and_the_reason_is_plain(engine, monkeypatch):
    monkeypatch.setattr(engine.renderer, "ready", lambda: "Blender not found", raising=False)
    r = engine.submit("1635 11th Ave, Seattle", "auto")
    run_fast(engine)
    engine.render_once()
    r = engine.get(r.id)
    assert r.state == "failed" and r.label == serve.say("no_blender") and not engine.renderer.submitted
    assert r.viewer  # the plan is still shown
    monkeypatch.setenv("S2S_BLENDER", "/nonexistent/blender")
    assert "Blender" in serve.LocalRenderer(Path(".")).ready()
