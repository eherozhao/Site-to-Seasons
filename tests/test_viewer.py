"""The static deck.gl viewer, staged into output/ and served on loopback.

* served from output/ with http.server on 127.0.0.1 only.
* sun-hours raster over the parcel with a month selector; renders with
     season and growth-year controls.
* offline: deck.gl is vendored and the page loads nothing from the network.

The map opens turned and fitted to the parcel (bearing and fit maths
in viewer/lib.js, tested in node), and the header answers "Will it be too
shady?" from the parcel's pixels of the sun-hours GeoTIFFs (viewer.json
``parcelSun``).

The page logic in viewer/lib.js is tested with node when node is on PATH.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

import pytest

from s2s import pipeline, viewer
from s2s.plants import SEASONS

REPO = Path(__file__).resolve().parents[1]
VIEWER = REPO / "viewer"
FIXTURES = REPO / "tests" / "fixtures"
PARCEL = FIXTURES / "parcel_spheres.geojson"
NODE = shutil.which("node")


def _sun_hours(out: Path) -> None:
    """A sun_hours/ directory as s2s.summarize writes it (tiny PNGs)."""
    from s2s import summarize

    d = out / "sun_hours"
    d.mkdir(parents=True)
    import numpy as np

    rgba = summarize.colourize(np.full((2, 2), 7.0, dtype=np.float32))
    for name in [summarize.monthly_name(m, "png") for m in range(1, 13)] + [summarize.annual_name("png")]:
        summarize.write_png(d / name, rgba)
    meta = {
        "crs": "EPSG:2926",
        "corners_lonlat": [
            [-122.3402, 47.6153], [-122.3402, 47.6164], [-122.3386, 47.6164], [-122.3386, 47.6153],
        ],
        "units": "hours/day",
        "vmin": 0,
        "vmax": 15,
        "colour_stops": [[s, list(c)] for s, c in summarize.COLOUR_STOPS],
        "year": "2026",
        "images": {"annual": summarize.annual_name("png"),
                   **{str(m): summarize.monthly_name(m, "png") for m in range(1, 13)}},
    }
    (d / summarize.JSON_NAME).write_text(json.dumps(meta))


@pytest.fixture
def staged(tmp_path: Path) -> Path:
    out = tmp_path / "output"
    (out / "render").mkdir(parents=True)
    (out / "render" / "render_summer_y10.png").write_bytes(b"png")
    (out / "render" / "render_winter_y0.png").write_bytes(b"png")
    _sun_hours(out)
    viewer.stage(out, parcel=PARCEL)
    return out


# ---------------------------------------------------------------- staging


def test_stage_copies_the_page_into_output(staged: Path) -> None:
    for rel in ("index.html", "app.js", "lib.js", "style.css", viewer.DECK_JS):
        assert (staged / rel).is_file(), rel
    assert (staged / "index.html").read_text() == (VIEWER / "index.html").read_text()


def test_stage_writes_the_parcel_in_lon_lat(staged: Path) -> None:
    src = json.loads(PARCEL.read_text())
    gj = json.loads((staged / "parcel.geojson").read_text())
    assert "crs" not in gj  # RFC 7946: WGS84 lon/lat, no crs member
    ring = gj["features"][0]["geometry"]["coordinates"][0]
    assert len(ring) == len(src["features"][0]["geometry"]["coordinates"][0])
    assert ring[0] == ring[-1]
    for lon, lat in ring:
        assert -122.345 < lon < -122.335 and 47.613 < lat < 47.619  # the Spheres block


def test_parcel_lies_inside_the_sun_hours_raster(tmp_path: Path) -> None:
    """The overlay and the outline line up: same site, same projection."""
    out = tmp_path / "output"
    _sun_hours(out)
    viewer.stage(out, parcel=PARCEL)
    corners = json.loads((out / "sun_hours" / "sun_hours.json").read_text())["corners_lonlat"]
    lons, lats = [c[0] for c in corners], [c[1] for c in corners]
    ring = json.loads((out / "parcel.geojson").read_text())["features"][0]["geometry"]["coordinates"][0]
    for lon, lat in ring:
        assert min(lons) <= lon <= max(lons) and min(lats) <= lat <= max(lats)


def test_viewer_json_lists_every_season_and_year_and_which_renders_exist(staged: Path) -> None:
    v = json.loads((staged / "viewer.json").read_text())
    assert v["seasons"] == list(SEASONS)
    assert v["years"] == [0, 3, 10]
    assert v["months"] == list(range(1, 13))
    assert set(v["renders"]) == set(SEASONS)
    for season in SEASONS:
        assert set(v["renders"][season]) == {"0", "3", "10"}
    assert v["renders"]["summer"]["10"] == "render/render_summer_y10.png"
    assert v["renders"]["winter"]["0"] == "render/render_winter_y0.png"
    assert v["renders"]["spring"]["3"] is None


def test_viewer_json_points_at_sun_hours_and_parcel(staged: Path) -> None:
    v = json.loads((staged / "viewer.json").read_text())
    assert v["sunHours"] == "sun_hours/sun_hours.json"
    assert v["parcel"] == "parcel.geojson"
    assert v["site"]["address"].startswith("2111 7TH AVE")


def test_viewer_json_is_null_where_nothing_ran_yet(tmp_path: Path) -> None:
    out = tmp_path / "output"
    viewer.stage(out, parcel=PARCEL)
    v = json.loads((out / "viewer.json").read_text())
    assert v["sunHours"] is None
    assert all(p is None for s in v["renders"].values() for p in s.values())


def test_stage_refuses_a_missing_parcel(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="parcel"):
        viewer.stage(tmp_path / "output", parcel=tmp_path / "nope.geojson")


def test_years_and_seasons_match_the_pipeline() -> None:
    assert tuple(viewer.YEARS) == pipeline.YEARS and tuple(viewer.SEASONS) == pipeline.SEASONS


def test_cli_stages_and_prints_the_serve_command(tmp_path: Path, capsys) -> None:
    out = tmp_path / "output"
    assert viewer.main(["--output", str(out), "--parcel", str(PARCEL)]) == 0
    assert (out / "index.html").is_file()
    said = capsys.readouterr().out
    assert "--bind 127.0.0.1" in said and "http://127.0.0.1:8000/" in said


def test_cli_exits_2_without_a_parcel(tmp_path: Path, capsys) -> None:
    assert viewer.main(["--output", str(tmp_path / "o"), "--parcel", str(tmp_path / "x.geojson")]) == 2
    assert "parcel" in capsys.readouterr().err


# ---------------------------------------------------------------- page wiring


def test_page_has_month_season_and_year_controls() -> None:
    html = (VIEWER / "index.html").read_text()
    for el_id in ("map", "month", "season", "years", "render", "legend"):
        assert re.search(rf'id="{el_id}"', html), el_id


def test_app_draws_the_raster_on_its_corners_and_the_parcel_outline() -> None:
    js = (VIEWER / "app.js").read_text()
    assert "BitmapLayer" in js and "S2S.bitmapBounds(meta)" in js
    assert "corners_lonlat" in (VIEWER / "lib.js").read_text()
    assert "GeoJsonLayer" in js and "parcel" in js


# ---------------------------------------------------------------- offline


class _Refs(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.refs: list[str] = []

    def handle_starttag(self, tag, attrs) -> None:
        for k, v in attrs:
            if k in ("src", "href") and v:
                self.refs.append(v)


def test_page_loads_only_local_files() -> None:
    p = _Refs()
    p.feed((VIEWER / "index.html").read_text())
    assert p.refs, "index.html references no scripts"
    for ref in p.refs:
        if ref.startswith("#"):  # a link to a section of the same page
            continue
        assert "://" not in ref and not ref.startswith("//"), ref
        assert (VIEWER / ref).is_file(), ref
    for name in ("app.js", "lib.js", "style.css"):
        assert "://" not in (VIEWER / name).read_text(), name


def test_vendored_deck_gl_is_pinned() -> None:
    path = VIEWER / viewer.DECK_JS
    assert hashlib.sha256(path.read_bytes()).hexdigest() == viewer.DECK_SHA256
    notes = (VIEWER / "vendor" / "README.md").read_text()
    assert viewer.DECK_VERSION in notes and viewer.DECK_SHA256 in notes and "MIT" in notes
    assert (VIEWER / "vendor" / "deck.gl-LICENSE").is_file()


# ---------------------------------------------------------------- serving


def test_serve_binds_loopback_and_serves_the_staged_page(staged: Path) -> None:
    server = viewer.make_server(staged, port=0)
    host, port = server.server_address[:2]
    assert host == "127.0.0.1"
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        for rel in ("", "viewer.json", "parcel.geojson", viewer.DECK_JS):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/{rel}", timeout=5) as r:
                assert r.status == 200, rel
    finally:
        server.shutdown()
        server.server_close()


def test_there_is_no_way_to_bind_another_interface() -> None:
    src = (REPO / "s2s" / "viewer.py").read_text()
    assert "0.0.0.0" not in src and "--host" not in src and '"--bind"' not in src
    for f in VIEWER.glob("*"):
        if f.is_file() and f.suffix in (".html", ".js", ".css", ".md"):
            assert "0.0.0.0" not in f.read_text(), f


def test_readme_serves_output_on_loopback() -> None:
    readme = (REPO / "README.md").read_text()
    assert "python -m s2s.viewer" in readme
    assert "python -m http.server --bind 127.0.0.1" in readme
    assert "0.0.0.0" not in readme


# ---------------------------------------------------------------- page logic in node


@pytest.mark.skipif(NODE is None, reason="node is not on PATH")
def test_viewer_lib_in_node(staged: Path) -> None:
    proc = subprocess.run(
        [NODE, "--test", str(REPO / "tests" / "viewer_lib.test.js")],
        env={**os.environ, "S2S_PARCEL": str(staged / "parcel.geojson")},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_page_says_so_and_shows_the_raster_image_when_webgl_is_missing() -> None:
    """A blank map on stage is the worst outcome; without WebGL show the PNG and a note."""
    html = (VIEWER / "index.html").read_text()
    assert re.search(r'id="map-fallback"', html)
    js = (VIEWER / "app.js").read_text()
    assert "S2S.hasWebGL(" in js and "map-fallback" in js
    assert "hasWebGL" in (VIEWER / "lib.js").read_text()


# ---------------------------------------------------------------- The shade answer


def _hours_tifs(out: Path, monthly, annual: float) -> None:
    """sun_hours/*.tif over the fixture parcel, EPSG:2926, 2 ft pixels.

    ``monthly(month, xs)`` gives the hours of each column from its easting.
    """
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    from s2s import summarize

    d = out / "sun_hours"
    d.mkdir(parents=True, exist_ok=True)
    x0, y1, px, w, h = 1268860.0, 228400.0, 2.0, 130, 125
    xs = x0 + px * (np.arange(w) + 0.5)
    profile = dict(driver="GTiff", width=w, height=h, count=1, dtype="float32", crs="EPSG:2926",
                   transform=from_origin(x0, y1, px, px), nodata=summarize.NODATA)
    bands = {summarize.monthly_name(m): np.tile(monthly(m, xs), (h, 1)) for m in range(1, 13)}
    bands[summarize.annual_name()] = np.full((h, w), annual)
    bands[summarize.annual_name()][0, 0] = summarize.NODATA  # outside the parcel; must not matter
    for name, band in bands.items():
        with rasterio.open(d / name, "w", **profile) as dst:
            dst.write(band.astype("float32"), 1)


def test_parcel_sun_counts_only_parcel_pixels(tmp_path: Path) -> None:
    import numpy as np

    out = tmp_path / "output"
    mid = 1268985.0  # about the parcel's middle easting
    _hours_tifs(out, lambda m, xs: np.where(xs < mid, 8.0, 1.0) if 4 <= m <= 9 else np.zeros_like(xs), 4.0)
    s = viewer.parcel_sun(out, PARCEL)
    assert s["growingMonths"] == [4, 5, 6, 7, 8, 9]
    assert s["thresholds"] == {"partSun": 3, "fullSun": 6}
    assert s["medianAnnual"] == 4.0
    assert s["pixels"] > 1000  # the parcel is ~3,650 m2, 2 ft pixels are 0.37 m2
    sh = s["shares"]
    assert sh["partSun"] == 0
    assert abs(sh["fullSun"] + sh["shade"] - 1) < 1e-9
    assert 0.35 < sh["fullSun"] < 0.65  # half the parcel each side of mid
    # a pixel outside the parcel is ignored: all-8 h outside would change nothing


def test_parcel_sun_classes_follow_the_thresholds(tmp_path: Path) -> None:
    import numpy as np

    for hours, key in ((2.99, "shade"), (3.0, "partSun"), (5.99, "partSun"), (6.0, "fullSun")):
        out = tmp_path / str(hours)
        _hours_tifs(out, lambda m, xs, h=hours: np.full_like(xs, h), hours)
        s = viewer.parcel_sun(out, PARCEL)
        assert s["shares"][key] == 1.0, (hours, s["shares"])
        assert abs(s["medianGrowing"] - hours) < 1e-6


def test_parcel_sun_is_none_without_the_rasters(tmp_path: Path) -> None:
    assert viewer.parcel_sun(tmp_path, PARCEL) is None


def test_viewer_json_carries_the_parcel_sun_summary(tmp_path: Path) -> None:
    import numpy as np

    out = tmp_path / "output"
    _hours_tifs(out, lambda m, xs: np.full_like(xs, 5.0), 3.0)
    viewer.stage(out, parcel=PARCEL)
    v = json.loads((out / "viewer.json").read_text())
    assert v["parcelSun"]["medianGrowing"] == 5.0
    assert v["parcelSun"]["shares"]["partSun"] == 1.0
    # everything The viewer wrote is still there, unchanged in shape
    assert {"site", "seasons", "years", "months", "parcel", "sunHours", "renders"} <= set(v)


def test_viewer_json_carries_the_site_address_and_pin_beside_parcel_sun(tmp_path: Path) -> None:
    """Integration: the address lookup's site (address, PIN) and the viewer's parcelSun in one viewer.json."""
    import numpy as np

    out = tmp_path / "output"
    _hours_tifs(out, lambda m, xs: np.full_like(xs, 5.0), 3.0)
    viewer.stage(out, parcel=PARCEL)
    v = json.loads((out / "viewer.json").read_text())
    assert v["site"]["address"].startswith("2111 7TH AVE")
    assert v["site"]["pin"] == "0660000220"
    assert v["parcelSun"]["medianGrowing"] == 5.0


def test_header_shows_the_site_address_from_viewer_json() -> None:
    """Integration: the viewer's header slot is filled from the address lookup's site.address."""
    html = (VIEWER / "index.html").read_text()
    app = (VIEWER / "app.js").read_text()
    assert 'id="site"' in html
    # The header lines come from S2S.siteHeader, which keeps the
    # single-site address on this line (tests/viewer_lib.test.js).
    assert '$("site").textContent = h.address' in app
    assert "S2S.siteHeader(index.site)" in app


def test_viewer_json_parcel_sun_is_null_where_nothing_ran_yet(tmp_path: Path) -> None:
    out = tmp_path / "output"
    viewer.stage(out, parcel=PARCEL)
    assert json.loads((out / "viewer.json").read_text())["parcelSun"] is None


# ---------------------------------------------------------------- Page


def test_page_opens_on_the_parcel_with_a_north_arrow() -> None:
    js = (VIEWER / "app.js").read_text()
    assert "S2S.alignedView(" in js  # FitView + parcelFrame, by align mode
    assert "S2S.initialView(" not in js  # the raster box no longer drives the view
    assert "S2S.dimPolygon(" in js and "S2S.northArrowAngle(" in js
    html = (VIEWER / "index.html").read_text()
    for el_id in ("north", "answer", "reset-view"):
        assert re.search(rf'id="{el_id}"', html), el_id
    # the parcel outline is the last (top) layer
    assert js.rindex('id: "parcel"') > js.rindex('id: "sun-hours"')
    assert js.rindex('id: "parcel"') > js.rindex('id: "dim"')


def test_styles_use_system_fonts_and_no_remote_assets() -> None:
    css = (VIEWER / "style.css").read_text()
    assert "@import" not in css and "@font-face" not in css
    assert not re.search(r"url\(\s*['\"]?(https?:)?//", css)
    assert "system-ui" in css
    for name in ("app.js", "lib.js"):
        src = (VIEWER / name).read_text()
        assert not re.search(r"""(fetch|src\s*=|import\()\s*\(?\s*['"`](https?:)?//""", src), name


# ---------------------------------------------------------------- North up, Align to parcel


def test_page_opens_north_up_with_an_align_to_parcel_button() -> None:
    html = (VIEWER / "index.html").read_text()
    m = re.search(r'<button id="align-view"[^>]*aria-pressed="false"[^>]*>([^<]*)</button>', html)
    assert m, "no align-view toggle button"
    # next to Re-centre, in the same map controls group
    assert html.index('id="reset-view"') < html.index('id="align-view"')
    assert "turned to the parcel's edges" not in html  # the map no longer opens turned
    js = (VIEWER / "app.js").read_text()
    assert "S2S.DEFAULT_ALIGN" in js and "S2S.alignedView(" in js and "S2S.toggleAlign(" in js
    assert "S2S.alignButton(" in js and "S2S.orientationNote(" in js
    assert "S2S.parcelFrame(" not in js  # the view comes from alignedView in both modes
    # the no-WebGL canvas keeps the toggle (Re-centre has nothing to undo there)
    assert '$("align-view").hidden = true' not in js


def test_lib_keeps_the_unit_5b_bearing() -> None:
    lib = (VIEWER / "lib.js").read_text()
    assert "function parcelBearing(" in lib and "parcelBearing: parcelBearing" in lib


# ---------------------------------------------------------------- Full colour, optional dim toggle


def test_page_has_a_dim_toggle_off_by_default_next_to_align() -> None:
    html = (VIEWER / "index.html").read_text()
    m = re.search(r'<button id="dim-view"[^>]*aria-pressed="false"[^>]*>([^<]*)</button>', html)
    assert m, "no dim-view toggle button"
    assert re.search(r"dim outside parcel: off", m.group(1), re.I)
    assert html.index('id="align-view"') < html.index('id="dim-view"') < html.index("</div>", html.index('id="dim-view"'))
    js = (VIEWER / "app.js").read_text()
    assert "S2S.DEFAULT_DIM" in js and "S2S.toggleDim(" in js and "S2S.dimButton(" in js
    # the deck.gl layers and the canvas fallback both follow the toggle
    assert "S2S.mapLayerIds(" in js and "S2S.dimColour(" in js
    assert js.count("state.dim") >= 3
    # the caption comes from mapNote, which knows the toggle state
    assert "S2S.mapNote(" in js
    assert "Sun outside the parcel is dimmed." not in js
    assert "const DIM =" not in js  # the colour lives in lib.js now


def test_header_numbers_stay_parcel_only() -> None:
    js = (VIEWER / "app.js").read_text()
    head = js[js.index("function drawHeader("):js.index("function stopColour(")]
    assert "state.dim" not in head and "S2S.shadeAnswer(index.parcelSun)" in head


def test_recentre_works_every_time_not_only_the_first() -> None:
    """deck.gl ignores an initialViewState deep-equal to the last one, so a second
    Re-centre after a pan did nothing. The page owns the view state instead."""
    js = (VIEWER / "app.js").read_text()
    assert "initialViewState" not in js
    assert re.search(r"viewState:\s*view\b", js)  # Deck is constructed controlled
    change = js[js.index("onViewStateChange"):]
    change = change[:change.index("},")]
    assert "view = e.viewState" in change and "deckgl.setProps({ viewState: view })" in change
    refit = js[js.index("function refit("):js.index("function initControls(")]
    assert "view = Object.assign({}, home" in refit and "deckgl.setProps({ viewState: view })" in refit


# ---------------------------------------------------------------- Titles and the back link


def test_single_site_viewer_has_no_back_link_and_keeps_its_name(tmp_path: Path) -> None:
    out = tmp_path / "output"
    viewer.stage(out, parcel=PARCEL)
    v = json.loads((out / "viewer.json").read_text())
    assert v["site"]["back"] is None
    assert v["site"]["name"] == "Amazon Spheres block" and v["site"]["address"].startswith("2111 7TH AVE")
    assert "title" not in v["site"] and "place" not in v["site"]


def test_batch_viewer_carries_its_title_place_and_back_link(tmp_path: Path) -> None:
    from s2s import labels

    out = tmp_path / "output" / "sites" / "seattle" / "0660000220"
    lab = labels.label("2111 7th Ave, Seattle", "Seattle", "Amazon Spheres", "Denny Triangle", "0660000220")
    viewer.stage(out, parcel=PARCEL, label=lab, back="../../index.html")
    v = json.loads((out / "viewer.json").read_text())["site"]
    assert v["title"] == "Amazon Spheres" and v["place"] == "Denny Triangle, Seattle"
    assert v["street"] == "2111 7th Ave" and v["named"] is True and v["pin"] == "0660000220"
    assert v["back"] == "../../index.html"


def test_page_has_a_hidden_back_link_that_the_app_shows_only_with_one() -> None:
    class P(HTMLParser):
        back = None

        def handle_starttag(self, tag, attrs):
            a = dict(attrs)
            if a.get("id") == "back":
                P.back = (tag, a)

    html = (VIEWER / "index.html").read_text()
    P().feed(html)
    tag, a = P.back
    assert tag == "a" and "hidden" in a and a.get("class") == "back"
    assert "\u2190 All sites" in html or "&larr; All sites" in html
    app = (VIEWER / "app.js").read_text()
    assert re.search(r'\$\("back"\)\.hidden\s*=\s*!h\.back', app)
    for el in ("site-name", "site-place", "site", "site-pin"):
        assert f'id="{el}"' in html


def test_a_mostly_building_site_is_staged_with_its_sun_and_no_renders(tmp_path: Path) -> None:
    out = tmp_path / "output" / "sites" / "austin" / "0105001001"
    (out / "render").mkdir(parents=True)
    (out / "render" / "render_summer_y10.png").write_bytes(b"x")
    sun = {"medianGrowing": 9.0, "medianAnnual": None, "shares": {"fullSun": 1.0, "partSun": 0.0, "shade": 0.0}}
    viewer.stage(out, parcel=PARCEL, garden={"designed": False, "note": "Mostly building"}, sun=sun)
    v = json.loads((out / "viewer.json").read_text())
    assert v["garden"] == {"designed": False, "note": "Mostly building"}
    assert all(y is None for s in v["renders"].values() for y in s.values())
    assert v["parcelSun"] == sun  # no sun-hours rasters here: the given sun
    viewer.stage(tmp_path / "plain", parcel=PARCEL)
    assert json.loads((tmp_path / "plain" / "viewer.json").read_text())["garden"] == {"designed": True, "note": None}


def test_the_page_swaps_the_render_for_the_note_when_there_is_no_garden() -> None:
    html = (VIEWER / "index.html").read_text()
    app = (VIEWER / "app.js").read_text()
    assert 'id="no-garden"' in html and 'id="render-controls"' in html
    assert "S2S.gardenState(index)" in app and '$("no-garden").hidden = g.designed' in app
    assert '$("render").closest("figure").hidden = !vis(false).render' in app  # S2S.frameVisibility: hidden when not designed


# ---------------------------------------------------------------- The plan on the map, the live banner


def test_plan_lonlat_keeps_only_the_map_and_hover_card_fields() -> None:
    gj = viewer.plan_lonlat(FIXTURES / "mini_plan.geojson")
    src = json.loads((FIXTURES / "mini_plan.geojson").read_text())
    assert gj["type"] == "FeatureCollection" and "crs" not in gj
    assert len(gj["features"]) == len(src["features"])
    kinds = {(f["geometry"]["type"], f["properties"]["kind"]) for f in gj["features"]}
    assert ("Polygon", "planting") in kinds and ("Point", "planting") in kinds and ("LineString", "hardscape") in kinds
    for f in gj["features"]:
        assert set(f["properties"]) <= set(viewer.PLAN_PROPS) | {"categoryLabel", "size"}  # The viewer's hover card
        lon, lat = (f["geometry"]["coordinates"] if f["geometry"]["type"] == "Point" else
                    f["geometry"]["coordinates"][0] if f["geometry"]["type"] == "LineString" else
                    f["geometry"]["coordinates"][0][0])
        assert -122.4 < lon < -122.3 and 47.5 < lat < 47.7


def test_stage_writes_the_plan_when_given(tmp_path: Path) -> None:
    out = tmp_path / "out"
    viewer.stage(out, parcel=PARCEL, plan=FIXTURES / "mini_plan.geojson")
    idx = json.loads((out / "viewer.json").read_text())
    assert idx["plan"] == "plan.geojson" and (out / "plan.geojson").is_file()
    viewer.stage(tmp_path / "bare", parcel=PARCEL)
    assert json.loads((tmp_path / "bare" / "viewer.json").read_text())["plan"] is None


def test_viewer_has_the_live_banner_and_the_plan_layer() -> None:
    html = (VIEWER / "index.html").read_text()
    assert 'id="live"' in html and 'id="live-cancel"' in html
    js = (VIEWER / "app.js").read_text()
    assert '"live.json"' in js and "S2S.liveBanner(" in js and '"plan"' in js


# ---------------------------------------------------------------- The render pop-out


def test_render_has_a_view_larger_button_and_a_lightbox_dialog() -> None:
    html = (VIEWER / "index.html").read_text()
    assert re.search(r'<button id="render-pop"[^>]*aria-label="View larger"[^>]*title="View larger"', html)
    assert re.search(r'<div id="lightbox"[^>]*role="dialog"[^>]*aria-modal="true"', html)
    for part in ("lb-img", "lb-caption", "lb-season", "lb-years", "lb-full", "lb-close", "lb-kind"):
        assert f'id="{part}"' in html, part


def test_the_lightbox_wiring_follows_lib_and_the_fullscreen_api() -> None:
    app = (VIEWER / "app.js").read_text()
    css = (VIEWER / "style.css").read_text()
    # The button follows the frame on the page: none for "not yet" or a mostly-building site.
    assert '$("render-pop").hidden = !S2S.canPopOut(index, state.season, state.years)' in app
    assert "S2S.lightboxKey(" in app and "S2S.lightboxReduce(" in app and "S2S.lightboxCaption(" in app
    assert "requestFullscreen" in app and "exitFullscreen" in app
    assert 'document.body.classList.add("lb-open")' in app  # scroll lock
    assert "body.lb-open { overflow: hidden" in css
    assert re.search(r"#lb-img \{[^}]*object-fit: contain", css)
    # Visible on hover and focus, always on touch screens.
    assert ".render-frame:hover .pop" in css and ".pop:focus-visible" in css
    assert "@media (hover: none) and (pointer: coarse)" in css


def test_unit10_viewer_json_lists_the_ai_stylized_images_and_the_page_labels_them(tmp_path: Path) -> None:
    out = tmp_path / "output"
    (out / "render").mkdir(parents=True)
    (out / "render" / "render_summer_y10.png").write_bytes(b"png")
    (out / "stylize").mkdir()
    (out / "stylize" / "stylized_summer_y10.png").write_bytes(b"png")
    viewer.stage(out, parcel=PARCEL)
    v = json.loads((out / "viewer.json").read_text())
    assert v["stylized"]["summer"]["10"] == "stylize/stylized_summer_y10.png"
    assert v["stylized"]["winter"]["0"] is None and set(v["stylized"]) == set(SEASONS)
    html = (VIEWER / "index.html").read_text()
    assert 'id="stylized"' in html and "AI-stylized" in html and "Blender render" in html
    nogarden = tmp_path / "nogarden"
    viewer.stage(nogarden, parcel=PARCEL, garden={"designed": False, "note": "no"})
    assert all(y is None for s in json.loads((nogarden / "viewer.json").read_text())["stylized"].values()
               for y in s.values())


def test_site_pages_have_exactly_one_theme_switch() -> None:
    """The nav bar's switch (drawNav adds data-s2s-theme-toggle) or the page's own, never neither."""
    app = (VIEWER / "app.js").read_text()
    assert '"data-s2s-theme-toggle": ""' in app  # drawNav's button
    assert '$("theme-toggle").hidden = nav;' in app
    assert 'id="theme-toggle"' in (VIEWER / "index.html").read_text()
