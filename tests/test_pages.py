"""The sub-pages beside the ranking page and the nav bar that links them.

Offline and fast: tiny PNG stand-ins in tmp_path, no Blender, no network.
The page list follows the files present (none, some, all); every staged page
carries the bar; every relative link resolves inside output/sites; no
generated page holds an absolute path.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

from s2s import batch, pages, ranking, viewer

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures"
PARCEL = FIXTURES / "parcel_spheres.geojson"
PNG = bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010806000000"
                    "1f15c4890000000d49444154789c6360f8cfc0f01f0005000201e2e1a8a9"
                    "0000000049454e44ae426082")
INDEX = {"sites": [
    {"city": "seattle", "cityName": "Seattle", "pin": "1731800300", "title": "Kerry Park",
     "address": "211 W Highland Dr", "style": "pnw_woodland"},
    {"city": "austin", "cityName": "Austin", "pin": "0206010701", "title": "Republic Square",
     "address": "422 Guadalupe St", "style": "hill_country"},
], "totals": {}}


def _png(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(PNG)
    return p


def _site(sites: Path, rel: str, view3d=False, stylized=False) -> Path:
    d = sites / rel
    d.mkdir(parents=True, exist_ok=True)
    (d / "viewer.json").write_text("{}")
    (d / "index.html").write_text("<!doctype html><title>site</title>")
    _png(d / "render" / "render_summer_y10.png")
    if stylized:
        _png(d / "stylize" / "stylized_summer_y10.png")
    if view3d:
        (d / "3d").mkdir()
        (d / "3d" / "view3d.json").write_text("{}")
        (d / "view3d.js").write_text("// 3D tab")
        (d / "index.html").write_text('<!doctype html><title>site</title><script src="view3d.js"></script>')
    return d


def _sources(tmp: Path, sweep=False, preview=False, gallery=False) -> pages.Sources:
    s = pages.Sources(tmp / "b" / "sweep", tmp / "b" / "preview", tmp / "b" / "gallery")
    if sweep:
        _png(s.stylize_sweep / "grid_austin_summer_y10.png")
        _png(s.stylize_sweep / "grid_old_summer_y10.png")  # not in grids.json
        (s.stylize_sweep / "grids.json").write_text(json.dumps({"grids": ["grid_austin_summer_y10.png"]}))
    if preview:
        for when in ("before", "after"):
            _png(s.sand3d_preview / f"austin_0206010701_{when}_summer.png")
        _png(s.sand3d_preview / "before_after_reference.png")  # has photos of people: never copied
    if gallery:
        _png(s.sand3d_gallery / "arborvitae_eye.png")
        _png(s.sand3d_gallery / "arborvitae_above.png")
        _png(s.sand3d_gallery / "source" / "arborvitae.jpg")
        (s.sand3d_gallery / "gallery.json").write_text(json.dumps([
            {"key": "arborvitae", "label": "western red cedar", "species": ["Thuja plicata"], "height_m": 20, "width_m": 6},
            {"key": "../evil", "label": "bad key"}]))
    return s


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links, self.navs = [], 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "nav" and "s2s-nav" in (a.get("class") or ""):
            self.navs += 1
        if tag == "base":  # not a link: the ranking page's <base href="../">
            return
        for k in ("href", "src"):
            if a.get(k):
                self.links.append(a[k])


def _parse(f: Path) -> _Links:
    p = _Links()
    p.feed(f.read_text())
    return p


def _generated_html(sites: Path) -> list[Path]:
    out = [f for f in (sites / "index.html", sites / "ranking" / "index.html") if f.is_file()]
    for key in ("stylize", "sand3d"):
        if (sites / key).is_dir():
            out += sorted((sites / key).rglob("*.html"))
    return out


def _keys(nav):
    return [p["key"] for p in nav]


# ---------------------------------------------------------------- what is built


def test_no_sources_gives_the_ranking_only(tmp_path: Path) -> None:
    sites = tmp_path / "sites"
    nav = pages.build(sites, _sources(tmp_path), INDEX)
    assert _keys(nav) == ["ranking"]
    assert not (sites / "stylize").exists() and not (sites / "sand3d").exists()
    assert json.loads((sites / "pages.json").read_text())["pages"] == nav


def test_some_sources_link_only_their_pages(tmp_path: Path) -> None:
    sites = tmp_path / "sites"
    nav = pages.build(sites, _sources(tmp_path, sweep=True, gallery=True), INDEX)
    assert _keys(nav) == ["ranking", "sand3d", "stylize"]
    assert (sites / "stylize" / "grid_austin_summer_y10.png").is_file()
    assert (sites / "sand3d" / "gallery" / "index.html").is_file()
    assert not (sites / "sand3d" / "gallery" / "evil_eye.png").exists()
    s = (sites / "stylize" / "index.html").read_text()
    assert "How we chose the settings" in s and "Blender vs AI-stylized" not in s
    assert not re.search(r"Unit \d|spike|sweep", s, re.I)  # no internal names for the audience


def test_every_source_builds_every_page(tmp_path: Path) -> None:
    sites = tmp_path / "sites"
    _site(sites, "seattle/1731800300", view3d=True, stylized=True)
    _site(sites, "austin/0206010701")
    nav = pages.build(sites, _sources(tmp_path, True, True, True), INDEX)
    assert _keys(nav) == ["ranking", "sand3d", "stylize", "view3d"]
    labels = {p["key"]: p["label"] for p in nav}
    assert labels["view3d"] == "3D demo (Kerry Park)"
    assert {p["key"]: p["href"] for p in nav}["view3d"] == "seattle/1731800300/index.html#3d"
    st = (sites / "stylize" / "index.html").read_text()
    assert "Blender vs AI-stylized" in st and st.index("AI stylize</b>") < st.index("Blender vs AI-stylized") < st.index("How we chose")
    assert "../seattle/1731800300/stylize/stylized_summer_y10.png" in st
    sd = (sites / "sand3d" / "index.html").read_text()
    assert "https://huggingface.co/datasets/Sandflow/sand3d-nature" in sd and "CC BY 4.0" in sd
    assert sd.index('class="intro"') < sd.index("gallery/index.html") < sd.index("Before and after")
    assert "Republic Square, summer" in sd and "gallery/index.html" in sd
    assert not list(sites.rglob("*reference*")), "reference photos must never be copied"


def test_a_page_whose_source_goes_away_is_removed(tmp_path: Path) -> None:
    sites = tmp_path / "sites"
    pages.build(sites, _sources(tmp_path, sweep=True), INDEX)
    assert (sites / "stylize").is_dir()
    shutil.rmtree(tmp_path / "b")
    assert _keys(pages.build(sites, _sources(tmp_path), INDEX)) == ["ranking"]
    assert not (sites / "stylize").exists()


def test_a_hand_linked_folder_is_replaced_without_touching_its_target(tmp_path: Path) -> None:
    sites = tmp_path / "sites"
    sites.mkdir()
    target = tmp_path / "hand-made"
    _png(target / "keep.png")
    (sites / "stylize").symlink_to(target)
    pages.build(sites, _sources(tmp_path, sweep=True), INDEX)
    assert not (sites / "stylize").is_symlink() and (sites / "stylize" / "index.html").is_file()
    assert (target / "keep.png").is_file()


def test_a_folder_it_did_not_make_is_refused(tmp_path: Path) -> None:
    sites = tmp_path / "sites"
    _png(sites / "sand3d" / "mine.png")
    with pytest.raises(FileExistsError):
        pages.build(sites, _sources(tmp_path, gallery=True), INDEX)
    assert (sites / "sand3d" / "mine.png").is_file()


# ---------------------------------------------------------------- the bar, links and contents


@pytest.fixture
def full(tmp_path: Path) -> Path:
    sites = tmp_path / "output" / "sites"
    _site(sites, "seattle/1731800300", view3d=True, stylized=True)
    pages.build(sites, _sources(tmp_path, True, True, True), INDEX)
    ranking.write_page(INDEX, sites)
    return sites


def test_every_generated_page_has_the_bar_with_its_page_current(full: Path) -> None:
    files = _generated_html(full)
    assert len(files) == 5  # home, ranking, stylize, sand3d, gallery
    for f in files:
        p = _parse(f)
        assert p.navs == 1, f
        cur = re.findall(r'<a href="[^"]*" aria-current="page">([^<]+)</a>', f.read_text())
        want = {"sites": None, "ranking": "Ranking", "stylize": "Stylize", "sand3d": "Sand3D", "gallery": "Sand3D"}
        assert cur == ([want[f.parent.name]] if want[f.parent.name] else []), f  # Home: nothing current
        assert "data-s2s-theme-toggle" in f.read_text()


def test_every_relative_link_resolves_inside_output_sites(full: Path) -> None:
    root = full.resolve()
    for f in _generated_html(full):
        for link in _parse(f).links:
            if link.startswith(("https://", "http://")):
                continue
            if link.startswith("#"):
                assert '<base href' not in f.read_text(), (f, link)  # a #link under <base> leaves the page
                assert f'id="{link[1:]}"' in f.read_text(), (f, link)
                continue
            path = link.split("#")[0].split("?")[0]
            assert path and not path.startswith("/"), (f, link)
            base = re.search(r'<base href="([^"]+)"', f.read_text())
            target = (f.parent / (base.group(1) if base else "") / path).resolve()
            assert target.is_relative_to(root), (f, link)
            assert target.exists(), (f, link)


def test_no_absolute_paths_in_generated_pages(full: Path) -> None:
    bad = re.compile(r"/home/|/local/|/Users/|[A-Za-z]:\\\\")
    for f in _generated_html(full) + [full / "pages.json"]:
        text = f.read_text()
        assert not bad.search(text), (f, bad.search(text).group(0))
        assert str(full.parent.parent) not in text


def test_ranking_page_lists_the_pages_in_the_nav_only(full: Path) -> None:
    """no "What's here" strip (the nav bar lists the pages), no render-settings note."""
    html = (full / "ranking" / "index.html").read_text()
    assert "s2s-whats" not in html and "What's here" not in html
    assert "samples" not in html.split("</header>")[0]
    nav = html[html.index('<nav class="s2s-nav"'):html.index("</nav>")]
    assert [l for l in ("Ranking", "Sand3D", "Stylize", "3D demo (Kerry Park)") if l in nav] == \
        ["Ranking", "Sand3D", "Stylize", "3D demo (Kerry Park)"]
    assert '<a class="s2s-brand" href="index.html">' in nav  # the brand is the Home link
    assert nav.index("Sand3D") < nav.index("Stylize")
    # the existing page is kept: the address bar, its help and the city filter
    for keep in ('id="address-form"', 'id="address-help"', 'class="filters"'):
        assert keep in html
    assert (full / "theme.css").is_file() and (full / "theme.js").is_file()


def test_ranking_page_without_pages_has_no_bar(tmp_path: Path) -> None:
    ranking.write_page(INDEX, tmp_path)
    html = (tmp_path / "index.html").read_text()
    assert 's2s-nav' not in html.split("<style>")[0] + html.split("</style>")[1].split("<script>")[0]
    assert "s2s-whats" not in html.split("</style>")[1]


def test_site_viewer_gets_the_bar_relative_to_its_folder(tmp_path: Path) -> None:
    sites = tmp_path / "output" / "sites"
    pages.build(sites, _sources(tmp_path, sweep=True), INDEX)
    ranking.write_page(INDEX, sites)
    nav = pages.nav_items(pages.load(sites), None, batch.SITES_ROOT)
    out = sites / "seattle" / "1731800300"
    viewer.stage(out, parcel=PARCEL, back=batch.BACK_LINK, nav=nav)
    v = json.loads((out / "viewer.json").read_text())
    assert [i["href"] for i in v["nav"]] == ["../../ranking/index.html", "../../stylize/index.html"]
    assert not any(i["current"] for i in v["nav"])
    for i in v["nav"]:
        assert (out / i["href"]).resolve().is_file()
    assert v["site"]["back"] == "../../ranking/index.html"  # "← All sites" goes to the ranking
    assert (out / "theme.css").is_file() and (out / "theme.js").is_file()
    html = (REPO / "viewer" / "index.html").read_text()
    assert 'id="s2s-nav"' in html and 'id="back"' in html and 'href="theme.css"' in html


def test_single_site_viewer_has_no_bar(tmp_path: Path) -> None:
    viewer.stage(tmp_path, parcel=PARCEL)
    assert json.loads((tmp_path / "viewer.json").read_text())["nav"] == []


def test_batch_build_pages_uses_the_index_titles(tmp_path: Path) -> None:
    sites = tmp_path / batch.OUTPUT_SITES
    _site(sites, "seattle/1731800300", view3d=True)
    nav = batch.build_pages({"sites": {}}, tmp_path, sources=_sources(tmp_path))
    assert _keys(nav) == ["ranking", "view3d"]
    assert nav[1]["label"] == "3D demo"  # no index title for it: no name invented


def test_no_3d_link_when_the_viewer_cannot_show_3d(tmp_path: Path) -> None:
    """The export is there but the staged page has no 3D tab (The 3D export not merged)."""
    sites = tmp_path / "sites"
    d = _site(sites, "seattle/1731800300", view3d=True)
    (d / "index.html").write_text("<!doctype html><title>site</title><script src=\"app.js\"></script>")
    assert "view3d" not in _keys(pages.build(sites, _sources(tmp_path), INDEX))
    (d / "index.html").write_text('<!doctype html><script src="view3d.js"></script>')
    (d / "view3d.js").unlink()
    assert "view3d" not in _keys(pages.build(sites, _sources(tmp_path), INDEX))
    (d / "view3d.js").write_text("//")
    assert "view3d" in _keys(pages.build(sites, _sources(tmp_path), INDEX))


def test_the_bar_sits_under_the_render_lightbox() -> None:
    css = (REPO / "viewer" / "theme.css").read_text()
    bar = int(re.search(r"--s2s-z-bar:\s*(\d+)", css).group(1))
    lb = re.search(r"\.lightbox\s*\{[^}]*z-index:\s*(\d+)", (REPO / "viewer" / "style.css").read_text(), re.S)
    assert lb and bar < int(lb.group(1))


NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="node is not on PATH")
def test_nav_and_theme_logic_in_node() -> None:
    proc = subprocess.run([NODE, "--test", str(REPO / "tests" / "pages_lib.test.js")], env=dict(os.environ),
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_only_listed_grids_reach_the_stylize_page(tmp_path: Path) -> None:
    sites = tmp_path / "sites"
    pages.build(sites, _sources(tmp_path, sweep=True), INDEX)
    out = sites / "stylize"
    assert (out / "grid_austin_summer_y10.png").is_file()
    assert not (out / "grid_old_summer_y10.png").exists()
    src = _sources(tmp_path / "two", sweep=True)
    (src.stylize_sweep / "grids.json").unlink()
    pages.build(tmp_path / "two" / "sites", src, INDEX)
    assert not (tmp_path / "two" / "sites" / "stylize").exists()  # no grids.json: no grids at all


def test_the_nav_brand_links_to_the_home_page_on_every_page() -> None:
    """"Site to Seasons" in the bar goes to the Home page."""
    nav = [{"key": "ranking", "label": "Ranking", "href": "index.html"}]
    assert '<a class="s2s-brand" href="index.html">Site to Seasons</a>' in pages.nav_html(nav, "ranking")
    assert '<a class="s2s-brand" href="../index.html">' in pages.nav_html(nav, "about", "../")
    assert '<a class="s2s-brand" href="../../index.html">' in pages.nav_html(nav, None, "../../")
    app = (pages.REPO / "viewer" / "app.js").read_text()
    assert 'el("a", null, { class: "s2s-brand", href: (sitesRoot() || "../../") + "index.html" })' in app


def test_the_nav_bar_is_tall_with_large_labels_for_accessibility() -> None:
    """bar 60 px, labels 17 px, brand 18 px, links 8 px 16 px; type scale 15 / 17 / 20."""
    css = (pages.REPO / "viewer" / "theme.css").read_text()
    for token in ("--s2s-bar-h: 60px", "--s2s-nav-size: 17px", "--s2s-brand-size: 18px", "--s2s-size-s: 15px",
                  "--s2s-size-m: 17px", "--s2s-size-l: 20px", "padding: 8px 16px"):
        assert token in css, token


def test_the_3d_demo_link_is_kerry_park_even_when_other_sites_have_3d(tmp_path: Path) -> None:
    """The batch exports 3D for every site; the nav's 3D demo never falls back to the first site scanned."""
    sites = tmp_path / "sites"
    _site(sites, "austin/0102050325", view3d=True)  # scanned before seattle
    _site(sites, "seattle/0660000220", view3d=True)
    assert "view3d" not in _keys(pages.build(sites, _sources(tmp_path), INDEX))  # no Kerry Park: no link
    _site(sites, "seattle/1731800300", view3d=True)
    nav = pages.build(sites, _sources(tmp_path), INDEX)
    assert {p["key"]: p["href"] for p in nav}["view3d"] == "seattle/1731800300/index.html#3d"
