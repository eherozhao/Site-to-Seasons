"""The sub-pages beside the ranking page, and the bar that links them.

    python -m s2s.batch stage        # build them, then restage the viewers and the ranking page
    python -m s2s.pages [--sites output/sites]   # pages only

Each page is generated into ``output/sites/<page>/`` from files the project
already made, and is left out (no folder, no link) when its files are not
there:

* ``stylize/``: every site's AI-stylized frames beside its Blender render
  (``<city>/<PIN>/stylize/stylized_<season>_y<years>.png``, s2s.stylize), and
  one sweep grid (``build/stylize/sweep/grid_*.png``) as the evidence for the
  settings.
* ``sand3d/``: the before/after previews
  (``build/sand3d/preview/<city>_<PIN>_{before,after}_<season>.png``)
  and, at ``sand3d/gallery/``, the model gallery (``build/sand3d/gallery``,
  The camera check's ``gallery.json``, eye and above renders, ``source/`` renders).
* 3D demo: a link only, to the first site whose viewer has a staged
  ``3d/view3d.json``, opened on its 3D tab.

``pages.json`` lists what was built; the ranking page reads it for its nav
bar and "What's here" strip, and ``s2s.batch.stage_viewer`` copies the nav
into each site's ``viewer.json``. Every link is relative and stays inside
output/sites. Images are copied, never linked, so the tree can be copied or
served as it is.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAGES_JSON = "pages.json"
MARKER = ".s2s-page"  # a folder this module generated, safe to rebuild
SEASONS = ("spring", "summer", "fall", "winter")

# (key, nav label). The 3D label names its site.
CURRENT = ' aria-current="page"'
RANKING_HREF = "ranking/index.html"
NAV_ORDER = ("ranking", "sand3d", "stylize", "view3d")  # the brand links Home
LABELS = {"home": "Home", "ranking": "Ranking", "stylize": "Stylize", "sand3d": "Sand3D", "view3d": "3D demo"}


@dataclass(frozen=True)
class Sources:
    stylize_sweep: Path
    sand3d_preview: Path
    sand3d_gallery: Path

    @classmethod
    def default(cls, root: str | Path = REPO) -> "Sources":
        r = Path(root)
        return cls(
            stylize_sweep=r / "build" / "stylize" / "sweep",
            sand3d_preview=r / "build" / "sand3d" / "preview",
            sand3d_gallery=r / "build" / "sand3d" / "gallery",
        )


def _e(v) -> str:
    return html.escape("" if v is None else str(v), quote=True)


# --- the nav bar ---------------------------------------------------------------

def nav_items(pages: list[dict], current: str | None, prefix: str = "") -> list[dict]:
    """The bar's links, with ``prefix`` (``""``, ``"../"`` or ``"../../"``)
    taking each href from output/sites to the page holding the bar."""
    return [{"key": p["key"], "label": p["label"], "href": prefix + p["href"], "current": p["key"] == current}
            for p in pages]


def nav_html(pages: list[dict], current: str | None, prefix: str = "") -> str:
    """The bar, or nothing before ``pages`` has run (no list to show)."""
    if not pages:
        return ""
    links = "".join(
        f'<a href="{_e(i["href"])}"{CURRENT if i["current"] else ""}>{_e(i["label"])}</a>'
        for i in nav_items(pages, current, prefix))
    return (f'<nav class="s2s-nav" aria-label="Site to Seasons pages"><a class="s2s-brand" href="{_e(prefix)}index.html">Site to Seasons</a>'
            f'{links}<span class="s2s-spacer"></span>'
            '<button type="button" class="s2s-theme" data-s2s-theme-toggle>Light</button></nav>')


THEME_FILES = ("theme.css", "theme.js")  # viewer/, the shared look


def copy_theme(out_dir: str | Path, viewer_dir: str | Path = REPO / "viewer") -> None:
    """Put the shared theme beside a page that links it."""
    for f in THEME_FILES:
        _copy(Path(viewer_dir) / f, Path(out_dir) / f)


def load(sites_dir: str | Path) -> list[dict]:
    """The pages ``build`` wrote, or [] when it has not run."""
    f = Path(sites_dir) / PAGES_JSON
    try:
        return json.loads(f.read_text()).get("pages") or []
    except (OSError, ValueError):
        return []


# --- page scaffolding -----------------------------------------------------------

def page_html(title: str, body: str, pages: list[dict], current: str, prefix: str = "../") -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(title)} · Site to Seasons</title>
<link rel="stylesheet" href="{prefix}theme.css">
<script src="{prefix}theme.js"></script>
</head>
<body class="s2s-page">
{nav_html(pages, current, prefix)}
<main>
{body}
</main>
<footer>Site to Seasons. Plant and rock models: Sand3D by Sandflow, CC BY 4.0. This page is static and reads only files beside it.</footer>
</body>
</html>
"""


def _fresh_dir(d: Path) -> Path:
    """An empty folder at ``d``. A symlink there (the hand-linked folders this
    unit replaces) is unlinked, never followed; a folder is removed only when
    this module made it."""
    if d.is_symlink():
        d.unlink()
    elif d.exists():
        if not (d / MARKER).is_file():
            raise FileExistsError(f"{d} exists and was not made by s2s.pages; move it away first")
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / MARKER).write_text("generated by s2s.pages; rebuilt by python -m s2s.batch pages\n")
    return d


def _drop_dir(d: Path) -> None:
    """Remove a page this module made whose sources are gone (symlinks and
    other folders are left alone, and not linked)."""
    if not d.is_symlink() and (d / MARKER).is_file():
        shutil.rmtree(d)


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def _pngs(d: Path, pattern: str) -> list[Path]:
    if not d.is_dir():
        return []
    return sorted(p for p in d.glob(pattern) if p.is_file() and "reference" not in p.name.lower())


def _words(stem: str) -> str:
    return stem.replace("_", " ")


def _titles(index: dict | None) -> dict[str, str]:
    """``<city>/<PIN>`` -> the site's title from index.json."""
    out = {}
    for r in (index or {}).get("sites") or []:
        if r.get("city") and r.get("pin"):
            out[f"{r['city']}/{r['pin']}"] = r.get("title") or r.get("address") or r["pin"]
    return out


def _site_dirs(sites_dir: Path) -> list[Path]:
    return sorted(p for p in sites_dir.glob("*/*") if p.is_dir() and not p.is_symlink()
                  and (p / "viewer.json").is_file())


# --- stylize ------------------------------------------------------------------------

def clean_grids(sweep: Path) -> list[Path]:
    """The sweep grids s2s.stylize_sweep.report lists in grids.json."""
    try:
        doc = json.loads((sweep / "grids.json").read_text())
    except (OSError, ValueError):
        return []
    names = set(doc.get("grids") or [])
    return [p for p in _pngs(sweep, "grid_*.png") if p.name in names]


SAND3D_INTRO = (
    '<section class="intro"><p><b>Sand3D</b> is Sandflow\'s open dataset of 3D nature models: plants, trees and rocks '
    'of real species, as OpenUSD files (<a href="https://huggingface.co/datasets/Sandflow/sand3d-nature">Sandflow/'
    'sand3d-nature on Hugging Face</a>; tools: <a href="https://github.com/Sandflow-ai/sand3d">github.com/Sandflow-ai/'
    'sand3d</a>). Licence: <b>CC BY 4.0</b>, credit "Sand3D by Sandflow".</p>'
    '<p><b>Why we use it:</b> the gardens show real growth forms, so a live oak looks like a live oak and a sword fern '
    'like a sword fern. 32 models, pinned and sha256-checked, baked into Blender meshes the scene places by the species '
    'each planting names; where Sand3D has no match a stand-in is used.</p></section>')

STYLIZE_INTRO = (
    '<section class="intro"><p><b>AI stylize</b> repaints each Blender render as a photograph-like impression: SDXL '
    'img2img with the RealVisXL V5.0 checkpoint, held to the frame by ControlNet Union (the render\'s depth and its '
    'canny edges), through diffusers. It is the last, optional step of each run and needs a GPU.</p>'
    '<p><b>It is an impression, not the design.</b> The Blender render is the plan; the stylized frame shows the mood.</p>'
    '<p class="sub">Model licences: RealVisXL V5.0, CreativeML Open RAIL++-M; ControlNet Union SDXL 1.0, Apache-2.0.</p>'
    '</section>')


def build_stylize(sites_dir: Path, src: Sources, titles: dict) -> dict | None:
    """The intro, Blender vs AI-stylized pairs from the sites' own outputs,
    and one short "How we chose the settings" with one sweep grid."""
    sites = []
    for d in _site_dirs(sites_dir):
        pairs = []
        for s in SEASONS:
            for y in (0, 3, 10):
                st, rd = d / "stylize" / f"stylized_{s}_y{y}.png", d / "render" / f"render_{s}_y{y}.png"
                if st.is_file() and rd.is_file():
                    pairs.append((s, y, rd.relative_to(sites_dir).as_posix(), st.relative_to(sites_dir).as_posix()))
        if pairs:
            sites.append((d.relative_to(sites_dir).as_posix(), pairs))
    grids = clean_grids(src.stylize_sweep)
    grid = next((g for g in grids if g.name.startswith("grid_austin")), grids[0] if grids else None)
    out = sites_dir / "stylize"
    if not (sites or grid):
        _drop_dir(out)
        return None
    _fresh_dir(out)
    parts = ['<h1>AI stylize</h1>' + STYLIZE_INTRO]
    thumb = None
    if sites:
        parts.append('<h2 id="pairs">Blender vs AI-stylized</h2><p class="sub">Left: the Blender render (the design). '
                     'Right: the same frame after AI stylize. From each site\'s own run.</p>')
        for rel, pairs in sites:
            parts.append(f'<h3><a href="../{_e(rel)}/index.html">{_e(titles.get(rel, rel))}</a></h3>')
            for s, y, rd, st in pairs:
                thumb = thumb or st
                parts.append(f'<div class="pair"><figure><img src="../{_e(rd)}" alt="Blender, {s}, year {y}" loading="lazy">'
                             f'<figcaption>Blender, {s}, year {y}</figcaption></figure>'
                             f'<figure><img src="../{_e(st)}" alt="AI-stylized, {s}, year {y}" loading="lazy">'
                             f'<figcaption>AI-stylized, {s}, year {y}</figcaption></figure></div>')
    if grid:
        _copy(grid, out / grid.name)
        thumb = thumb or f"stylize/{grid.name}"
        parts.append('<h2 id="settings">How we chose the settings</h2><p>Strength <b>0.6</b>, edge lock (canny) '
                     '<b>0.5</b>, depth <b>0.6</b>. We tried strengths 0.6, 0.7 and 0.8 with edge locks 0.3 and 0.5 on '
                     'the same frames: above 0.6 the model started inventing things, such as a beach beside an Austin '
                     'street, and 0.5 kept the render\'s edges best.</p>'
                     f'<img class="full" src="{_e(grid.name)}" alt="The settings tried on one Austin frame: '
                     'strength by rows, edge lock by columns">')
    return {"key": "stylize", "label": LABELS["stylize"], "href": "stylize/index.html", "thumb": thumb,
            "blurb": "Blender renders beside their AI-stylized versions, and how the settings were chosen.",
            "_files": [("stylize/index.html", "AI stylize", "".join(parts), "../")]}


# --- sand3d -------------------------------------------------------------------------

_PREVIEW = re.compile(r"(?P<city>[a-z]+)_(?P<pin>[A-Za-z0-9-]+)_(?P<when>before|after)_(?P<season>[a-z]+)\.png")


def _gallery_page(src: Path, out: Path) -> tuple[int, str]:
    """The body of sand3d/gallery/index.html from gallery.json, with its
    images copied into ``out``. Returns the model count and the body."""
    try:
        items = json.loads((src / "gallery.json").read_text())
    except (OSError, ValueError):
        return 0, ""
    parts = ['<p><a href="../index.html">&larr; Sand3D</a></p><h1>Sand3D models: source render and baked form</h1>'
             '<p class="sub">Plant and rock models: Sand3D by Sandflow, CC BY 4.0. Each baked model stands alone on '
             'neutral ground under the same light, at the size the planting draws it at maturity.</p>']
    n = 0
    for it in items:
        key = str(it.get("key") or "")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            continue
        figs = []
        for rel, cap in ((f"source/{key}.jpg", "Sand3D render (source)"), (f"{key}_eye.png", "baked, eye level"),
                         (f"{key}_above.png", "baked, three-quarter from above")):
            if (src / rel).is_file():
                _copy(src / rel, out / rel)
                figs.append(f'<figure><img src="{_e(rel)}" alt="{_e(cap)}" loading="lazy"><figcaption>{_e(cap)}</figcaption></figure>')
        if not figs:
            continue
        n += 1
        size = ""
        if it.get("height_m") is not None:
            size = f'drawn {it["height_m"]} m tall, {it.get("width_m")} m across'
        parts.append(f'<section id="{_e(key)}"><h2>{_e(it.get("label") or key)}</h2>'
                     f'<p class="meta">{_e(", ".join(it.get("species") or []))}{" · " if size and it.get("species") else ""}{_e(size)}</p>'
                     f'<div class="row">{"".join(figs)}</div></section>')
    return n, "".join(parts)


def build_sand3d(sites_dir: Path, src: Sources, titles: dict) -> dict | None:
    groups: dict[tuple, dict] = {}
    for f in _pngs(src.sand3d_preview, "*.png"):
        m = _PREVIEW.fullmatch(f.name)
        if m:
            groups.setdefault((m["city"], m["pin"], m["season"]), {})[m["when"]] = f
    pairs = [(k, v) for k, v in sorted(groups.items()) if "before" in v and "after" in v]
    has_gallery = (src.sand3d_gallery / "gallery.json").is_file()
    out = sites_dir / "sand3d"
    if not (pairs or has_gallery):
        _drop_dir(out)
        return None
    _fresh_dir(out)
    models, gallery = _gallery_page(src.sand3d_gallery, out / "gallery") if has_gallery else (0, "")
    parts = ['<h1>Sand3D in the planting design</h1>' + SAND3D_INTRO]
    thumb = None
    if models:
        parts.append(f'<p><a href="gallery/index.html">The model gallery</a>: {models} models, each as the Sand3D '
                     'source render and as baked for the scene.</p>')
    if pairs:
        parts.append('<h2>Before and after</h2><p class="sub">Left: before (Sapling and procedural plants). '
                     'Right: after (Sand3D models). Local renders, year 10.</p>')
        for (city, pin, season), v in pairs:
            for when in ("before", "after"):
                _copy(v[when], out / v[when].name)
            thumb = thumb or f"sand3d/{v['after'].name}"
            name = titles.get(f"{city}/{pin}", f"{city.title()} {pin}")
            parts.append(f'<h3>{_e(name)}, {_e(season)}</h3><div class="pair">'
                         f'<figure><img src="{_e(v["before"].name)}" alt="before"><figcaption>before</figcaption></figure>'
                         f'<figure><img src="{_e(v["after"].name)}" alt="after"><figcaption>after, Sand3D</figcaption></figure></div>')
    if not thumb and models:
        eye = sorted((out / "gallery").glob("*_eye.png"))
        thumb = f"sand3d/gallery/{eye[0].name}" if eye else None
    blurb = "Before and after Sand3D plant models" + (f", and the gallery of {models} models." if models else ".")
    return {"key": "sand3d", "label": LABELS["sand3d"], "href": "sand3d/index.html", "thumb": thumb,
            "blurb": blurb, "_files": [("sand3d/index.html", "Sand3D", "".join(parts), "../")]
            + ([("sand3d/gallery/index.html", "Sand3D models", gallery, "../../")] if models else [])}


# --- 3D -------------------------------------------------------------------------------

VIEW3D_SCRIPT = "view3d.js"  # The 3D export's 3D tab, loaded by the site's index.html


def can_show_3d(site_dir: Path) -> bool:
    """The staged viewer can show the 3D tab: the export (3d/view3d.json),
    view3d.js beside index.html, and index.html loading it. A viewer staged
    without The 3D export's page has the export but no tab, so it gets no link."""
    page = site_dir / "index.html"
    if not ((site_dir / "3d" / "view3d.json").is_file() and (site_dir / VIEW3D_SCRIPT).is_file() and page.is_file()):
        return False
    return re.search(r'<script[^>]+src="(?:\./)?view3d\.js"', page.read_text()) is not None


VIEW3D_SITE = "seattle/1731800300"  # the "3D demo" link is Kerry Park's, whatever else has a 3D export


def find_view3d(sites_dir: Path, titles: dict) -> dict | None:
    """The 3D demo link: Kerry Park only (The batch exports every site; the demo is pinned)."""
    for d in [sites_dir / VIEW3D_SITE]:
        if can_show_3d(d):
            rel = d.relative_to(sites_dir).as_posix()
            name = titles.get(rel)
            thumb = d / "render" / "render_summer_y10.png"
            return {"key": "view3d", "label": f"{LABELS['view3d']} ({name})" if name else LABELS["view3d"],
                    "href": f"{rel}/index.html#3d",
                    "thumb": thumb.relative_to(sites_dir).as_posix() if thumb.is_file() else None,
                    "blurb": f"Orbit {name or 'the demo site'} in 3D through the seasons and growth years."}
    return None


# --- about ---------------------------------------------------------------------------

# --- build ---------------------------------------------------------------------------

def build(sites_dir: str | Path, src: Sources | None = None, index: dict | None = None) -> list[dict]:
    """Build every page whose files exist, write pages.json, return the list."""
    sites_dir = Path(sites_dir)
    sites_dir.mkdir(parents=True, exist_ok=True)
    src = src or Sources.default()
    if index is None:
        try:
            index = json.loads((sites_dir / "index.json").read_text())
        except (OSError, ValueError):
            index = {}
    titles = _titles(index)
    found = {"home": {"key": "home", "label": LABELS["home"], "href": "index.html", "thumb": None,
                      "blurb": "Site to Seasons in one screen."},
             "ranking": {"key": "ranking", "label": LABELS["ranking"], "href": RANKING_HREF, "thumb": None,
                         "blurb": "Every site ranked by its growing-season sun."}}
    for key, fn in (("stylize", lambda: build_stylize(sites_dir, src, titles)),
                    ("sand3d", lambda: build_sand3d(sites_dir, src, titles)),
                    ("view3d", lambda: find_view3d(sites_dir, titles))):
        p = fn()
        if p:
            found[key] = p
    nav = [{k: v for k, v in found[key].items() if not k.startswith("_")} for key in NAV_ORDER if key in found]
    copy_theme(sites_dir)
    for p in found.values():
        for rel, title, body, prefix in p.get("_files") or []:
            (sites_dir / rel).write_text(page_html(title, body, nav, p["key"], prefix))
    (sites_dir / PAGES_JSON).write_text(json.dumps({"version": 1, "pages": nav}, indent=1) + "\n")
    return nav


def main(argv: list[str] | None = None) -> int:
    d = Sources.default()
    ap = argparse.ArgumentParser(description="Build the sub-pages of output/sites and pages.json.")
    ap.add_argument("--sites", type=Path, default=REPO / "output" / "sites")
    for name in ("stylize_sweep", "sand3d_preview", "sand3d_gallery"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, default=getattr(d, name))
    a = ap.parse_args(argv)
    src = Sources(a.stylize_sweep, a.sand3d_preview, a.sand3d_gallery)
    for p in build(a.sites, src):
        print(f"{p['label']}: {p['href']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
