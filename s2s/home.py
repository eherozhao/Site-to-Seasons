"""The Home page, output/sites/index.html: one tagline, a few links and a hero
that cross-fades one site's year-10 renders through the four seasons.

Opacity-only CSS animation; with prefers-reduced-motion the summer frame
stands still. Offline; theme.css.
"""

from __future__ import annotations

import html
from pathlib import Path

HERO_SITE = "seattle/1731800300"  # Kerry Park
SEASONS = (("spring", "Spring", "Mar 20"), ("summer", "Summer", "Jun 21"), ("fall", "Fall", "Sep 22"),
           ("winter", "Winter", "Dec 21"))
SECONDS = 4  # each season on screen
TAGLINE = "Site to Seasons: from a street address, a sun-led planting plan, rendered through the year."


def _e(v) -> str:
    return html.escape("" if v is None else str(v), quote=True)


def site_count(index: dict) -> int:
    """The sites the ranking shows: totals.sites, else its rows ."""
    n = (index.get("totals") or {}).get("sites")
    return len(index.get("sites") or []) if n is None else n


def hero_frames(sites_dir: Path, index: dict, ext: str = "png") -> tuple[str, list[tuple[str, str, str]]]:
    """(title, [(src, season label, date)]) for the first site with all four year-10 renders."""
    dirs = [HERO_SITE] + [s.get("dir") for s in index.get("sites") or [] if s.get("dir")]
    titles = {s.get("dir"): s.get("title") for s in index.get("sites") or []}
    for d in dirs:
        frames = [(f"{d}/render/render_{k}_y10.{ext}", label, date) for k, label, date in SEASONS]
        if all((sites_dir / f).is_file() for f, _, _ in frames):
            return titles.get(d) or "", frames
    return "", []


def page(index: dict, nav: list[dict], sites_dir: Path, ext: str = "png") -> str:
    from s2s import pages

    t = index.get("totals") or {}
    title, frames = hero_frames(sites_dir, index, ext)
    hrefs = {p["key"]: p["href"] for p in nav}
    n = len(frames) or 1
    cycle = SECONDS * n
    layers = "".join(
        f'<figure class="f" style="animation-delay:{i * SECONDS - cycle}s"><img src="{_e(src)}" alt="">'
        f'<figcaption>{_e(title)} · {_e(label)}, {_e(date)} · year 10</figcaption></figure>'
        for i, (src, label, date) in enumerate(frames))
    buttons = [f'<a class="b primary" href="{_e(hrefs.get("ranking", "ranking/index.html"))}">Explore the sites</a>',
               (f'<a class="b" href="{_e(hrefs["view3d"])}">3D demo</a>' if "view3d" in hrefs else "")]
    n, c = site_count(index), t.get("cities", 0)
    cloud = f'{n} real parcel{"" if n == 1 else "s"} in {c} {"city" if c == 1 else "cities"}.'
    return f"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Site to Seasons</title>
<link rel="stylesheet" href="theme.css">
<script src="theme.js"></script>
<style>
body.home {{ margin: 0; min-height: 100vh; display: flex; flex-direction: column; background: var(--s2s-bg); color: var(--s2s-ink);
  font: var(--s2s-size-m)/1.5 var(--s2s-font); overflow: hidden; }}
.hero {{ position: relative; flex: 1; min-height: calc(100vh - var(--s2s-bar-h)); }}
.hero .f {{ position: absolute; inset: 0; margin: 0; opacity: 0;
  animation: show {cycle}s linear infinite; }}
.hero .f img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
.hero .f figcaption {{ position: absolute; right: 24px; bottom: 18px; font-size: var(--s2s-size-s); color: #fff;
  background: rgba(0, 0, 0, .45); padding: 4px 12px; border-radius: 999px; }}
@keyframes show {{ 0% {{ opacity: 0; }} {100 * 0.6 / cycle:.2f}% {{ opacity: 1; }} {100 * SECONDS / cycle:.2f}% {{ opacity: 1; }}
  {100 * (SECONDS + 0.6) / cycle:.2f}% {{ opacity: 0; }} 100% {{ opacity: 0; }} }}
.hero::after {{ content: ""; position: absolute; inset: 0;
  background: linear-gradient(90deg, rgba(8, 11, 16, .88) 0%, rgba(8, 11, 16, .55) 45%, rgba(8, 11, 16, 0) 75%); }}
.copy {{ position: absolute; z-index: 2; left: 6vw; top: 50%; transform: translateY(-50%); max-width: 40em; color: #fff; }}
.copy h1 {{ font-size: clamp(36px, 4.6vw, 64px); line-height: 1.08; margin: 0 0 18px; letter-spacing: -0.02em; }}
.copy h1 span {{ display: block; color: #ffd36a; }}
.copy p {{ font-size: clamp(17px, 1.4vw, 22px); color: rgba(255, 255, 255, .82); margin: 0 0 28px; }}
.b {{ display: inline-block; margin: 0 10px 10px 0; padding: 14px 26px; border-radius: 999px; text-decoration: none;
  font-weight: 650; font-size: var(--s2s-size-l); color: #fff; border: 1px solid rgba(255, 255, 255, .35);
  background: rgba(255, 255, 255, .06); transition: transform .2s, background .2s; }}
.b.primary {{ background: #f0b84a; color: #16130b; border-color: #f0b84a; box-shadow: 0 0 30px rgba(240, 184, 74, .35); }}
.b:hover, .b:focus-visible {{ transform: translateY(-2px); outline: none; }}
@media (prefers-reduced-motion: reduce) {{
  .hero .f {{ animation: none; }}
  .hero .f:nth-child(2) {{ opacity: 1; }}
}}
</style>
</head>
<body class="home s2s-scheme">
{pages.nav_html(nav, "home")}
<main class="hero">
{layers}
<div class="copy">
<h1>Site to Seasons<span>from a street address, a sun-led planting plan, rendered through the year.</span></h1>
<p>{_e(cloud)}</p>
<p class="actions">{"".join(buttons)}</p>
</div>
</main>
</body>
</html>
"""


def write(sites_dir: str | Path, index: dict, nav: list[dict], ext: str = "png") -> Path:
    sites_dir = Path(sites_dir)
    out = sites_dir / "index.html"
    out.write_text(page(index, nav, sites_dir, ext))
    return out
