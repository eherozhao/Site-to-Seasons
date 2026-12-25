"""Stage the deck.gl viewer into output/ and serve it on 127.0.0.1.

    python -m s2s.viewer                     # stage into output/, print the serve command
    python -m s2s.viewer --address "..."     # the same for a fixed or looked-up (s2s.lookup) site
    python -m s2s.viewer --serve [--port N]  # stage, then serve output/ on 127.0.0.1
    python -m http.server --bind 127.0.0.1 -d output 8000   # the same, by hand

Staging copies viewer/ (index.html, app.js, lib.js, style.css and the
vendored deck.gl) into the output directory, so the page opens from output/
next to what the pipeline wrote, and adds two files the page reads:

* ``parcel.geojson``: the site's parcel polygon in WGS84 lon/lat (RFC 7946),
  reprojected from EPSG:2926 for the deck.gl outline.
* ``viewer.json``: the site, the seasons, growth years and months, and the
  relative path of every sun-hours and render file that exists
  (null where it does not, so the page never asks for a missing file), and
  ``parcelSun``: the parcel's answer to "Will it be too shady?" from the
  sun-hours GeoTIFFs (null until summarize has run).
* ``plan.geojson``: the plan's beds, plants
  and hardscape in lon/lat for the map, before any render exists.

``parcelSun`` counts only pixels whose centre is inside the parcel. It gives
the median annual hours, the median of the growing-season (Apr-Sep) mean, and
the parcel's shares of full sun (6 h or more of direct sun a day over the
growing season), part sun (3 to 6 h) and shade (under 3 h), the usual nursery
labels. The annual mean is not used for the classes: in Seattle no open
ground reaches 6 h a day averaged over the year, so every parcel would read
as shade.

The page reads ``sun_hours/sun_hours.json`` and its PNGs and
``render/render_<season>_y<years>.png``. It loads nothing from the network.

The server only ever binds 127.0.0.1; there is no option to change that.
"""

from __future__ import annotations

import argparse
import functools
import json
import shutil
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from s2s import site as sites
from s2s.plants import SEASONS

REPO = Path(__file__).resolve().parents[1]
VIEWER_DIR = REPO / "viewer"
DEFAULT_OUTPUT = REPO / "output"
HOST = "127.0.0.1"
DEFAULT_PORT = 8000

YEARS = (0, 3, 10)  # the render step's growth years (s2s.pipeline)
MONTHS = tuple(range(1, 13))
PAGE_FILES = ("index.html", "app.js", "lib.js", "style.css", "theme.css", "theme.js", "view3d.js", "view3d_lib.js",
              "view3d.css", "demo_lib.js", "compare.js", "compare.css")
SCRUB = "scrub/scrub.json"  # The sun scrubber's sprites (s2s.scrub.pack_shade)
VIEW3D = "3d/view3d.json"  # s2s.export3d stages it for the demo site only
VIDEO = "video/turntable.mp4"  # The optional turntable video
DECK_VERSION = "9.4.2"
DECK_JS = f"vendor/deck.gl-{DECK_VERSION}.min.js"
DECK_SHA256 = "976eff45d3ff8416003626ace677239e8998243e900a14f8faee64a5c43eb951"
VENDOR_FILES = (DECK_JS, "vendor/deck.gl-LICENSE", "vendor/README.md")


def render_path(season: str, years: int) -> str:
    return f"render/render_{season}_y{int(years)}.png"


def stylized_path(season: str, years: int) -> str:
    """The stylize step's image of a render: AI-stylized, an impression."""
    return f"stylize/stylized_{season}_y{int(years)}.png"


def parcel_lonlat(parcel: str | Path) -> dict:
    """The parcel GeoJSON reprojected to EPSG:4326 lon/lat, without a crs member."""
    from pyproj import Transformer

    src = json.loads(Path(parcel).read_text())
    crs = ((src.get("crs") or {}).get("properties") or {}).get("name", "EPSG:4326")
    t = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    def ring(coords: list) -> list:
        return [[round(v, 8) for v in t.transform(x, y)] for x, y, *_ in coords]

    def geom(g: dict) -> dict:
        if g["type"] == "Polygon":
            return {"type": "Polygon", "coordinates": [ring(r) for r in g["coordinates"]]}
        if g["type"] == "MultiPolygon":
            return {"type": "MultiPolygon", "coordinates": [[ring(r) for r in p] for p in g["coordinates"]]}
        raise ValueError(f"parcel geometry {g['type']} is not a polygon")

    return {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": f.get("properties") or {}, "geometry": geom(f["geometry"])}
            for f in src["features"]
        ],
    }


PLAN_PROPS = ("kind", "category", "habit", "name", "species", "sun_hours", "reason", "element")


def plant_sizes(category, habit=None) -> dict:
    """Height and spread in metres at each rendered growth year (The viewer's hover card)."""
    h = category.habit(habit) if habit else None
    hs, ss = (h.height_scale, h.spread_scale) if h else (1.0, 1.0)
    return {str(y): [round(category.height_m(y) * hs, 2), round(category.spread_m(y) * ss, 2)] for y in YEARS}


def plan_lonlat(plan: str | Path) -> dict:
    """The plan's plants, beds and hardscape in EPSG:4326 lon/lat for the map
   , with only ``PLAN_PROPS`` kept; a planting also gets its
    category's label and ``size`` at each growth year."""
    from pyproj import Transformer

    from s2s import plants

    src = json.loads(Path(plan).read_text())
    try:
        cats = plants.load_categories(style=src.get("style")) if src.get("style") else plants.load_categories()
    except Exception:  # noqa: BLE001 - an unknown style: no sizes, the rest of the card still shows
        cats = {}
    crs = ((src.get("crs") or {}).get("properties") or {}).get("name", "EPSG:4326")
    t = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    def pt(c):
        return [round(v, 8) for v in t.transform(c[0], c[1])]

    def geom(g: dict) -> dict:
        k, c = g["type"], g["coordinates"]
        if k == "Point":
            return {"type": k, "coordinates": pt(c)}
        if k in ("LineString", "MultiPoint"):
            return {"type": k, "coordinates": [pt(p) for p in c]}
        if k in ("Polygon", "MultiLineString"):
            return {"type": k, "coordinates": [[pt(p) for p in r] for r in c]}
        if k == "MultiPolygon":
            return {"type": k, "coordinates": [[[pt(p) for p in r] for r in poly] for poly in c]}
        raise ValueError(f"plan geometry {k} is not supported")

    feats = []
    for f in src.get("features") or []:
        props = {k: v for k, v in (f.get("properties") or {}).items() if k in PLAN_PROPS}
        cat = cats.get(props.get("category")) if props.get("kind") == "planting" else None
        if cat:
            props["categoryLabel"] = cat.label
            try:
                props["size"] = plant_sizes(cat, props.get("habit"))
            except ValueError:
                props["size"] = plant_sizes(cat)
        feats.append({"type": "Feature", "properties": props, "geometry": geom(f["geometry"])})
    return {"type": "FeatureCollection", "features": feats}


GROWING_MONTHS = (4, 5, 6, 7, 8, 9)
PART_SUN_H = 3  # hours of direct sun a day: below is shade
FULL_SUN_H = 6  # at or above is full sun


def parcel_sun(out: str | Path, parcel: str | Path) -> dict | None:
    """The parcel's sun summary from ``out/sun_hours/*.tif``, or None if they are missing."""
    import numpy as np
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom

    from s2s import summarize

    d = Path(out) / "sun_hours"
    names = [summarize.annual_name()] + [summarize.monthly_name(m) for m in GROWING_MONTHS]
    if not all((d / n).is_file() for n in names):
        return None
    src = json.loads(Path(parcel).read_text())
    crs = ((src.get("crs") or {}).get("properties") or {}).get("name", "EPSG:4326")
    bands = []
    for n in names:
        with rasterio.open(d / n) as r:
            band = r.read(1).astype("float64")
            if r.nodata is not None:
                band[band == r.nodata] = np.nan
            if not bands:
                geoms = [transform_geom(crs, r.crs, f["geometry"]) for f in src["features"]]
                inside = ~geometry_mask(geoms, band.shape, r.transform)
            bands.append(band)
    annual = bands[0][inside]
    growing = np.mean([b[inside] for b in bands[1:]], axis=0)
    ok = ~np.isnan(growing)
    annual, growing = annual[~np.isnan(annual)], growing[ok]
    if not growing.size:
        return None
    n = float(growing.size)
    return {
        "pixels": int(growing.size),
        "medianAnnual": round(float(np.median(annual)), 2) if annual.size else None,
        "medianGrowing": round(float(np.median(growing)), 2),
        "growingMonths": list(GROWING_MONTHS),
        "thresholds": {"partSun": PART_SUN_H, "fullSun": FULL_SUN_H},
        "shares": {
            "fullSun": float((growing >= FULL_SUN_H).sum()) / n,
            "partSun": float(((growing >= PART_SUN_H) & (growing < FULL_SUN_H)).sum()) / n,
            "shade": float((growing < PART_SUN_H).sum()) / n,
        },
    }


def _exists(out: Path, rel: str) -> str | None:
    return rel if (out / rel).is_file() else None


def site_entry(site: sites.Site, label: dict | None = None, back: str | None = None) -> dict:
    """viewer.json ``site``: the name, address and PIN; for a batch site also
    its title, place line and street (s2s.labels) and ``back``, the relative
    link to the ranking page (null for the single-site demo, which has none)."""
    entry = {"name": site.name, "address": site.address, "pin": site.pin}
    if label:
        entry.update(title=label["title"], place=label["place"], street=label["street"], named=label["named"])
        if label.get("pin"):
            entry["pin"] = label["pin"]
    entry["back"] = back
    return entry


def index(out: Path, site: sites.Site, parcel: str | Path | None = None, label: dict | None = None,
          back: str | None = None, garden: dict | None = None, sun: dict | None = None,
          plan: bool = False, nav: list[dict] | None = None) -> dict:
    """What the page can show from ``out``: viewer.json. ``garden``
    is {"designed": False, "note": ...} for a site with no ground to plant:
    its renders are left out and the page shows the note instead. ``sun`` is
    the parcel's sun when the sun-hours rasters are not there."""
    designed = not garden or garden.get("designed", True)
    measured = parcel_sun(out, parcel) if parcel else None
    return {
        "site": site_entry(site, label, back),
        "seasons": list(SEASONS),
        "years": list(YEARS),
        "months": list(MONTHS),
        "parcel": "parcel.geojson",
        "plan": "plan.geojson" if plan and designed else None,
        "sunHours": _exists(out, "sun_hours/sun_hours.json"),
        "renders": {s: {str(y): _exists(out, render_path(s, y)) if designed else None for y in YEARS}
                    for s in SEASONS},
        "stylized": {s: {str(y): _exists(out, stylized_path(s, y)) if designed else None for y in YEARS}
                     for s in SEASONS},
        "parcelSun": measured or sun,
        "garden": {"designed": bool(designed), "note": None if designed else garden.get("note")},
        "scrub": _exists(out, SCRUB),
        "view3d": _exists(out, VIEW3D) if designed else None,
        "video": _exists(out, VIDEO) if designed else None,
        "nav": nav or [],
    }


def stage(
    output_dir: str | Path = DEFAULT_OUTPUT,
    parcel: str | Path | None = None,
    site: sites.Site | None = None,
    viewer_dir: str | Path = VIEWER_DIR,
    label: dict | None = None,
    back: str | None = None,
    garden: dict | None = None,
    sun: dict | None = None,
    plan: str | Path | None = None,
    nav: list[dict] | None = None,
) -> Path:
    """Copy the page into ``output_dir`` and write parcel.geojson and viewer.json.
    ``label`` and ``back`` are given by s2s.batch only: the batch
    site's title and the "All sites" link to the ranking page. ``plan``
    is the site's plan.geojson, drawn on the map. ``nav`` (The page builder,
    s2s.pages.nav_items) is the bar of links to the other pages."""
    site = site or sites.default_site(root=REPO)
    parcel = Path(parcel) if parcel else REPO / site.parcel_path
    if not parcel.is_file():
        raise FileNotFoundError(f"parcel {parcel} not found; run scripts/fetch_data.py or pass --parcel")
    out, src = Path(output_dir), Path(viewer_dir)
    (out / "vendor").mkdir(parents=True, exist_ok=True)
    for rel in PAGE_FILES + VENDOR_FILES:
        shutil.copyfile(src / rel, out / rel)
    (out / "parcel.geojson").write_text(json.dumps(parcel_lonlat(parcel)) + "\n")
    from s2s import scrub

    if not scrub.pack_shade(out):
        shutil.rmtree(out / scrub.SCRUB_DIR, ignore_errors=True)
    has_plan = bool(plan) and Path(plan).is_file()
    if has_plan:
        (out / "plan.geojson").write_text(json.dumps(plan_lonlat(plan)) + "\n")
    (out / "viewer.json").write_text(
        json.dumps(index(out, site, parcel, label, back, garden, sun, has_plan, nav), indent=1) + "\n")
    return out / "index.html"


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:  # one line per request on stderr
        sys.stderr.write(f"{self.address_string()} {fmt % args}\n")


def make_server(output_dir: str | Path, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    """A static file server for ``output_dir`` on 127.0.0.1 only."""
    handler = functools.partial(_QuietHandler, directory=str(output_dir))
    return ThreadingHTTPServer((HOST, port), handler)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage the deck.gl viewer into output/, serve it on 127.0.0.1.")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="directory the pipeline wrote to")
    ap.add_argument("--address", default=None, help="site address or PIN (default: S2S_SITE, else the demo site)")
    ap.add_argument("--parcel", type=Path, default=None, help="parcel GeoJSON (default: the site's data/raw)")
    ap.add_argument("--serve", action="store_true", help="serve the output directory after staging")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    a = ap.parse_args(argv)
    try:
        site = sites.resolve(a.address, root=REPO) if a.address else None
        page = stage(a.output, parcel=a.parcel, site=site)
    except (FileNotFoundError, sites.UnsupportedAddress) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(page)
    url = f"http://{HOST}:{a.port}/"
    if not a.serve:
        print(f"serve with: python -m http.server --bind {HOST} -d {a.output} {a.port}   then open {url}")
        return 0
    server = make_server(a.output, a.port)
    print(f"serving {a.output} on {url} (Ctrl-C stops)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
