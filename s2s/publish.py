"""Turn finished sites into a small static website, for GitHub Pages or any web host.

    python -m s2s.publish --sites output/sites --out _site --zip
    python -m s2s.publish --city seattle      # one city only

Reads the sites s2s.batch made and writes a separate folder; the input is never
changed. Only sites whose address is in ``batch/sites.txt`` are included, and
only the files and fields a page needs are copied (an allowlist), so records of
how a site was computed stay behind. Renders become JPEGs. The address bar is
left out, because it needs s2s.serve.

The result is checked before it is kept: a text file with a local path, an
email address or a long machine identifier stops the build.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VIEWER_KEYS = ("site", "seasons", "years", "months", "parcel", "plan", "sunHours", "parcelSun", "garden")
SITE_KEYS = ("name", "address", "pin", "title", "place", "street", "named")
RECORD_KEYS = ("address", "city", "cityName", "note", "status", "name", "neighbourhood", "title", "place", "matched",
               "pin", "style", "areaM2", "plantableM2", "lat", "lon", "parcelSun", "verdict", "garden", "gardenNote",
               "blankRenders", "check", "nearWall", "lot", "dir", "viewer", "annualPng")
TEXT = {".json", ".geojson", ".html", ".js", ".css", ".txt", ".md"}
LEAK = re.compile(r"/home/|/Users/|/local/|[A-Z]:\\\\|\b[a-z]+-[0-9a-f]{16,}|arn:[a-z-]+:|(?<![\d.])\d{12}(?![\d.])"
                  r"|[\w.+-]+@[\w-]+\.[a-z]{2,}", re.I)
WIDTH = 1600
QUALITY = 82
MAX_BYTES = 900 * 1024 * 1024  # GitHub Pages allows 1 GB


class PublishError(RuntimeError):
    pass


def _jpeg(src: Path, dst: Path) -> None:
    from PIL import Image

    img = Image.open(src).convert("RGB")
    if img.width > WIDTH:
        img = img.resize((WIDTH, round(img.height * WIDTH / img.width)), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, "JPEG", quality=QUALITY, progressive=True)


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def _frames(src: Path, dst: Path, folder: str, stem: str, listed: dict | None) -> dict:
    """The frames of ``folder`` that exist, as JPEGs: {season: {years: path or None}}."""
    out: dict = {}
    for season, years in (listed or {}).items():
        out[season] = {}
        for y, rel in years.items():
            f = src / folder / f"{stem}_{season}_y{y}.png"
            if rel and f.is_file():
                _jpeg(f, dst / folder / f"{f.stem}.jpg")
                out[season][y] = f"{folder}/{f.stem}.jpg"
            else:
                out[season][y] = None
    return out


def publish_site(src: Path, dst: Path, nav: list[dict]) -> None:
    from s2s import viewer

    old = json.loads((src / "viewer.json").read_text())
    doc = {k: old.get(k) for k in VIEWER_KEYS}
    doc["site"] = {k: v for k, v in (old.get("site") or {}).items() if k in SITE_KEYS}
    doc["site"]["back"] = "../../ranking/index.html"
    doc["renders"] = _frames(src, dst, "render", "render", old.get("renders"))
    doc["stylized"] = _frames(src, dst, "stylize", "stylized", old.get("stylized"))
    doc.update(nav=nav, scrub=None, view3d=None, video=None)
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("parcel.geojson", "plan.geojson"):
        if (src / name).is_file():
            _copy(src / name, dst / name)
    if not (dst / "plan.geojson").is_file():
        doc["plan"] = None
    for f in [*src.glob("sun_hours/*.png"), *src.glob("sun_hours/sun_hours.json"), *src.glob("scrub/shade_m*.png"),
              *src.glob("scrub/scrub.json")]:
        _copy(f, dst / f.relative_to(src))
    if (src / "scrub" / "scrub.json").is_file():
        doc["scrub"] = "scrub/scrub.json"
    if old.get("view3d") and (src / "3d" / "view3d.json").is_file():
        for f in (src / "3d").rglob("*"):
            if f.is_file() and f.suffix in (".json", ".glb", ".bin", ".png", ".jpg"):
                _copy(f, dst / f.relative_to(src))
        doc["view3d"] = "3d/view3d.json"
    for rel in viewer.PAGE_FILES:
        _copy(viewer.VIEWER_DIR / rel, dst / rel)
    page = (dst / "index.html").read_text().replace(f'src="{viewer.DECK_JS}"', f'src="../../{viewer.DECK_JS}"')
    title = html.escape(str(doc["site"].get("title") or doc["site"].get("name") or "Site"))
    page = re.sub(r"<title>.*?</title>", lambda _: f"<title>{title} · Site to Seasons</title>", page, count=1)
    (dst / "index.html").write_text(page)
    (dst / "viewer.json").write_text(json.dumps(doc) + "\n")


def leaks(out: Path) -> list[str]:
    """``file: text`` for anything that looks like a local path, an email or a machine ID."""
    found = []
    for f in sorted(out.rglob("*")):
        if f.is_file() and f.suffix in TEXT and "vendor" not in f.relative_to(out).parts:
            m = LEAK.search(f.read_text(errors="replace"))
            if m:
                found.append(f"{f.relative_to(out)}: {m.group(0)[:40]}")
    return found


def publish(sites_dir: str | Path, out: str | Path, sites_file: str | Path | None = None, log=print,
            city: str | None = None) -> list[str]:
    """Write the website to ``out`` and return the folders of the sites in it.
    ``city`` keeps one city only."""
    from s2s import batch, ranking

    sites_dir, out = Path(sites_dir), Path(out)
    index = sites_dir / "index.json"
    if not index.is_file():
        raise PublishError(f"{index} not found; point --sites at the folder s2s.batch wrote (output/sites)")
    if out.resolve() == sites_dir.resolve() or sites_dir.resolve().is_relative_to(out.resolve()):
        raise PublishError("--out must be a different folder from --sites")
    if out.exists():
        if any(out.iterdir()) and not (out / ".nojekyll").is_file():
            raise PublishError(f"{out} has files this command did not make; choose an empty folder")
        shutil.rmtree(out)
    lines = {s.id: s for s in batch.read_sites(sites_file or batch.SITES_FILE)}
    doc = json.loads(index.read_text())
    keep = []
    for r in doc.get("sites") or []:
        line = lines.get(f"{r.get('city')}|{r.get('address')}")
        rel = f"{r.get('city')}/{r.get('pin')}"
        if city and r.get("city") != city:
            continue
        if line is None:
            log(f"skip {rel}: not in the site list")
        elif not re.fullmatch(r"[a-z]+/[0-9]+", rel) or not (sites_dir / rel / "viewer.json").is_file():
            log(f"skip {rel}: no finished page")
        else:
            rec = {k: r.get(k) for k in RECORD_KEYS if k in r}
            rec.update(note=line.note, name=line.name, neighbourhood=line.neighbourhood, dir=rel)
            run = r.get("run") or r.get("job") or {}
            rec["run"] = {"state": run.get("state"), "tasks": dict(run.get("tasks") or {}), "seconds": 0, "problems": 0}
            keep.append(rec)
    if not keep:
        raise PublishError("no site in the index is in the site list")
    out.mkdir(parents=True)
    (out / ".nojekyll").write_text("")
    for i, r in enumerate(keep, 1):
        r["rank"] = i if r.get("parcelSun") else None
        nav = [{"key": "ranking", "label": "Ranking", "href": "../../ranking/index.html", "current": False}]
        publish_site(sites_dir / r["dir"], out / r["dir"], nav)
        jpg = out / r["dir"] / "render" / "render_summer_y10.jpg"
        r["summerY10"] = f"{r['dir']}/render/{jpg.name}" if jpg.is_file() and r.get("garden", True) else None
        if r.get("annualPng") and not (out / r["annualPng"]).is_file():
            r["annualPng"] = None
        log(f"added {r.get('title') or r['dir']}")
    names = list(dict.fromkeys(r["cityName"] for r in keep))
    idx = {"version": 1, "sites": keep, "dropped": [],
           "totals": {"sites": len(keep), "cities": len(names), "cityNames": names}}
    (out / "pages.json").write_text(json.dumps({"version": 1, "pages": [
        {"key": "ranking", "label": "Ranking", "href": "ranking/index.html"}]}) + "\n")
    ranking.write_page(idx, out, address_bar=False, frame_ext="jpg")
    bad = leaks(out)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    if bad or size > MAX_BYTES:
        shutil.rmtree(out)
        raise PublishError("not kept: " + ("; ".join(bad[:5]) if bad else f"{size / 1e6:.0f} MB is too large"))
    log(f"{len(keep)} sites, {size / 1e6:.1f} MB in {out}")
    return [r["dir"] for r in keep]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Turn finished sites into a small static website.")
    ap.add_argument("--sites", type=Path, default=REPO / "output" / "sites", help="the folder s2s.batch wrote")
    ap.add_argument("--out", type=Path, default=REPO / "_site")
    ap.add_argument("--city", choices=("seattle", "austin", "vancouver"), default=None, help="only this city")
    ap.add_argument("--zip", action="store_true", help="also write <out>.zip")
    a = ap.parse_args(argv)
    try:
        publish(a.sites, a.out, city=a.city)
    except PublishError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if a.zip:
        print(shutil.make_archive(str(a.out), "zip", a.out))
    print(f"preview it with: python -m http.server --bind 127.0.0.1 -d {a.out} 8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
