"""Sand3D plant and rock models: the mapping, the cache, the fetch.

    python -m s2s.sand3d fetch [--cache DIR]     # network, once: the pinned OpenUSD files
    python -m s2s.sand3d bake [--cache DIR]      # Blender 4.2, once: scripts/bake_sand3d.py
    python -m s2s.sand3d status [--cache DIR]
    python -m s2s.sand3d gallery [--cache DIR] [--out build/sand3d/gallery] [--only KEY ...] [--no-sources]

``plants/sand3d.yaml`` names one revision of the Sand3D Nature dataset
(Sandflow/sand3d-nature, CC BY 4.0), the OpenUSD files used (asset id, path,
the dataset's program and file sha256, triangle count and the bake's
triangle budget), which assets draw which example species, and which assets
the rock elements use. ``fetch`` downloads each file not yet in the cache,
checks its sha256 before an atomic move into place, and never writes inside
the repository: the cache is ``$S2S_SAND3D_CACHE`` or ``~/.cache/s2s``.
``bake`` turns each file into ``<cache>/s2s-sand3d/baked/<key>.blend`` with
Blender's own USD importer (the sand3d library needs Blender 4.3 or later;
this project uses 4.2 LTS).

scene.py asks ``Library.asset_for(species, variant, cache)``: a species with
no asset, or whose baked file is missing, keeps today's form, so an offline
build with no cache draws exactly what it drew before. This module and
``scripts/fetch_data.py``, ``s2s.lookup`` and ``s2s.footprints`` are the only
code that touches the network. Standard library only: scene.py imports it in
Blender's Python.

``gallery`` renders every baked model alone on a neutral ground
(scripts/sand3d_gallery.py, Blender, local) from eye level and from a
three-quarter view above, at the size the planting draws it, with a 1 m
scale bar and a label (species -> asset, triangles before -> after the
bake, MB), downloads each asset's own Sand3D render (the dataset's
``render`` column at the pinned revision, through the Hugging Face dataset
viewer; else its ``cycles_path`` WebP) into the cache, and writes
``index.html``, a contact sheet with the source render beside the baked
views. The output directory is under build/ (git-ignored).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAPPING = REPO / "plants" / "sand3d.yaml"
BASE_URL = "https://huggingface.co/datasets/Sandflow/sand3d-nature/resolve"
CACHE_SUBDIR = "s2s-sand3d"
CACHE_ENV = "S2S_SAND3D_CACHE"
KINDS = ("plant", "rock")


class Sand3DError(ValueError):
    """plants/sand3d.yaml is malformed, or a download does not match."""


@dataclass(frozen=True)
class Asset:
    key: str
    asset_id: str
    subject: str
    style: str
    kind: str
    usda_path: str
    usda_sha256: str
    program_sha256: str
    usda_bytes: int
    triangles: int
    max_triangles: int
    licence: str
    revision: str

    @property
    def url(self) -> str:
        return f"{BASE_URL}/{self.revision}/{self.usda_path}"


@dataclass(frozen=True)
class Library:
    dataset: str
    revision: str
    licence: str
    attribution: str
    assets: dict  # key -> Asset
    species: dict  # species label -> (asset key, ...), one per form variant, cycled
    rocks: dict  # rock element -> (asset key, ...)
    stand_in: dict  # species label -> why that asset stands in
    # Style -> {"broadleaf": (species, ...), "conifer": (species, ...)}, the
    # species that draw the LiDAR neighbours' trees (cycled); a style with none keeps 2f's rule
    neighbours: dict = None

    def neighbour_species(self, style: str, conifer: bool, index: int) -> str | None:
        """The species label drawing the ``index``-th neighbour tree of ``style``, or None."""
        kinds = (self.neighbours or {}).get(style or "")
        sp = (kinds or {}).get("conifer" if conifer else "broadleaf")
        return sp[index % len(sp)] if sp else None

    def asset_for(self, species: str, variant: int, cache: str | Path | None = None) -> str | None:
        """The asset that draws ``species`` for form ``variant``, or None when
        it has none or the baked file is not in the cache."""
        keys = self.species.get(species or "")
        if not keys:
            return None
        key = keys[variant % len(keys)]
        return key if baked_path(cache_dir() if cache is None else cache, key).is_file() else None

    def rock_for(self, rock: str, index: int, cache: str | Path | None = None) -> str | None:
        keys = self.rocks.get(rock or "")
        if not keys:
            return None
        key = keys[index % len(keys)]
        return key if baked_path(cache_dir() if cache is None else cache, key).is_file() else None


def _str(d: dict, k: str, where: str) -> str:
    v = d.get(k)
    if not isinstance(v, str) or not v:
        raise Sand3DError(f"{where}: missing {k!r}")
    return v


def _int(d: dict, k: str, where: str) -> int:
    v = d.get(k)
    if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
        raise Sand3DError(f"{where}.{k}: a positive integer, got {v!r}")
    return v


def _sha(d: dict, k: str, where: str) -> str:
    v = _str(d, k, where)
    if len(v) != 64 or any(c not in "0123456789abcdef" for c in v):
        raise Sand3DError(f"{where}.{k}: a sha256 hex digest, got {v!r}")
    return v


def parse(doc: dict, where: str = "sand3d.yaml") -> Library:
    if not isinstance(doc, dict) or doc.get("version") != 1:
        raise Sand3DError(f"{where}: version 1 expected")
    revision = _str(doc, "revision", where)
    assets = {}
    for key, a in (doc.get("assets") or {}).items():
        aw = f"{where}.assets.{key}"
        if not isinstance(a, dict):
            raise Sand3DError(f"{aw}: a mapping")
        kind = _str(a, "kind", aw)
        if kind not in KINDS:
            raise Sand3DError(f"{aw}.kind: one of {KINDS}")
        assets[str(key)] = Asset(str(key), _str(a, "asset_id", aw), _str(a, "subject", aw), _str(a, "style", aw), kind,
                                 _str(a, "usda_path", aw), _sha(a, "usda_sha256", aw), _sha(a, "program_sha256", aw),
                                 _int(a, "usda_bytes", aw), _int(a, "triangles", aw), _int(a, "max_triangles", aw),
                                 _str(a, "licence", aw), revision)
    if not assets:
        raise Sand3DError(f"{where}: no assets")

    def keyed(section: str, kind: str) -> dict:
        out = {}
        for name, keys in (doc.get(section) or {}).items():
            if not isinstance(keys, list) or not keys:
                raise Sand3DError(f"{where}.{section}.{name}: a non-empty list of asset keys")
            bad = [k for k in keys if k not in assets or assets[k].kind != kind]
            if bad:
                raise Sand3DError(f"{where}.{section}.{name}: not {kind} assets: {bad}")
            out[str(name)] = tuple(keys)
        return out

    species = keyed("species", "plant")
    neighbours = {}
    for style, kinds in (doc.get("neighbours") or {}).items():
        nw = f"{where}.neighbours.{style}"
        if not isinstance(kinds, dict) or not kinds or set(kinds) - {"broadleaf", "conifer"}:
            raise Sand3DError(f"{nw}: a mapping of broadleaf and/or conifer to species lists")
        for kind, labels in kinds.items():
            if not isinstance(labels, list) or not labels or any(sp not in species for sp in labels):
                raise Sand3DError(f"{nw}.{kind}: a non-empty list of species named under species")
        neighbours[str(style)] = {k: tuple(v) for k, v in kinds.items()}
    return Library(_str(doc, "dataset", where), revision, _str(doc, "licence", where), _str(doc, "attribution", where),
                   assets, species, keyed("rocks", "rock"),
                   {str(k): str(v) for k, v in (doc.get("stand_in") or {}).items()}, neighbours)


_LOADED: dict = {}


def load(path: str | Path = MAPPING) -> Library:
    from s2s.plants import parse_yaml_subset

    p = Path(path).resolve()
    if p not in _LOADED:
        _LOADED[p] = parse(parse_yaml_subset(p.read_text()), p.name)
    return _LOADED[p]


# --- the cache ---------------------------------------------------------------------

def cache_dir() -> Path:
    """``$S2S_SAND3D_CACHE``, else ``~/.cache/s2s``: never inside the repository."""
    env = os.environ.get(CACHE_ENV)
    return Path(env) if env else Path.home() / ".cache" / "s2s"


def usda_path(cache: str | Path, key: str) -> Path:
    return Path(cache) / CACHE_SUBDIR / "usda" / f"{key}.usda"


def baked_path(cache: str | Path, key: str) -> Path:
    return Path(cache) / CACHE_SUBDIR / "baked" / f"{key}.blend"


def _open_url(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "s2s-sand3d"}), timeout=180)


def fetch(cache: str | Path | None = None, lib: Library | None = None) -> list[str]:
    """Download every asset's OpenUSD file not yet in the cache, checking its
    sha256 before an atomic move into place. Returns the keys downloaded."""
    lib = lib or load()
    cache = cache_dir() if cache is None else Path(cache)
    got = []
    for key, a in sorted(lib.assets.items()):
        target = usda_path(cache, key)
        if target.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        fd, tmp = tempfile.mkstemp(prefix=target.name + ".partial.", dir=target.parent)
        try:
            digest, size = hashlib.sha256(), 0
            with os.fdopen(fd, "wb") as out, _open_url(a.url) as src:
                while chunk := src.read(1 << 22):
                    digest.update(chunk)
                    out.write(chunk)
                    size += len(chunk)
            if digest.hexdigest() != a.usda_sha256:
                raise Sand3DError(f"sha256 mismatch for {key} ({a.asset_id}): got {digest.hexdigest()}, want {a.usda_sha256}")
            os.chmod(tmp, 0o644)
            os.replace(tmp, target)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        print(f"s2s sand3d: {key}: {size / 1e6:.1f} MB downloaded and checked in {time.monotonic() - t0:.1f} s", flush=True)
        got.append(key)
    return got


def status(cache: str | Path | None = None, lib: Library | None = None) -> dict:
    lib = lib or load()
    cache = cache_dir() if cache is None else Path(cache)
    return {k: {"usda": usda_path(cache, k).is_file(), "baked": baked_path(cache, k).is_file()} for k in sorted(lib.assets)}


# --- the gallery -----------------------------------------------------------

GALLERY_OUT = REPO / "build" / "sand3d" / "gallery"
ROWS_URL = "https://datasets-server.huggingface.co/filter"
ROCK_SIZE_M = 1.0


def _short(species: str) -> str:
    return species.split("(")[-1].rstrip(")") if "(" in species else species


def gallery_specs(lib: Library | None = None, cache: str | Path | None = None) -> list[dict]:
    """One entry per asset: key, label, the species it draws, its display
    height and width in metres (the category's mature size scaled by the
    habit, as the planting draws it at maturity; rocks ROCK_SIZE_M), the
    triangles before and after the bake and the baked MB (report.json)."""
    import json

    from s2s import plants, styles

    lib = lib or load()
    cache = cache_dir() if cache is None else Path(cache)
    rep_path = baked_path(cache, "x").parent / "report.json"
    report = json.loads(rep_path.read_text()) if rep_path.is_file() else {}
    sizes = {}  # species -> (height, width)
    for name in styles.names():
        st = styles.load_style(name)
        cats = plants.load_categories(style=st)
        entries = [(p.category, p.habit, sp) for p in st.palette.values() for sp in p.species.values()]
        entries += [("canopy_tree", h, sp) for h, sp in st.canopy.trees]
        entries += [("understory_tree", h, sp) for h, sp in st.understory.trees]
        for cat, habit, sp in entries:
            c = cats[cat]
            try:
                hb = c.habit(habit)
            except Exception:  # noqa: BLE001 - a habit another style adds
                hb = c.habit(None)
            sizes.setdefault(sp, (c.mature_height_m * hb.height_scale, c.mature_spread_m * hb.spread_scale))
    neighbour = {sp for kinds in (lib.neighbours or {}).values() for v in kinds.values() for sp in v}
    out = []
    for key, a in sorted(lib.assets.items()):
        draws = [sp for sp, keys in lib.species.items() if key in keys]
        rocks = [r for r, keys in lib.rocks.items() if key in keys]
        if a.kind == "rock":
            h, w = ROCK_SIZE_M * 0.6, ROCK_SIZE_M
        else:
            known = [sizes[sp] for sp in draws if sp in sizes]
            if not known and any(sp in neighbour for sp in draws):
                known = [(18.0, 10.0)]  # a neighbour's tree: the LiDAR sizes it; a typical mature street tree
            h, w = known[0] if known else (1.0, 1.0)
        r = report.get(key, {})
        names = [_short(sp) for sp in draws] + [f"{x} rock" for x in rocks]
        label = (f"{', '.join(names) or key} -> {a.subject} ({a.style}) · {a.triangles:,} -> "
                 f"{r.get('triangles', 0):,} tris · {r.get('bytes', 0) / 1e6:.2f} MB")
        out.append({"key": key, "label": label, "species": draws, "rocks": rocks, "kind": a.kind,
                    "height_m": round(h, 2), "width_m": round(w, 2), "asset_id": a.asset_id,
                    "subject": a.subject, "style": a.style, "triangles_in": a.triangles,
                    "triangles": r.get("triangles"), "mb": round(r.get("bytes", 0) / 1e6, 2),
                    "baked": baked_path(cache, key).is_file()})
    return out


def source_render_path(cache: str | Path, key: str) -> Path | None:
    d = Path(cache) / CACHE_SUBDIR / "renders"
    for ext in ("png", "jpg", "webp"):
        if (d / f"{key}.{ext}").is_file():
            return d / f"{key}.{ext}"
    return None


def fetch_source_renders(cache: str | Path | None = None, lib: Library | None = None, keys=None,
                         rows=None, opener=None) -> dict:
    """Download each asset's Sand3D render into ``<cache>/s2s-sand3d/renders``
    (network). The ``render`` column comes through the dataset viewer, whose
    URL names the dataset revision: it must be the pinned one, else the
    pinned ``cycles_path`` WebP is used. Returns key -> {url, sha256, bytes}
    (the URL without its signed query)."""
    import json

    lib = lib or load()
    cache = cache_dir() if cache is None else Path(cache)
    opener = opener or _open_url
    d = Path(cache) / CACHE_SUBDIR / "renders"
    d.mkdir(parents=True, exist_ok=True)
    got = {}
    failed = {}
    for key in keys or sorted(lib.assets):
        if source_render_path(cache, key) is not None:
            continue
        for attempt in range(3):  # the dataset viewer answers 502 now and then
            try:
                got[key] = _fetch_source_render(lib, key, d, (rows or {}).get(key), opener)
                break
            except Sand3DError:
                raise
            except Exception as exc:  # noqa: BLE001 - urllib.error.HTTPError, URLError, timeouts
                failed[key] = f"{type(exc).__name__}: {exc}"
                time.sleep(2 * (attempt + 1) if rows is None else 0)
        else:
            continue
        failed.pop(key, None)
    if got:
        log = d / "sources.json"
        old = json.loads(log.read_text()) if log.is_file() else {}
        old.update(got)
        log.write_text(json.dumps(old, indent=1, sort_keys=True) + "\n")
    if failed:
        print(f"s2s sand3d: no source render for {sorted(failed)}: {next(iter(failed.values()))}", file=sys.stderr)
    return got


def _fetch_source_render(lib: Library, key: str, d: Path, row, opener) -> dict:
    import json
    import urllib.parse

    a = lib.assets[key]
    if row is None:
        for split in ("train", "validation"):
            q = urllib.parse.urlencode({"dataset": lib.dataset, "config": "default", "split": split,
                                        "where": f"\"asset_id\"='{a.asset_id}'", "offset": 0, "length": 1})
            with opener(f"{ROWS_URL}?{q}") as r:
                found = json.loads(r.read().decode()).get("rows") or []
            if found:
                row = found[0]["row"]
                break
    if row is None:
        raise Sand3DError(f"{key}: {a.asset_id} is not in {lib.dataset}")
    src = (row.get("render") or {}).get("src") or ""
    if f"/{lib.revision}/" in src:
        url, ext = src, "jpg" if ".jpg" in src.split("?")[0] else "png"
    else:
        url, ext = f"{BASE_URL}/{lib.revision}/{row['cycles_path']}", "webp"
    with opener(url) as r:
        data = r.read()
    out = d / f"{key}.{ext}"
    tmp = out.with_suffix(".partial")
    tmp.write_bytes(data)
    os.replace(tmp, out)
    return {"url": url.split("?")[0], "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def gallery_html(specs: list[dict], out: Path, cache: Path, lib: Library) -> str:
    """The contact sheet: per asset, its Sand3D render beside the two baked views."""
    from html import escape as e

    rows = []
    for sp in specs:
        src = source_render_path(cache, sp["key"])
        src_rel = f"source/{src.name}" if src else None
        cells = [f'<figure><img src="{e(src_rel)}" alt="Sand3D render"><figcaption>Sand3D render (source)'
                 f'</figcaption></figure>' if src_rel else '<figure class="none">no source render</figure>']
        for view, cap in (("eye", "baked, eye level"), ("above", "baked, three-quarter from above")):
            name = f"{sp['key']}_{view}.png"
            cells.append(f'<figure><img src="{e(name)}" alt="{e(cap)}"><figcaption>{e(cap)}</figcaption></figure>'
                         if (out / name).is_file() else f'<figure class="none">{e(cap)}: not rendered</figure>')
        rows.append(f'<section id="{e(sp["key"])}"><h2>{e(sp["label"])}</h2>'
                    f'<p class="meta">{e(sp["asset_id"])} · drawn {sp["height_m"]} m tall, {sp["width_m"]} m across'
                    f'</p><div class="row">{"".join(cells)}</div></section>')
    return ("<!doctype html><meta charset=utf-8><title>Sand3D models: source and baked</title><style>"
            "body{font:14px system-ui,sans-serif;margin:24px;background:#f4f4f1;color:#222}"
            "h2{font-size:15px;margin:18px 0 2px}.meta{color:#666;margin:0 0 6px;font-size:12px}"
            ".row{display:flex;gap:8px}figure{margin:0;background:#fff;padding:4px;border:1px solid #ddd}"
            "figure img{height:260px;display:block}figcaption{font-size:11px;color:#555}"
            ".none{width:200px;height:260px;color:#999;display:flex;align-items:center;justify-content:center}"
            "</style><h1>Sand3D models: source render and baked form</h1>"
            f"<p>{e(lib.attribution)}. Dataset {e(lib.dataset)} at revision {e(lib.revision)}. "
            "Each baked model stands alone on neutral ground under the same light, at the size the planting "
            "draws it at maturity; the black and white bar is 1 m.</p>" + "".join(rows))


def gallery(cache: str | Path | None = None, out: str | Path = GALLERY_OUT, blender: str = "blender",
            only=None, sources: bool = True) -> int:
    import json
    import shutil

    lib = load()
    cache = cache_dir() if cache is None else Path(cache)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    specs = [s for s in gallery_specs(lib, cache) if s["baked"] and (not only or s["key"] in only)]
    if sources:
        try:
            fetch_source_renders(cache, lib, [s["key"] for s in specs])
        except Exception as exc:  # noqa: BLE001 - the baked views still render
            print(f"s2s sand3d: source renders: {exc}", file=sys.stderr)
    (out / "source").mkdir(exist_ok=True)
    for s in specs:
        src = source_render_path(cache, s["key"])
        if src:
            shutil.copyfile(src, out / "source" / src.name)
    spec_file = out / "gallery.json"
    spec_file.write_text(json.dumps(specs, indent=1) + "\n")
    cmd = [blender, "-b", "--factory-startup", "-P", str(REPO / "scripts" / "sand3d_gallery.py"), "--",
           "--cache", str(cache), "--specs", str(spec_file), "--out", str(out)]
    rc = subprocess.run(cmd).returncode
    (out / "index.html").write_text(gallery_html(specs, out, cache, lib))
    print(f"s2s sand3d: gallery of {len(specs)} models -> {out / 'index.html'}", flush=True)
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch and bake the Sand3D models of plants/sand3d.yaml.")
    ap.add_argument("command", choices=("fetch", "bake", "status", "gallery"))
    ap.add_argument("--cache", type=Path, default=None, help=f"default ${CACHE_ENV} or ~/.cache/s2s")
    ap.add_argument("--blender", default="blender")
    ap.add_argument("--out", type=Path, default=GALLERY_OUT, help="gallery: the output directory (git-ignored build/)")
    ap.add_argument("--only", nargs="+", default=None, help="gallery: these asset keys only")
    ap.add_argument("--no-sources", action="store_true", help="gallery: do not download the Sand3D source renders")
    a = ap.parse_args(argv)
    cache = a.cache or cache_dir()
    if a.command == "fetch":
        fetch(cache)
    elif a.command == "gallery":
        return gallery(cache, a.out, a.blender, a.only, not a.no_sources)
    elif a.command == "bake":
        cmd = [a.blender, "-b", "--factory-startup", "-P", str(REPO / "scripts" / "bake_sand3d.py"), "--", "--cache", str(cache)]
        return subprocess.run(cmd).returncode
    for k, s in status(cache).items():
        print(f"{k:20} usda {'yes' if s['usda'] else 'no ':3} baked {'yes' if s['baked'] else 'no'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
