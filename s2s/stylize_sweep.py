"""Sweep the stylize settings and measure how well each keeps the render's layout.

    python -m s2s.stylize_sweep run --sweep-dir build/stylize/sweep       # CUDA GPU
    python -m s2s.stylize_sweep report --sweep-dir build/stylize/sweep

The sweep is img2img strength 0.6 / 0.7 / 0.8 x ControlNet canny scale 0.3 /
0.5, with the depth scale held at 0.6, on three frames. Each frame keeps one
fixed seed across the settings.

``<sweep-dir>/<site>/render/`` holds the Blender render and depth pass and
``<sweep-dir>/<site>/plan.geojson`` the plan. ``run`` writes the images into
``<sweep-dir>/<site>/out/``.

``report`` measures each image's edge survival, the share of the render's
canny edges with a stylized edge within 3 px (and the reverse share, the
precision), writes ``metrics.json`` and one grid page per frame,
``grid_<site>_<season>_y<years>.png``: the Blender frame on top, then rows
of strength and columns of canny scale, and ``grids.json`` listing them.

Read the two numbers together. Survival alone cannot tell an invented scene
from a faithful one: at strength 0.7 a street became a beach, and survival
stayed at 84-88% because the shoreline followed the street's edge. Precision
falls as the model invents detail.

numpy is the only import at the top; PIL and scikit-image are imported by
``report``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from s2s import stylize

REPO = Path(__file__).resolve().parents[1]

STRENGTHS = (0.6, 0.7, 0.8)
CANNY_SCALES = (0.3, 0.5)
DEPTH_SCALE = stylize.Settings().depth_scale
SETTINGS = tuple(stylize.Settings(s, c, DEPTH_SCALE) for s in STRENGTHS for c in CANNY_SCALES)

EDGE_TOL_PX = 3
MIN_SURVIVAL = 0.85  # the layout holds above about this share of the render's edges


@dataclass(frozen=True)
class Frame:
    site: str  # the directory under the sweep dir
    pin: str
    season: str
    years: int


FRAMES = (
    Frame("spheres", "0660000220", "summer", 10),
    Frame("spheres", "0660000220", "winter", 10),
    Frame("austin", "0219160515", "summer", 10),
)


GRIDS_JSON = "grids.json"  # the grids report() made


def grid_name(f: Frame) -> str:
    return f"grid_{f.site}_{f.season}_y{f.years}.png"


def label(f: Frame) -> str:
    return f"{f.site}-{f.pin}-{f.season}-y{f.years}"


# --- edge survival -------------------------------------------------------------

def _disc(tol: int) -> list[tuple[int, int]]:
    return [(dy, dx) for dy in range(-tol, tol + 1) for dx in range(-tol, tol + 1) if dy * dy + dx * dx <= tol * tol]


def dilate(mask: np.ndarray, tol: int = EDGE_TOL_PX) -> np.ndarray:
    """Every pixel within ``tol`` px (a disc) of a True pixel."""
    h, w = mask.shape
    pad = np.pad(mask, tol)
    out = np.zeros_like(mask)
    for dy, dx in _disc(tol):
        out |= pad[tol + dy:tol + dy + h, tol + dx:tol + dx + w]
    return out


def edge_survival(render_edges: np.ndarray, styl_edges: np.ndarray, tol: int = EDGE_TOL_PX) -> dict:
    """``survival``: the share of the render's edge pixels with a stylized
    edge within ``tol`` px; ``precision``: the share of the stylized image's
    edge pixels with a render edge within ``tol`` px (The stylize step's measure)."""
    r, s = np.asarray(render_edges, bool), np.asarray(styl_edges, bool)
    if r.shape != s.shape:
        raise ValueError(f"edge maps differ in shape: {r.shape} vs {s.shape}")
    if not r.any():
        raise ValueError("the render has no edges to keep")
    survival = float((r & dilate(s, tol)).sum() / r.sum())
    precision = float((s & dilate(r, tol)).sum() / s.sum()) if s.any() else 0.0
    return {"survival": survival, "precision": precision}


def freest_holding(rows: list[dict], min_survival: float = MIN_SURVIVAL) -> str | None:
    """Of the settings whose layout holds (survival at least ``min_survival``
    and no moved plant), the one that frees the model most: the highest
    strength, then the lowest canny scale. None when none holds."""
    ok = [stylize.Settings.from_tag(r["setting"]) for r in rows
          if r["survival"] >= min_survival and not r.get("moved_plants")]
    if not ok:
        return None
    return max(ok, key=lambda s: (s.strength, -s.canny_scale)).tag


# --- report --------------------------------------------------------------------

def _edges(image) -> np.ndarray:
    return np.asarray(stylize._canny(image).convert("L")) > 127


def measure(sweep_dir: Path) -> list[dict]:
    from PIL import Image

    rows = []
    for f in FRAMES:
        render = Image.open(sweep_dir / f.site / "render" / stylize.render_name(f.season, f.years)).convert("RGB")
        r_edges = _edges(render.resize(stylize.SIZE, Image.LANCZOS))
        for s in SETTINGS:
            out = sweep_dir / f.site / "out" / stylize.output_name(f.season, f.years, s)
            meta = json.loads(out.with_suffix(".json").read_text())
            m = edge_survival(r_edges, _edges(Image.open(out).convert("RGB")))
            rows.append({"frame": label(f), "setting": s.tag, "strength": s.strength, "canny_scale": s.canny_scale,
                         "depth_scale": s.depth_scale, "seed": meta["seed"], "generate_s": meta["generate_s"],
                         "load_s": meta["load_s"], "peak_vram_gb": meta.get("peak_vram_gb"),
                         "survival": round(m["survival"], 4), "precision": round(m["precision"], 4)})
    return rows


def _font(size: int):
    from PIL import ImageFont

    for name in ("DejaVuSans.ttf", "DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def grid_page(sweep_dir: Path, f: Frame, rows: list[dict], cell=(672, 384)):
    """The Blender render on top; then strength rows by canny-scale columns."""
    from PIL import Image, ImageDraw

    cw, ch = cell
    margin, head, left = 8, 34, 120
    page = Image.new("RGB", (left + 2 * (cw + margin), head + 4 * (ch + head)), "white")
    d = ImageDraw.Draw(page)
    font, big = _font(18), _font(22)
    d.text((margin, 6), f"{label(f)}   seed {rows[0]['seed']}   depth scale {DEPTH_SCALE}", fill="black", font=big)

    def paste(img, col, row, caption):
        x, y = left + col * (cw + margin), head + row * (ch + head)
        img = img.convert("RGB")
        img.thumbnail((cw, ch), Image.LANCZOS)
        page.paste(img, (x, y + head - 6))
        d.text((x, y + 4), caption, fill="black", font=font)

    paste(Image.open(sweep_dir / f.site / "render" / stylize.render_name(f.season, f.years)), 0, 0, "Blender render")
    by_tag = {r["setting"]: r for r in rows}
    for i, strength in enumerate(STRENGTHS):
        d.text((margin, head + (i + 1) * (ch + head) + ch // 2), f"strength\n{strength:.1f}", fill="black", font=big)
        for j, canny in enumerate(CANNY_SCALES):
            s = stylize.Settings(strength, canny, DEPTH_SCALE)
            r = by_tag[s.tag]
            out = sweep_dir / f.site / "out" / stylize.output_name(f.season, f.years, s)
            paste(Image.open(out), j, i + 1,
                  f"canny {canny:.1f}   edges kept {r['survival']:.0%}   on render edges {r['precision']:.0%}")
    return page


def report(sweep_dir: Path) -> list[dict]:
    rows = measure(sweep_dir)
    (sweep_dir / "metrics.json").write_text(json.dumps(rows, indent=2) + "\n")
    for f in FRAMES:
        page = grid_page(sweep_dir, f, [r for r in rows if r["frame"] == label(f)])
        page.save(sweep_dir / grid_name(f))
        print(f"s2s sweep: {grid_name(f)}", flush=True)
    (sweep_dir / GRIDS_JSON).write_text(json.dumps({"grids": [grid_name(f) for f in FRAMES]}) + "\n")
    for r in rows:
        print(f"{r['frame']:34} {r['setting']}  kept {r['survival']:.1%}  precision {r['precision']:.1%}  "
              f"gen {r['generate_s']:.1f} s", flush=True)
    return rows


# --- run -----------------------------------------------------------------------

def run_commands(sweep_dir: Path, cache: Path) -> list[list[str]]:
    """One s2s.stylize command per frame and setting."""
    cmds = []
    for f in FRAMES:
        site = sweep_dir / f.site
        for s in SETTINGS:
            cmds.append([sys.executable, "-m", "s2s.stylize", "run", "--render-dir", str(site / "render"),
                         "--plan", str(site / "plan.geojson"), "--season", f.season, "--years", str(f.years),
                         "--out-dir", str(site / "out"), "--cache", str(cache), "--strength", str(s.strength),
                         "--canny-scale", str(s.canny_scale), "--depth-scale", str(s.depth_scale), "--tag-setting"])
    return cmds


def run(sweep_dir: Path, cache: Path) -> None:
    import subprocess

    stylize.fetch(cache)
    for cmd in run_commands(sweep_dir, cache):
        subprocess.run(cmd, check=True, cwd=REPO)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m s2s.stylize_sweep", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--sweep-dir", type=Path, default=REPO / "build" / "stylize" / "sweep")
    sub.choices["run"].add_argument("--cache", type=Path, default=Path("~/.cache/s2s-models"), help="the model cache")
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.cmd == "run":
        run(a.sweep_dir.resolve(), a.cache.expanduser())
    else:
        report(a.sweep_dir.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
