"""The prepare step: plan, footprints and site.blend for one site.

    python -m s2s.prepare --terrain T --site S --city seattle --out O
                          [--year 2026] [--blender blender] [--sand3d-cache D] [--no-scene] [--no-fetch]

``S`` holds the site's ``parcel.geojson`` and, optionally, ``site.json``,
``plan.geojson`` (+ ``plan_design.md``), ``buildings.geojson``,
``streets.geojson`` and ``context.json``. Into ``O`` it writes:

* ``parcel.geojson`` (and ``site.json``), copied;
* the footprints: copied from ``S`` when it has them, else fetched with
  s2s.footprints (network). A
  failed fetch is logged and the scene falls back to the LiDAR surface, as
  s2s.batch does;
* ``plan.geojson``: copied from ``S`` when it has one (s2s.batch and the
  address bar draw it locally for their fast answer), else drawn by
  s2s.plangen in the city's style from the terrain's growing-season sun;
* ``site.blend``: ``scene.py`` in Blender with s2s.batch's arguments, plus
  ``--sand3d-cache D`` when ``D`` exists (baked Sand3D models);
* ``prepare.json``: what was copied, fetched or built, and the seconds each took.

Exit status 0, or 1 with the reason (no parcel, no plan possible, Blender failed).
``--no-scene`` works without Blender. s2s.pipeline runs this as its first step.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

REPO = Path(__file__).resolve().parents[1]
RECORD = "prepare.json"
SITE_FILES = ("parcel.geojson", "site.json")
CONTEXT_FILES = ("buildings.geojson", "streets.geojson", "context.json")
PLAN_FILES = ("plan.geojson", "plan_design.md")


class PrepareError(RuntimeError):
    """The site cannot be prepared."""


def blender_runner(exe: str, log=print) -> Callable[[list[str]], None]:
    def run(args: list[str]) -> None:
        p = subprocess.run([exe, "-b", *args], capture_output=True, text=True)
        for line in p.stdout.splitlines():
            if line.startswith("s2s "):
                log(line)
        if p.returncode != 0:
            tail = "\n".join((p.stdout + p.stderr).splitlines()[-20:])
            raise PrepareError(f"blender failed ({p.returncode}):\n{tail}")

    return run


def _copy(names, src: Path, dst: Path) -> list[str]:
    done = []
    for n in names:
        if (src / n).is_file():
            shutil.copyfile(src / n, dst / n)
            done.append(n)
    return done


def _fetch_context(out: Path, city: str, log) -> None:
    from s2s import footprints
    from s2s.parcel import load_parcel

    parcel = out / "parcel.geojson"
    geom = json.loads(parcel.read_text())["features"][0]["geometry"]
    footprints.write_context(out, geom, load_parcel(parcel).crs, city, log=log)


def prepare(
    terrain: str | Path,
    site: str | Path,
    city: str,
    out: str | Path,
    year: int | None = None,
    blender: Callable[[list[str]], None] | None = None,
    sand3d_cache: str | Path | None = None,
    scene: bool = True,
    fetch: Callable | None = _fetch_context,
    root: Path = REPO,
    plan: str | Path | None = None,
    log=print,
) -> dict:
    """Prepare one site into ``out``; return the record written to prepare.json.

    ``plan`` is a plan.geojson drawn earlier, used before one in ``site``.
    ``fetch`` None never touches the network; ``scene`` False skips Blender."""
    from s2s import batch, plangen, sources

    terrain, site, out = Path(terrain), Path(site), Path(out)
    if not (site / "parcel.geojson").is_file():
        raise PrepareError(f"{site / 'parcel.geojson'} not found")
    for name in ("dem.tif", "dsm.tif", "dsm_occluders.tif"):
        if not (terrain / name).is_file():
            raise PrepareError(f"{terrain / name} not found; run python -m s2s.terrain first")
    src = sources.city(city)
    out.mkdir(parents=True, exist_ok=True)
    rec: dict = {"city": src.key, "style": src.style, "seconds": {}}
    _copy(SITE_FILES, site, out)

    t = time.monotonic()
    if _copy(CONTEXT_FILES, site, out):
        rec["context"] = "given"
    elif fetch is None:
        rec["context"] = "none"
    else:
        try:
            fetch(out, src.key, log)
            rec["context"] = "fetched"
        except Exception as exc:  # noqa: BLE001 - render the LiDAR surface, as s2s.batch does
            log(f"no footprints: {type(exc).__name__}: {exc}")
            rec["context"] = "none"
    rec["seconds"]["context"] = round(time.monotonic() - t, 1)

    t = time.monotonic()
    if plan is not None and Path(plan).is_file():
        shutil.copyfile(plan, out / "plan.geojson")
        _copy(("plan_design.md",), Path(plan).parent, out)
        rec["plan"] = "given"
    elif _copy(PLAN_FILES, site, out):
        rec["plan"] = "given"
    else:
        try:
            plangen.generate(terrain, out / "parcel.geojson", src.style, out / "plan.geojson",
                             year or plangen.YEAR)
        except plangen.PlanGenError as exc:
            raise PrepareError(f"no plan: {exc}") from None
        rec["plan"] = "generated"
    rec["seconds"]["plan"] = round(time.monotonic() - t, 1)

    if scene:
        t = time.monotonic()
        args = batch.scene_args(root, terrain, out / "parcel.geojson", out / "plan.geojson", out / "site.blend")
        if sand3d_cache is not None and Path(sand3d_cache).is_dir():
            args += ["--sand3d-cache", str(sand3d_cache)]
            rec["sand3d"] = True
        (blender or blender_runner("blender", log))(args)
        if not (out / "site.blend").is_file():
            raise PrepareError("scene.py wrote no site.blend")
        rec["scene"] = "built"
        rec["seconds"]["scene"] = round(time.monotonic() - t, 1)
    (out / RECORD).write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--terrain", type=Path, required=True)
    ap.add_argument("--site", type=Path, required=True, help="directory with parcel.geojson (and optional plan, footprints)")
    ap.add_argument("--city", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--year", type=int, default=None)
    ap.add_argument("--blender", default="blender", help="Blender 4.2 executable")
    ap.add_argument("--sand3d-cache", type=Path, default=None, help="baked Sand3D models; used when it exists")
    ap.add_argument("--no-scene", action="store_true", help="plan and footprints only, no Blender")
    ap.add_argument("--no-fetch", action="store_true", help="never fetch footprints (offline)")
    a = ap.parse_args(argv)
    try:
        rec = prepare(a.terrain, a.site, a.city, a.out, a.year, blender_runner(a.blender), a.sand3d_cache,
                      scene=not a.no_scene, fetch=None if a.no_fetch else _fetch_context)
    except (PrepareError, KeyError, ValueError) as exc:
        print(f"error: prepare: {exc}", file=sys.stderr, flush=True)
        return 1
    print(f"prepared {a.out}: plan {rec['plan']}, footprints {rec['context']}, scene {rec.get('scene', 'skipped')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
