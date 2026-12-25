"""Run one site end to end on this machine.

    python -m s2s.pipeline                                  # the example site, output/
    python -m s2s.pipeline --address "2101 N Northlake Way, Seattle"
    python -m s2s.pipeline --no-render                      # sun and plan only, no Blender
    python -m s2s.pipeline --stylize --model-cache ~/.cache/s2s-models   # needs a CUDA GPU

The steps, in order, with the number of tasks in each:

* ``prepare`` (1): the footprints, the planting plan and site.blend (s2s.prepare);
* ``shade`` (180): one shadow mask per month and hour, 06:00-20:00 (s2s.shade),
  spread over ``--workers`` processes;
* ``summarize`` (1): monthly and annual sun-hours rasters (s2s.summarize);
* ``render`` (12): four seasons at years 0, 3 and 10, one Blender run each;
* ``stylize`` (12, optional): the SDXL + ControlNet impression of each render
  (s2s.stylize).

Every step is an independent command-line program that reads and writes
files, so any one can also be run by hand. ``run.json`` in the output folder
records the status, the task counts and the seconds each step took.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

REPO = Path(__file__).resolve().parents[1]
RECORD = "run.json"
MONTHS = tuple(range(1, 13))
HOURS = tuple(range(6, 21))
SEASONS = ("spring", "summer", "fall", "winter")
YEARS = (0, 3, 10)
STEPS = {"prepare": 1, "shade": len(MONTHS) * len(HOURS), "summarize": 1,
         "render": len(SEASONS) * len(YEARS), "stylize": len(SEASONS) * len(YEARS)}
SAMPLES, PERCENT = 16, 50  # quick renders; raise both for finished images
STYLIZE_SETTINGS = {"strength": 0.6, "canny-scale": 0.5, "depth-scale": 0.6}
DEFAULT_MODEL_CACHE = Path("~/.cache/s2s-models")


class PipelineError(RuntimeError):
    """A step failed."""


class Canceled(RuntimeError):
    """The caller asked the run to stop."""


def blender_exe() -> str:
    return os.environ.get("S2S_BLENDER", "blender")


def _run(cmd: list[str], env: dict | None = None, cancel: threading.Event | None = None) -> None:
    """Run ``cmd``; stop it when ``cancel`` is set; raise with its last lines when it fails."""
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=REPO)
    except FileNotFoundError:
        raise PipelineError(f"{cmd[0]} not found; install Blender 4.2 LTS or set S2S_BLENDER") from None
    while True:
        try:
            text, _ = p.communicate(timeout=0.5)
            break
        except subprocess.TimeoutExpired:
            if cancel is not None and cancel.is_set():
                p.terminate()
                p.communicate()
                raise Canceled() from None
    if p.returncode != 0:
        tail = "\n".join((text or "").splitlines()[-15:])
        raise PipelineError(f"{Path(cmd[0]).name} failed ({p.returncode}):\n{tail}")


def render_command(out: Path, season: str, years: int, year: int, samples: int, percent: int) -> list[str]:
    return [blender_exe(), "-b", str(out / "prepare" / "site.blend"), "-P", str(REPO / "s2s" / "render_task.py"), "--",
            "--season", season, "--years", str(years), "--year", str(year), "--out-dir", str(out / "render"),
            "--samples", str(samples), "--percent", str(percent), "--depth"]


def stylize_command(out: Path, season: str, years: int, cache: Path) -> list[str]:
    cmd = [sys.executable, "-m", "s2s.stylize", "run", "--render-dir", str(out / "render"),
           "--plan", str(out / "prepare" / "plan.geojson"), "--season", season, "--years", str(years),
           "--out-dir", str(out / "stylize"), "--cache", str(cache)]
    for k, v in STYLIZE_SETTINGS.items():
        cmd += [f"--{k}", str(v)]
    return cmd


def run_site(
    terrain: str | Path,
    site: str | Path,
    city: str,
    out: str | Path,
    *,
    plan: str | Path | None = None,
    year: int = 2026,
    render: bool = True,
    stylize: bool = False,
    samples: int = SAMPLES,
    percent: int = PERCENT,
    workers: int | None = None,
    model_cache: str | Path = DEFAULT_MODEL_CACHE,
    sand3d_cache: str | Path | None = None,
    fetch_context: bool = True,
    on_progress: Callable[[str, int, int], None] | None = None,
    cancel: threading.Event | None = None,
    run_command: Callable[..., None] = _run,
    log: Callable[[str], None] = print,
) -> dict:
    """Run every step for one site into ``out`` and return the run record.

    ``site`` is the folder with ``parcel.geojson``; ``plan`` is a plan drawn
    earlier (else prepare draws one). ``on_progress(step, done, total)`` is
    called after each task. Raises PipelineError or Canceled; run.json is
    written either way."""
    from s2s import prepare as prep
    from s2s import shade, summarize

    terrain, out = Path(terrain).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rec: dict = {"status": "RUNNING", "steps": {}, "seconds": {}}
    wanted = ["prepare", "shade", "summarize"] + (["render"] if render else []) + (["stylize"] if render and stylize else [])

    def check() -> None:
        if cancel is not None and cancel.is_set():
            raise Canceled()

    def done(step: str, n: int) -> None:
        rec["steps"][step] = n
        if on_progress:
            on_progress(step, n, STEPS[step])

    def do_prepare() -> None:
        blend = lambda args: run_command([blender_exe(), "-b", *args], cancel=cancel)  # noqa: E731
        try:
            prep.prepare(terrain, site, city, out / "prepare", year, blend,
                         sand3d_cache, scene=render, plan=plan,
                         fetch=prep._fetch_context if fetch_context else None, log=log)
        except prep.PrepareError as exc:
            raise PipelineError(str(exc)) from None
        done("prepare", 1)

    def do_shade() -> None:
        # "spawn": the address server calls this from a thread, where fork is unsafe.
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers or os.cpu_count() or 1, mp_context=ctx) as pool:
            jobs = [pool.submit(shade.run, terrain / "dsm_occluders.tif", terrain / "dem.tif", m, h, year, out / "shade")
                    for m in MONTHS for h in HOURS]
            try:
                for n, f in enumerate(as_completed(jobs), 1):
                    f.result()
                    done("shade", n)
                    check()
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise

    def do_summarize() -> None:
        try:
            summarize.summarize(out / "shade", out / "sun_hours", strict=True)
        except summarize.MissingMasks as exc:
            raise PipelineError(str(exc)) from None
        done("summarize", 1)

    def frames(step: str, command: Callable[[str, int], list[str]], env: dict | None = None) -> None:
        n = 0
        for season in SEASONS:
            for y in YEARS:
                check()
                run_command(command(season, y), env=env, cancel=cancel)
                n += 1
                done(step, n)

    def do_render() -> None:
        frames("render", lambda s, y: render_command(out, s, y, year, samples, percent))

    def do_stylize() -> None:
        from s2s import stylize as sty

        cache = Path(model_cache).expanduser()
        sty.fetch(cache)
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
        frames("stylize", lambda s, y: stylize_command(out, s, y, cache), env)

    steps = {"prepare": do_prepare, "shade": do_shade, "summarize": do_summarize, "render": do_render,
             "stylize": do_stylize}
    try:
        for name in wanted:
            check()
            t = time.monotonic()
            steps[name]()
            rec["seconds"][name] = round(time.monotonic() - t, 1)
            log(f"{name}: {rec['steps'][name]} done in {rec['seconds'][name]} s")
        rec["status"] = "SUCCEEDED"
    except Canceled:
        rec["status"] = "CANCELED"
        raise
    except Exception as exc:
        rec.update(status="FAILED", error=str(exc).splitlines()[0][:300] if str(exc) else type(exc).__name__)
        raise
    finally:
        (out / RECORD).write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def main(argv: list[str] | None = None) -> int:
    from s2s import site as sites
    from s2s import terrain as terrain_mod
    from s2s import viewer

    ap = argparse.ArgumentParser(description="Run one site end to end on this machine.")
    ap.add_argument("--address", default=None, help="an address or parcel number looked up before (default: the example site)")
    ap.add_argument("--terrain", type=Path, default=REPO / "build" / "terrain", help="built here when it is missing")
    ap.add_argument("--output", type=Path, default=REPO / "output")
    ap.add_argument("--plan", type=Path, default=None, help="a planting plan to use (default: draw one from the sun)")
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--no-render", action="store_true", help="skip Blender: the sun maps and the plan only")
    ap.add_argument("--stylize", action="store_true", help="also run the SDXL step (CUDA GPU, 16 GB)")
    ap.add_argument("--samples", type=int, default=SAMPLES)
    ap.add_argument("--percent", type=int, default=PERCENT, help="resolution, percent of 1920x1080")
    ap.add_argument("--workers", type=int, default=None, help="shade processes (default: one per core)")
    ap.add_argument("--model-cache", type=Path, default=DEFAULT_MODEL_CACHE)
    a = ap.parse_args(argv)
    try:
        st = sites.resolve(a.address, root=REPO) if a.address else sites.default_site(root=REPO)
        parcel = REPO / st.parcel_path
        if not parcel.is_file():
            raise FileNotFoundError(f"{parcel} not found; run python scripts/fetch_data.py")
        if not (a.terrain / "dem.tif").is_file():
            site_json = parcel.parent / "site.json"
            terrain_mod.build_terrain(parcel, REPO / st.lidar_path, a.terrain,
                                      site=terrain_mod.site_tags(site_json if site_json.is_file() else None))
        run_site(a.terrain, parcel.parent, (st.city or "seattle").lower(), a.output, plan=a.plan, year=a.year,
                 render=not a.no_render, stylize=a.stylize, samples=a.samples, percent=a.percent, workers=a.workers,
                 model_cache=a.model_cache)
        page = viewer.stage(a.output, parcel=parcel, site=st, plan=a.output / "prepare" / "plan.geojson")
    except (PipelineError, FileNotFoundError, sites.UnsupportedAddress) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{page}\nserve it with: python -m s2s.viewer --serve")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
