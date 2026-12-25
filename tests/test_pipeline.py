"""s2s.pipeline: the local end-to-end run. Real shade and sun-hours steps on the
small terrain fixture; Blender and the SDXL step are faked."""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path

import pytest

from s2s import pipeline

REPO = Path(__file__).resolve().parents[1]
FIX = REPO / "tests" / "fixtures"


@pytest.fixture
def site(tmp_path):
    d = tmp_path / "site"
    d.mkdir()
    shutil.copyfile(FIX / "mini_parcel.geojson", d / "parcel.geojson")
    shutil.copyfile(FIX / "mini_plan.geojson", d / "plan.geojson")
    return d


def _fake(calls):
    def run(cmd, env=None, cancel=None):
        calls.append(cmd)
        if "scene.py" in " ".join(cmd):
            Path(cmd[cmd.index("--out") + 1]).write_bytes(b"blend")
    return run


def _run(site, out, **kw):
    return pipeline.run_site(FIX / "terrain", site, "seattle", out, fetch_context=False, workers=2, log=lambda *_: None, **kw)


def test_a_whole_site_runs_every_step_in_order(site, tmp_path):
    calls, seen = [], []
    rec = _run(site, tmp_path / "out", run_command=_fake(calls), on_progress=lambda s, n, t: seen.append((s, n, t)))
    out = tmp_path / "out"
    assert rec["status"] == "SUCCEEDED"
    assert rec["steps"] == {"prepare": 1, "shade": 180, "summarize": 1, "render": 12}
    assert len(list((out / "shade").glob("*.tif"))) == 180 and (out / "sun_hours" / "sun_hours.json").is_file()
    assert json.loads((out / pipeline.RECORD).read_text())["status"] == "SUCCEEDED"
    assert list(dict.fromkeys(s for s, _, _ in seen)) == ["prepare", "shade", "summarize", "render"]
    assert ("shade", 180, 180) in seen and seen[-1] == ("render", 12, 12)
    renders = [c for c in calls if "render_task.py" in " ".join(c)]
    assert len({(c[c.index("--season") + 1], c[c.index("--years") + 1]) for c in renders}) == 12


def test_no_render_needs_no_blender(site, tmp_path):
    rec = _run(site, tmp_path / "out", render=False, stylize=True,
               run_command=lambda *a, **k: pytest.fail("Blender or the GPU step ran"))
    assert rec["steps"] == {"prepare": 1, "shade": 180, "summarize": 1}


def test_stylize_runs_offline_after_the_models_are_fetched(site, tmp_path, monkeypatch):
    from s2s import stylize

    monkeypatch.setattr(stylize, "fetch", lambda cache: Path(cache))
    envs = []

    def run(cmd, env=None, cancel=None):
        _fake([])(cmd)
        if "s2s.stylize" in cmd:
            envs.append(env["HF_HUB_OFFLINE"])
            a = stylize.parse_args(cmd[3:])
            assert stylize.settings_from(a) == stylize.Settings(0.6, 0.5, 0.6)

    rec = _run(site, tmp_path / "out", stylize=True, model_cache=tmp_path / "m", run_command=run)
    assert rec["steps"]["stylize"] == 12 and envs == ["1"] * 12


def test_a_failed_step_is_recorded_with_its_reason(site, tmp_path):
    def run(cmd, env=None, cancel=None):
        raise pipeline.PipelineError("blender failed (1):\nTraceback")

    with pytest.raises(pipeline.PipelineError):
        _run(site, tmp_path / "out", run_command=run)
    rec = json.loads((tmp_path / "out" / pipeline.RECORD).read_text())
    assert rec["status"] == "FAILED" and rec["error"] == "blender failed (1):"


def test_a_run_can_be_canceled_between_tasks(site, tmp_path):
    stop = threading.Event()
    with pytest.raises(pipeline.Canceled):
        _run(site, tmp_path / "out", run_command=_fake([]), cancel=stop,
             on_progress=lambda s, n, t: stop.set() if (s, n) == ("shade", 3) else None)
    assert json.loads((tmp_path / "out" / pipeline.RECORD).read_text())["status"] == "CANCELED"


def test_a_missing_blender_says_so(monkeypatch):
    monkeypatch.setenv("S2S_BLENDER", "/nonexistent/blender")
    with pytest.raises(pipeline.PipelineError, match="install Blender"):
        pipeline._run([pipeline.blender_exe(), "-b"])


def test_the_steps_match_the_viewer_and_the_shade_calendar():
    from s2s import calendar, viewer

    assert pipeline.STEPS["shade"] == 180 and tuple(viewer.YEARS) == pipeline.YEARS
    assert tuple(calendar.MONTHS) == pipeline.MONTHS
