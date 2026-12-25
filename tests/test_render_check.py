"""The blank-render check (s2s.render_check)."""

from __future__ import annotations

import numpy as np
import pytest

from s2s import render_check


def _png(path, rgb):
    import rasterio

    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(rgb, np.uint8)
    with rasterio.open(path, "w", driver="PNG", width=a.shape[2], height=a.shape[1], count=3, dtype="uint8") as d:
        d.write(a)
    return path


def test_a_flat_grey_frame_is_blank_and_a_varied_one_is_not(tmp_path):
    flat = _png(tmp_path / "flat.png", np.full((3, 40, 60), 150) + np.random.default_rng(0).integers(0, 3, (3, 40, 60)))
    rng = np.random.default_rng(1)
    varied = _png(tmp_path / "varied.png", rng.integers(0, 255, (3, 40, 60)))
    assert render_check.render_std(flat) < 2
    assert render_check.render_std(varied) > 50
    assert render_check.BLANK_STD == 10.0
    assert render_check.is_blank(flat) and not render_check.is_blank(varied)


def test_blank_renders_lists_the_blank_files_of_a_site(tmp_path):
    out = tmp_path / "site"
    rng = np.random.default_rng(2)
    _png(out / "render" / "render_summer_y10.png", rng.integers(0, 255, (3, 20, 30)))
    _png(out / "render" / "render_winter_y0.png", np.full((3, 20, 30), 200))
    got = render_check.blank_renders(out)
    assert [b["file"] for b in got] == ["render/render_winter_y0.png"]
    assert got[0]["std"] == pytest.approx(0.0)
    assert render_check.blank_renders(tmp_path / "nothing") == []


def test_an_unreadable_render_counts_as_blank(tmp_path):
    (tmp_path / "render").mkdir()
    (tmp_path / "render" / "render_fall_y3.png").write_bytes(b"not a png")
    assert render_check.blank_renders(tmp_path) == [{"file": "render/render_fall_y3.png", "std": None}]


def test_near_wall_reads_the_render_sidecars_else_the_plan_camera(tmp_path):
    import json

    from s2s import render_check

    assert render_check.near_wall(tmp_path) is None
    assert render_check.near_wall(tmp_path, 0.5) == {"share": 0.5, "source": "plan camera", "max": 0.35,
                                                       "check": "fail"}
    (tmp_path / "render").mkdir()
    (tmp_path / "render" / "render_summer_y10.json").write_text(json.dumps({"nearWallShare": 0.1}))
    (tmp_path / "render" / "render_winter_y10.json").write_text(json.dumps({"nearWallShare": 0.2}))
    (tmp_path / "render" / "render_fall_y0.json").write_text("not json")
    assert render_check.near_wall(tmp_path, 0.9) == {"share": 0.2, "source": "render", "max": 0.35, "check": "ok"}
