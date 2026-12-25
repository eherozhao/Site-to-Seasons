"""The stylize setting sweep, offline: output names, edge survival and the
grid pages. No GPU, torch, scikit-image or network.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from s2s import stylize, stylize_sweep

REPO = Path(__file__).resolve().parents[1]


# --- the settings reach the pipeline ---------------------------------------------

def test_default_settings():
    s = stylize.Settings()
    assert (s.strength, s.canny_scale, s.depth_scale) == (0.6, 0.6, 0.6)
    kw = stylize.pipeline_kwargs(stylize.Prompt("a", "b"), depth=True)
    assert kw["strength"] == 0.6
    assert kw["controlnet_conditioning_scale"] == [0.6, 0.6]


def test_strength_and_scales_reach_the_pipeline_call():
    s = stylize.Settings(strength=0.8, canny_scale=0.3, depth_scale=0.6)
    kw = stylize.pipeline_kwargs(stylize.Prompt("a", "b"), depth=True, settings=s)
    assert kw["strength"] == 0.8
    # One scale per control image, in control_mode order: depth, then canny.
    assert kw["control_mode"] == [stylize.UNION_DEPTH, stylize.UNION_CANNY]
    assert kw["controlnet_conditioning_scale"] == [0.6, 0.3]


def test_without_depth_only_the_canny_scale_applies():
    s = stylize.Settings(strength=0.7, canny_scale=0.5, depth_scale=0.9)
    kw = stylize.pipeline_kwargs(stylize.Prompt("a", "b"), depth=False, settings=s)
    assert kw["control_mode"] == [stylize.UNION_CANNY]
    assert kw["controlnet_conditioning_scale"] == 0.5


@pytest.mark.parametrize("kw", [{"strength": 0.0}, {"strength": 1.01}, {"canny_scale": -0.1},
                                {"depth_scale": 2.5}])
def test_out_of_range_settings_are_refused(kw):
    with pytest.raises(ValueError):
        stylize.Settings(**kw)


def test_run_cli_takes_the_settings():
    a = stylize.parse_args(["run", "--plan", "p", "--season", "summer", "--years", "10", "--render-dir", "r",
                            "--out-dir", "o", "--cache", "c", "--strength", "0.7", "--canny-scale", "0.3",
                            "--depth-scale", "0.6", "--tag-setting"])
    assert stylize.settings_from(a) == stylize.Settings(0.7, 0.3, 0.6)
    assert a.tag_setting
    d = stylize.parse_args(["run", "--plan", "p", "--season", "summer", "--years", "10", "--render-dir", "r",
                            "--out-dir", "o", "--cache", "c"])
    assert stylize.settings_from(d) == stylize.Settings()
    assert not d.tag_setting


def test_run_meta_records_the_settings():
    s = stylize.Settings(0.8, 0.3, 0.6)
    m = stylize.run_meta("summer", 10, "pnw_woodland", stylize.Prompt("p", "n"), seed=5, depth=True,
                         load_s=1, gen_s=2, device="cpu", settings=s)
    assert (m["strength"], m["canny_scale"], m["depth_scale"]) == (0.8, 0.3, 0.6)
    assert m["setting"] == "s80_c30_d60"


# --- names ---------------------------------------------------------------------

def test_a_setting_has_a_short_tag():
    assert stylize.Settings(0.6, 0.3, 0.6).tag == "s60_c30_d60"
    assert stylize.Settings(0.75, 0.5, 0.6).tag == "s75_c50_d60"
    assert stylize.Settings.from_tag("s70_c50_d60") == stylize.Settings(0.7, 0.5, 0.6)


def test_tagged_output_names_parse_back():
    s = stylize.Settings(0.7, 0.3, 0.6)
    name = stylize.output_name("winter", 10, s)
    assert name == "stylized_winter_y10_s70_c30_d60.png"
    assert stylize.output_name("winter", 10) == "stylized_winter_y10.png"
    assert stylize.parse_frame(name) == ("winter", 10)
    assert stylize.parse_setting(name) == s
    assert stylize.parse_setting("stylized_winter_y10.png") is None


def test_the_sweep_grid_is_three_strengths_by_two_canny_scales():
    grid = stylize_sweep.SETTINGS
    assert [s.tag for s in grid] == ["s60_c30_d60", "s60_c50_d60", "s70_c30_d60", "s70_c50_d60",
                                     "s80_c30_d60", "s80_c50_d60"]
    assert stylize_sweep.STRENGTHS == (0.6, 0.7, 0.8)
    assert stylize_sweep.CANNY_SCALES == (0.3, 0.5)
    assert {s.depth_scale for s in grid} == {stylize.Settings().depth_scale}


def test_the_sweep_frames_are_the_spike_frames():
    frames = [(f.site, f.season, f.years) for f in stylize_sweep.FRAMES]
    assert frames == [("spheres", "summer", 10), ("spheres", "winter", 10), ("austin", "summer", 10)]
    assert len(stylize_sweep.FRAMES) * len(stylize_sweep.SETTINGS) == 18


def test_grid_pages_are_named_by_site_and_frame():
    f = stylize_sweep.FRAMES[1]
    assert stylize_sweep.grid_name(f) == "grid_spheres_winter_y10.png"
    assert stylize_sweep.label(f) == "spheres-0660000220-winter-y10"


# --- edge survival -------------------------------------------------------------

def test_edge_survival_counts_render_edges_near_a_stylized_edge():
    a = np.zeros((40, 40), bool)
    a[10, 5:35] = True  # 30 px line
    b = np.zeros_like(a)
    b[13, 5:20] = True  # half the line, 3 px off: within 3 px, and its ends reach no further
    b[30, 5:35] = True  # a new edge far away
    m = stylize_sweep.edge_survival(a, b, tol=3)
    assert m["survival"] == pytest.approx(15 / 30)
    assert m["precision"] == pytest.approx(15 / 45)
    assert stylize_sweep.edge_survival(a, a)["survival"] == 1.0


def test_edge_survival_tolerance_is_a_disc():
    a = np.zeros((20, 20), bool)
    a[10, 10] = True
    b = np.zeros_like(a)
    b[13, 13] = True  # 4.2 px away: outside 3 px
    assert stylize_sweep.edge_survival(a, b, tol=3)["survival"] == 0.0
    b[:] = False
    b[13, 10] = True
    assert stylize_sweep.edge_survival(a, b, tol=3)["survival"] == 1.0


def test_edge_survival_of_an_empty_render_is_refused():
    z = np.zeros((5, 5), bool)
    with pytest.raises(ValueError):
        stylize_sweep.edge_survival(z, z)


def test_the_pick_holds_the_layout_first():
    rows = [
        {"setting": "s80_c30_d60", "survival": 0.80, "moved_plants": False},
        {"setting": "s70_c30_d60", "survival": 0.88, "moved_plants": False},
        {"setting": "s60_c50_d60", "survival": 0.95, "moved_plants": False},
        {"setting": "s80_c50_d60", "survival": 0.90, "moved_plants": True},
    ]
    # Of those that hold the layout, the freest one (highest strength, then lowest canny).
    assert stylize_sweep.freest_holding(rows) == "s70_c30_d60"
    assert stylize_sweep.freest_holding([r for r in rows if r["survival"] < 0.85]) is None


def test_the_sweep_runs_one_command_per_frame_and_setting(tmp_path):
    cmds = stylize_sweep.run_commands(tmp_path, tmp_path / "cache")
    assert len(cmds) == len(stylize_sweep.FRAMES) * 6
    for c in cmds:
        a = stylize.parse_args(c[3:])  # after "python -m s2s.stylize"
        assert a.tag_setting and stylize.settings_from(a) in stylize_sweep.SETTINGS


def test_sweep_module_imports_only_numpy_and_the_standard_library_at_the_top():
    import ast
    import sys
    tree = ast.parse((REPO / "s2s" / "stylize_sweep.py").read_text())
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names.add(node.module.split(".")[0])
    assert names <= set(sys.stdlib_module_names) | {"__future__", "numpy", "s2s"}


