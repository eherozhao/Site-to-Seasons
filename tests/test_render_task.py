"""the render task's command line, output name and sun.

The bpy half of render_task.py is exercised by test_scene_blender.py."""

from pathlib import Path

import pytest

from s2s import render_task
from tests.blender_safe import assert_blender_safe

BLENDER_ARGV = ["blender", "-b", "site.blend", "-P", "s2s/render_task.py", "--"]


def test_reads_the_arguments_after_the_double_dash():
    a = render_task.parse_args(BLENDER_ARGV + ["--season", "fall", "--years", "3"])
    assert (a.season, a.years) == ("fall", 3)
    assert a.out_dir == Path("output/render")


def test_out_dir_and_calendar_year_are_options():
    a = render_task.parse_args(BLENDER_ARGV + ["--season", "winter", "--years", "0", "--out-dir", "/tmp/x", "--year", "2026"])
    assert a.out_dir == Path("/tmp/x")
    assert a.year == 2026


def test_calendar_year_defaults_to_the_current_year():
    import datetime

    a = render_task.parse_args(BLENDER_ARGV + ["--season", "spring", "--years", "10"])
    assert a.year == datetime.date.today().year


@pytest.mark.parametrize(
    "extra",
    [
        ["--season", "monsoon", "--years", "3"],
        ["--season", "fall", "--years", "-1"],
        ["--season", "fall"],
        ["--years", "3"],
    ],
)
def test_bad_arguments_exit_with_usage(extra):
    with pytest.raises(SystemExit) as e:
        render_task.parse_args(BLENDER_ARGV + extra)
    assert e.value.code == 2


def test_one_task_one_png_named_by_season_and_years():
    assert render_task.output_path(Path("out"), "summer", 10) == Path("out/render_summer_y10.png")
    assert render_task.output_path(Path("out"), "spring", 0).name == "render_spring_y0.png"


def test_season_index_matches_the_geometry_nodes_switch():
    assert [render_task.season_index(s) for s in ("spring", "summer", "fall", "winter")] == [0, 1, 2, 3]


def test_render_sun_is_2_pm_local_on_the_season_date():
    pytest.importorskip("s2s.sun", reason="s2s.sun and s2s.calendar land with the shade step")
    x, y = 1268954.48, 228375.99  # the Spheres parcel
    summer = render_task.sun_angles("summer", 2026, x, y)
    winter = render_task.sun_angles("winter", 2026, x, y)
    # 14:00 PDT on Jun 21 is about an hour after solar noon: high, south-west.
    assert 55 < summer.elevation < 66
    assert 200 < summer.grid_azimuth < 240
    # 14:00 PST on Dec 21 is two hours after solar noon: low, south-west.
    assert 10 < winter.elevation < 17
    assert 200 < winter.grid_azimuth < 225
    from s2s import calendar, geo, sun

    lon, lat = geo.to_lonlat(x, y)
    p = sun.sun_position(calendar.render_sun_time("summer", 2026), lat, lon)
    assert summer.grid_azimuth == pytest.approx(geo.grid_azimuth(p.azimuth, x, y))


def test_runs_in_blenders_python():
    # The module imported above without bpy; bpy is only imported inside main().
    assert_blender_safe("s2s.render_task")


def test_sun_can_be_aimed_by_hand_for_previews():
    a = render_task.parse_args(BLENDER_ARGV + ["--season", "fall", "--years", "3", "--sun", "215", "35"])
    assert a.sun == (215.0, 35.0)
    assert render_task.parse_args(BLENDER_ARGV + ["--season", "fall", "--years", "3"]).sun is None


# --- The depth pass for the stylize step's ControlNet ----------------

def test_depth_is_off_by_default_and_an_option():
    a = render_task.parse_args(BLENDER_ARGV + ["--season", "fall", "--years", "3"])
    assert a.depth is False
    a = render_task.parse_args(BLENDER_ARGV + ["--season", "fall", "--years", "3", "--depth"])
    assert a.depth is True


def test_depth_png_is_named_like_the_render():
    assert render_task.depth_path(Path("out"), "summer", 10) == Path("out/depth_summer_y10.png")


def test_depth_map_is_near_white_far_black_on_a_log_scale():
    near, far = render_task.DEPTH_NEAR_M, render_task.DEPTH_FAR_M
    assert render_task.depth_value(near) == pytest.approx(1.0)
    assert render_task.depth_value(0.2) == 1.0  # clamped
    assert render_task.depth_value(far) == pytest.approx(0.0, abs=1e-9)
    assert render_task.depth_value(1e9) == 0.0  # the sky
    # Log scale: each doubling of distance drops the value by the same step,
    # so the planting a few metres away keeps most of the range.
    a, b, c = (render_task.depth_value(d) for d in (4.0, 8.0, 16.0))
    assert a > b > c
    assert a - b == pytest.approx(b - c)
    assert render_task.depth_value(10.0) > 0.6
