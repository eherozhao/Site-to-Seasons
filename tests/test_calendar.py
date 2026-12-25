"""season dates and the shade sampling calendar."""

from datetime import date, datetime, timezone

import pytest

from s2s import calendar as cal


def test_season_dates_are_the_spec_dates():
    assert cal.season_date("spring", 2026) == date(2026, 3, 20)
    assert cal.season_date("summer", 2026) == date(2026, 6, 21)
    assert cal.season_date("fall", 2026) == date(2026, 9, 22)
    assert cal.season_date("winter", 2026) == date(2026, 12, 21)
    assert [s.value for s in cal.Season] == ["spring", "summer", "fall", "winter"]


def test_unknown_season_is_rejected():
    with pytest.raises(ValueError):
        cal.season_date("monsoon", 2026)


def test_shade_samples_are_month_1_12_by_hour_6_20():
    samples = cal.shade_samples(2026)
    assert len(samples) == 180
    assert {s.month for s in samples} == set(range(1, 13))
    assert {s.hour for s in samples} == set(range(6, 21))
    assert len({(s.month, s.hour) for s in samples}) == 180


def test_samples_fall_on_the_15th_on_the_hour_in_seattle_clock_time():
    s = cal.ShadeSample(year=2026, month=1, hour=12)
    local = s.local_time
    assert (local.year, local.month, local.day, local.hour, local.minute) == (2026, 1, 15, 12, 0)
    assert str(local.tzinfo) == "America/Los_Angeles"


def test_clock_time_follows_daylight_saving():
    winter = cal.ShadeSample(year=2026, month=1, hour=12).utc_time
    summer = cal.ShadeSample(year=2026, month=7, hour=12).utc_time
    assert winter == datetime(2026, 1, 15, 20, 0, tzinfo=timezone.utc)  # PST, UTC-8
    assert summer == datetime(2026, 7, 15, 19, 0, tzinfo=timezone.utc)  # PDT, UTC-7


@pytest.mark.parametrize("month,hour", [(0, 12), (13, 12), (6, -1), (6, 24)])
def test_out_of_range_samples_are_rejected(month, hour):
    with pytest.raises(ValueError):
        cal.ShadeSample(year=2026, month=month, hour=hour)


def test_render_sun_is_2_pm_local_on_the_season_date():
    t = cal.render_sun_time("summer", 2026)
    assert (t.month, t.day, t.hour, t.minute) == (6, 21, 14, 0)
    assert t.utcoffset().total_seconds() == -7 * 3600
    assert cal.render_sun_time("winter", 2026).utcoffset().total_seconds() == -8 * 3600


def test_needs_no_geospatial_stack():
    # The calendar and the sun are imported by Blender's Python in unit 2.
    import ast
    import inspect

    from s2s import sun

    for mod in (cal, sun):
        tree = ast.parse(inspect.getsource(mod))
        names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        names |= {
            n.module.split(".")[0]
            for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom) and n.module and n.level == 0
        }
        assert names <= {"__future__", "dataclasses", "datetime", "enum", "math", "zoneinfo", "s2s"}, (
            mod.__name__,
            names,
        )
