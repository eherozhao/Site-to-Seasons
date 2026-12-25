"""Sun position (NOAA solar position algorithm), checked against published
Seattle almanac values and solar geometry."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from s2s import sun

LA = ZoneInfo("America/Los_Angeles")
LAT, LON = 47.6156, -122.3394  # the Amazon Spheres


def _local(y, m, d, hh=0, mm=0):
    return datetime(y, m, d, hh, mm, tzinfo=LA)


def _solar_noon(day):
    """Minute of the highest sun on ``day``."""
    best = max(range(10 * 60, 15 * 60), key=lambda k: sun.sun_position(day + timedelta(minutes=k), LAT, LON).elevation)
    return day + timedelta(minutes=best)


def _crossing(day, start_h, end_h, rising):
    """Minute the sun's centre crosses -0.833 deg (almanac sunrise/sunset)."""
    for k in range(start_h * 60, end_h * 60):
        a = sun.sun_position(day + timedelta(minutes=k), LAT, LON).elevation + 0.833
        b = sun.sun_position(day + timedelta(minutes=k + 1), LAT, LON).elevation + 0.833
        if (a < 0 <= b) if rising else (a >= 0 > b):
            return day + timedelta(minutes=k + 1)
    raise AssertionError("no crossing")


def _minutes(t):
    return t.hour * 60 + t.minute


@pytest.mark.parametrize(
    "month,day,noon_elev",
    [(6, 21, 90 - LAT + 23.44), (12, 21, 90 - LAT - 23.44), (3, 20, 90 - LAT)],
)
def test_noon_elevation_matches_latitude_and_declination(month, day, noon_elev):
    noon = _solar_noon(_local(2026, month, day))
    p = sun.sun_position(noon, LAT, LON)
    assert p.elevation == pytest.approx(noon_elev, abs=0.3)
    assert p.azimuth == pytest.approx(180.0, abs=0.5)


def test_solar_noon_and_day_length_match_the_seattle_almanac():
    # timeanddate.com, Seattle 2026: Jun 21 sunrise 05:11, solar noon 13:11
    # (65.8 deg), sunset 21:10 PDT; Dec 16-18 solar noon 12:05, sunrise
    # 07:51-07:53, sunset 16:18-16:19 PST, so Dec 21 is about 07:55 / 12:07 / 16:20.
    jun, dec = _local(2026, 6, 21), _local(2026, 12, 21)
    assert _minutes(_crossing(jun, 4, 7, rising=True)) == pytest.approx(5 * 60 + 11, abs=3)
    assert _minutes(_solar_noon(jun)) == pytest.approx(13 * 60 + 11, abs=3)
    assert _minutes(_crossing(jun, 20, 23, rising=False)) == pytest.approx(21 * 60 + 10, abs=3)
    assert _minutes(_crossing(dec, 7, 9, rising=True)) == pytest.approx(7 * 60 + 55, abs=3)
    assert _minutes(_solar_noon(dec)) == pytest.approx(12 * 60 + 7, abs=3)
    assert _minutes(_crossing(dec, 15, 18, rising=False)) == pytest.approx(16 * 60 + 20, abs=3)


def test_azimuth_is_clockwise_from_true_north():
    morning = sun.sun_position(_local(2026, 3, 20, 9), LAT, LON)
    evening = sun.sun_position(_local(2026, 3, 20, 17), LAT, LON)
    assert 90 < morning.azimuth < 180  # south-east
    assert 180 < evening.azimuth < 270  # south-west
    sunrise = _crossing(_local(2026, 3, 20), 6, 8, rising=True)
    assert sun.sun_position(sunrise, LAT, LON).azimuth == pytest.approx(90.0, abs=1.5)


def test_night_is_below_the_horizon():
    p = sun.sun_position(_local(2026, 1, 15, 2), LAT, LON)
    assert p.elevation < -30
    assert not p.is_up


def test_apparent_elevation_adds_refraction_near_the_horizon():
    p = sun.sun_position(_crossing(_local(2026, 6, 21), 4, 7, rising=True), LAT, LON)
    assert p.apparent_elevation - p.elevation == pytest.approx(0.55, abs=0.15)
    high = sun.sun_position(_solar_noon(_local(2026, 6, 21)), LAT, LON)
    assert high.apparent_elevation - high.elevation < 0.02


def test_naive_datetimes_are_rejected():
    with pytest.raises(ValueError):
        sun.sun_position(datetime(2026, 6, 21, 12), LAT, LON)
