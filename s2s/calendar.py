"""Season dates and the shade sampling calendar.

* Seasons (spec section 6, decision 4): Mar 20, Jun 21, Sep 22, Dec 21 of the
  current year. The render sun is 14:00 local on each date (decision D6).
* Shade samples (D2, D3): Month 1-12 x Hour 6-20 = 180 samples, each at HH:00
  local clock time (so daylight saving applies) on the 15th of the month,
  the representative day. One sample stands for one hour of sun.

Local time is the site's time zone: America/Los_Angeles for
Seattle and Vancouver (the default, ``TIMEZONE``), America/Chicago for
Austin. s2s.terrain writes it into each raster's TIMEZONE tag; the shade,
render and zone code read it from there.

Pure stdlib, like s2s.sun, so Blender's Python can import it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import Enum
from zoneinfo import ZoneInfo

TIMEZONE = "America/Los_Angeles"
TZ = ZoneInfo(TIMEZONE)
TIMEZONES = ("America/Los_Angeles", "America/Chicago")  # the cities' zones


def zone(name: str | None = None) -> ZoneInfo:
    """The ZoneInfo for ``name`` (default TIMEZONE)."""
    return ZoneInfo(name or TIMEZONE)
REPRESENTATIVE_DAY = 15
MONTHS = tuple(range(1, 13))
HOURS = tuple(range(6, 21))
RENDER_SUN_HOUR = 14


class Season(str, Enum):
    SPRING = "spring"
    SUMMER = "summer"
    FALL = "fall"
    WINTER = "winter"


_SEASON_DAY = {
    Season.SPRING: (3, 20),
    Season.SUMMER: (6, 21),
    Season.FALL: (9, 22),
    Season.WINTER: (12, 21),
}


def current_year() -> int:
    return date.today().year


def season_date(season: Season | str, year: int) -> date:
    month, day = _SEASON_DAY[Season(season)]
    return date(year, month, day)


def render_sun_time(season: Season | str, year: int, tz: str | None = None) -> datetime:
    """The aware local time the render sun is taken at, in time zone ``tz``."""
    d = season_date(season, year)
    return datetime(d.year, d.month, d.day, RENDER_SUN_HOUR, tzinfo=zone(tz))


@dataclass(frozen=True)
class ShadeSample:
    year: int
    month: int
    hour: int
    timezone: str = TIMEZONE

    def __post_init__(self) -> None:
        if not 1 <= self.month <= 12:
            raise ValueError(f"month must be 1-12, got {self.month}")
        if not 0 <= self.hour <= 23:
            raise ValueError(f"hour must be 0-23, got {self.hour}")

    @property
    def local_time(self) -> datetime:
        return datetime(self.year, self.month, REPRESENTATIVE_DAY, self.hour, tzinfo=zone(self.timezone))

    @property
    def utc_time(self) -> datetime:
        return self.local_time.astimezone(timezone.utc)


def shade_samples(year: int, timezone: str = TIMEZONE) -> list[ShadeSample]:
    """The 180 samples of the shade step, month-major."""
    return [ShadeSample(year, m, h, timezone) for m in MONTHS for h in HOURS]
