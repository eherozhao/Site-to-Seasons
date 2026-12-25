"""Sun position from the NOAA solar position algorithm.

Accurate to about 0.01 deg for years 1800-2100, which is far finer than the
0.5 m shade grid needs. Pure stdlib on purpose: Blender's bundled Python
imports this module for the render sun (decision D6), and it has no astral or
pysolar.

Azimuth is degrees clockwise from TRUE north. EPSG:2926 grid north differs
from true north by about 1.1 deg in Seattle; s2s.shade corrects for that.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

_UNIX_EPOCH_JD = 2440587.5
_J2000 = 2451545.0


@dataclass(frozen=True)
class SunPosition:
    azimuth: float  # deg clockwise from true north
    elevation: float  # geometric (true) elevation of the sun's centre, deg
    apparent_elevation: float  # elevation including atmospheric refraction, deg

    @property
    def is_up(self) -> bool:
        """The sun's centre is above the horizon as an observer sees it."""
        return self.apparent_elevation > 0.0


def _refraction(elevation: float) -> float:
    """NOAA's atmospheric refraction correction, degrees."""
    if elevation > 85.0:
        return 0.0
    te = math.tan(math.radians(elevation))
    if elevation > 5.0:
        arcsec = 58.1 / te - 0.07 / te**3 + 0.000086 / te**5
    elif elevation > -0.575:
        arcsec = 1735.0 + elevation * (-518.2 + elevation * (103.4 + elevation * (-12.79 + elevation * 0.711)))
    else:
        arcsec = -20.774 / te
    return arcsec / 3600.0


def sun_position(when: datetime, lat: float, lon: float) -> SunPosition:
    """Sun position at an aware ``when`` for latitude/longitude in degrees
    (east positive)."""
    if when.tzinfo is None or when.utcoffset() is None:
        raise ValueError("sun_position needs a timezone-aware datetime")
    jd = when.timestamp() / 86400.0 + _UNIX_EPOCH_JD
    jc = (jd - _J2000) / 36525.0

    mean_long = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360.0
    mean_anom = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    ecc = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    m = math.radians(mean_anom)
    centre = (
        math.sin(m) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
        + math.sin(2 * m) * (0.019993 - 0.000101 * jc)
        + math.sin(3 * m) * 0.000289
    )
    true_long = mean_long + centre
    omega = math.radians(125.04 - 1934.136 * jc)
    app_long = true_long - 0.00569 - 0.00478 * math.sin(omega)
    mean_obliq = 23.0 + (26.0 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60.0) / 60.0
    obliq = math.radians(mean_obliq + 0.00256 * math.cos(omega))
    decl = math.asin(math.sin(obliq) * math.sin(math.radians(app_long)))

    y = math.tan(obliq / 2) ** 2
    l0 = math.radians(mean_long)
    eot_min = 4.0 * math.degrees(
        y * math.sin(2 * l0)
        - 2 * ecc * math.sin(m)
        + 4 * ecc * y * math.sin(m) * math.cos(2 * l0)
        - 0.5 * y * y * math.sin(4 * l0)
        - 1.25 * ecc * ecc * math.sin(2 * m)
    )

    utc_min = (jd + 0.5 - math.floor(jd + 0.5)) * 1440.0
    true_solar_min = (utc_min + eot_min + 4.0 * lon) % 1440.0
    hour_angle = math.radians(true_solar_min / 4.0 - 180.0)

    phi = math.radians(lat)
    cos_zen = math.sin(phi) * math.sin(decl) + math.cos(phi) * math.cos(decl) * math.cos(hour_angle)
    zen = math.acos(max(-1.0, min(1.0, cos_zen)))
    elevation = 90.0 - math.degrees(zen)

    # Azimuth from north, clockwise, via atan2 so it is stable near zenith.
    az = math.atan2(
        math.sin(hour_angle),
        math.cos(hour_angle) * math.sin(phi) - math.tan(decl) * math.cos(phi),
    )
    azimuth = (math.degrees(az) + 180.0) % 360.0

    return SunPosition(azimuth, elevation, elevation + _refraction(elevation))
