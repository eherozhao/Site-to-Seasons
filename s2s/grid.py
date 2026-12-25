"""The raster lattice every Site to Seasons raster sits on.

The pixel is 0.5 m on the ground, in the units of the site's CRS (s2s.crs):
EPSG:2926 (Seattle) and EPSG:2277 (Austin) are measured in US survey feet,
so there the pixel is 1.640416... ft; EPSG:26910 (Vancouver, UTM 10N) is in
metres, so the pixel is 0.5. Grid corners are snapped to integer multiples
of that pixel, measured from the CRS origin, so any two grids built with
:meth:`Grid.covering` are pixel-aligned: the DEM grid (parcel + 30 m)
indexes into the occluder grid (parcel + 300 m) by a whole (col, row) offset.

Elevations stay in metres, as delivered by the LiDAR. Horizontal axes are
in CRS units; use :attr:`Grid.pixel_m` and :attr:`Grid.unit_m` for ground
distances.

The rasterio/affine import is lazy so this module stays importable without
the geospatial stack.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from s2s import crs as crs_mod
from s2s.crs import FT_PER_M, M_PER_FT  # noqa: F401  (re-exported)

CRS = crs_mod.DEFAULT_CRS
PIXEL_M = 0.5
PIXEL_FT = PIXEL_M * FT_PER_M


def pixel_for(crs: str = CRS) -> float:
    """The 0.5 m pixel in ``crs`` units."""
    return PIXEL_M * crs_mod.per_m(crs)
_EPS = 1e-6  # in pixels


class GridMismatch(ValueError):
    """Two grids are not on the same lattice."""


@dataclass(frozen=True)
class Grid:
    """A north-up grid: (x0, y0) is the north-west corner, in CRS units."""

    x0: float
    y0: float
    width: int
    height: int
    pixel: float = PIXEL_FT
    crs: str = CRS

    @classmethod
    def covering(
        cls, bounds: tuple[float, float, float, float], pixel: float | None = None, crs: str = CRS
    ) -> Grid:
        """The smallest lattice-snapped grid that contains ``bounds``
        (west, south, east, north, in ``crs`` units); the pixel defaults to
        0.5 m in that CRS's units."""
        crs = crs_mod.normalize(crs) or crs
        if pixel is None:
            pixel = pixel_for(crs)
        west, south, east, north = bounds
        c0 = math.floor(west / pixel + _EPS)
        c1 = math.ceil(east / pixel - _EPS)
        r0 = math.floor(south / pixel + _EPS)
        r1 = math.ceil(north / pixel - _EPS)
        return cls(x0=c0 * pixel, y0=r1 * pixel, width=c1 - c0, height=r1 - r0, pixel=pixel, crs=crs)

    @classmethod
    def from_raster(cls, path) -> Grid:
        import rasterio

        with rasterio.open(path) as ds:
            t = ds.transform
            if t.b != 0 or t.d != 0 or t.e != -t.a:
                raise GridMismatch(f"{path}: not a north-up square-pixel raster")
            return cls(
                x0=t.c,
                y0=t.f,
                width=ds.width,
                height=ds.height,
                pixel=t.a,
                crs=ds.crs.to_string(),
            )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Grid):
            return NotImplemented
        return (
            self.crs == other.crs
            and (self.width, self.height) == (other.width, other.height)
            and math.isclose(self.pixel, other.pixel, rel_tol=1e-9)
            and abs(self.x0 - other.x0) < _EPS * self.pixel
            and abs(self.y0 - other.y0) < _EPS * self.pixel
        )

    __hash__ = None  # type: ignore[assignment]  # float fields; compare, don't hash

    @property
    def unit_m(self) -> float:
        """Metres per CRS unit (0.3048006... for US survey feet, 1 for metres)."""
        return crs_mod.unit_m(self.crs)

    @property
    def pixel_m(self) -> float:
        return self.pixel * self.unit_m

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(west, south, east, north) in CRS units."""
        return (
            self.x0,
            self.y0 - self.height * self.pixel,
            self.x0 + self.width * self.pixel,
            self.y0,
        )

    @property
    def shape(self) -> tuple[int, int]:
        """(rows, cols), as numpy wants it."""
        return (self.height, self.width)

    @property
    def transform(self):
        from affine import Affine

        return Affine(self.pixel, 0.0, self.x0, 0.0, -self.pixel, self.y0)

    def center(self, col: int, row: int) -> tuple[float, float]:
        return (self.x0 + (col + 0.5) * self.pixel, self.y0 - (row + 0.5) * self.pixel)

    def index(self, x: float, y: float) -> tuple[int, int]:
        """(col, row) of the cell holding (x, y)."""
        return (math.floor((x - self.x0) / self.pixel), math.floor((self.y0 - y) / self.pixel))

    def offset_in(self, outer: Grid) -> tuple[int, int]:
        """(col, row) of this grid's north-west corner in ``outer``.

        Raises GridMismatch unless both grids share the CRS, the pixel size
        and the lattice.
        """
        if self.crs != outer.crs or not math.isclose(self.pixel, outer.pixel, rel_tol=1e-9):
            raise GridMismatch(f"{self} and {outer} differ in CRS or pixel size")
        fc = (self.x0 - outer.x0) / outer.pixel
        fr = (outer.y0 - self.y0) / outer.pixel
        col, row = round(fc), round(fr)
        if abs(fc - col) > _EPS or abs(fr - row) > _EPS:
            raise GridMismatch(f"{self} is not on the lattice of {outer}")
        return int(col), int(row)

    def window_in(self, outer: Grid) -> tuple[slice, slice]:
        """numpy (row, col) slices that cut this grid out of an ``outer`` array."""
        col, row = self.offset_in(outer)
        if col < 0 or row < 0 or col + self.width > outer.width or row + self.height > outer.height:
            raise GridMismatch(f"{self} is not inside {outer}")
        return (slice(row, row + self.height), slice(col, col + self.width))
