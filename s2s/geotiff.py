"""A small GeoTIFF reader in numpy and the standard library.

Blender's bundled Python has numpy but not rasterio or GDAL, and scene.py
must read the terrain step's dem.tif / dsm.tif / dsm_occluders.tif inside Blender. This
reads what The terrain step writes and a little more: one band, strips or tiles, no
compression or Deflate, predictor 1, 2 or 3, integer or float samples, and a
north-up geotransform from ModelPixelScale + ModelTiepoint. Anything else
raises UnsupportedTiff rather than returning wrong numbers.
"""

from __future__ import annotations

import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from s2s.grid import Grid

_TYPES = {1: "B", 2: "s", 3: "H", 4: "I", 6: "b", 8: "h", 9: "i", 11: "f", 12: "d", 16: "Q", 17: "q"}
_DEFLATE = (8, 32946)


class UnsupportedTiff(ValueError):
    """The file uses a TIFF feature this reader does not implement."""


@dataclass(frozen=True)
class Raster:
    array: np.ndarray  # float32, (rows, cols); nodata cells keep their value
    grid: Grid
    nodata: float | None
    metadata: dict = None  # type: ignore[assignment]  # GDAL dataset tags (GDAL_METADATA), e.g. TIMEZONE

    def __post_init__(self):
        if self.metadata is None:
            object.__setattr__(self, "metadata", {})

    def masked(self) -> np.ndarray:
        """The band with nodata cells set to NaN."""
        if self.nodata is None:
            return self.array
        return np.where(self.array == self.nodata, np.nan, self.array).astype(np.float32)


def _read_ifd(buf: bytes, bo: str) -> dict[int, tuple]:
    (offset,) = struct.unpack_from(bo + "I", buf, 4)
    (count,) = struct.unpack_from(bo + "H", buf, offset)
    tags: dict[int, tuple] = {}
    for i in range(count):
        tag, typ, n, value = struct.unpack_from(bo + "HHI4s", buf, offset + 2 + 12 * i)
        fmt = _TYPES.get(typ)
        if fmt is None:
            continue
        size = struct.calcsize(fmt) * n
        data = value if size <= 4 else buf[struct.unpack(bo + "I", value)[0] :][:size]
        if fmt == "s":
            tags[tag] = (data[:n].rstrip(b"\0").decode("ascii", "replace"),)
        else:
            tags[tag] = struct.unpack(bo + fmt * n, data[:size])
    return tags


def _dtype(tags: dict, bo: str) -> np.dtype:
    bits = tags.get(258, (1,))[0]
    fmt = tags.get(339, (1,))[0]
    kind = {1: "u", 2: "i", 3: "f"}.get(fmt)
    if kind is None or bits not in (8, 16, 32, 64):
        raise UnsupportedTiff(f"sample format {fmt} with {bits} bits")
    return np.dtype(f"{bo}{kind}{bits // 8}")


def _undo_predictor(raw: bytes, predictor: int, dtype: np.dtype, shape) -> np.ndarray:
    rows, cols = shape
    if predictor == 1:
        return np.frombuffer(raw, dtype=dtype, count=rows * cols).reshape(rows, cols)
    if predictor == 2:
        if dtype.kind == "f":
            raise UnsupportedTiff("predictor 2 on floating-point samples")
        a = np.frombuffer(raw, dtype=dtype, count=rows * cols).reshape(rows, cols)
        return np.cumsum(a, axis=1, dtype=dtype)
    if predictor == 3:
        n = dtype.itemsize
        b = np.frombuffer(raw, dtype=np.uint8, count=rows * cols * n).reshape(rows, cols * n)
        b = np.cumsum(b, axis=1, dtype=np.uint8)
        # Each row holds the samples' bytes as planes, most significant first.
        b = b.reshape(rows, n, cols).transpose(0, 2, 1).copy()
        return b.view(np.dtype(">" + dtype.str[1:])).reshape(rows, cols)
    raise UnsupportedTiff(f"predictor {predictor}")


def _geokeys(tags: dict) -> dict[int, int]:
    d = tags.get(34735)
    if not d:
        return {}
    keys = {}
    for i in range(d[3]):
        key, loc, _count, value = d[4 + 4 * i : 8 + 4 * i]
        if loc == 0:
            keys[key] = value
    return keys


def _grid(tags: dict, width: int, height: int) -> Grid:
    if 34264 in tags:
        raise UnsupportedTiff("ModelTransformation (rotated or sheared rasters)")
    try:
        sx, sy, _ = tags[33550]
        i, j, _k, x, y, _z = tags[33922][:6]
    except KeyError:
        raise UnsupportedTiff("no ModelPixelScale / ModelTiepoint georeferencing") from None
    if abs(sx - sy) > 1e-9 * sx:
        raise UnsupportedTiff(f"non-square pixels {sx} x {sy}")
    keys = _geokeys(tags)
    x0, y0 = x - i * sx, y + j * sy
    if keys.get(1025) == 2:  # RasterPixelIsPoint: tiepoint is a cell centre
        x0, y0 = x0 - sx / 2, y0 + sy / 2
    code = keys.get(3072) or keys.get(2048)
    crs = f"EPSG:{code}" if code else ""
    return Grid(x0=x0, y0=y0, width=width, height=height, pixel=sx, crs=crs)


def read(path: str | Path) -> Raster:
    """Band 1 of a GeoTIFF as float32 with its grid and nodata value."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: no such raster")
    buf = path.read_bytes()
    bo = {b"II": "<", b"MM": ">"}.get(buf[:2])
    if bo is None:
        raise UnsupportedTiff(f"{path}: not a TIFF")
    magic = struct.unpack_from(bo + "H", buf, 2)[0]
    if magic != 42:
        raise UnsupportedTiff(f"{path}: BigTIFF or unknown variant ({magic})")
    tags = _read_ifd(buf, bo)
    width, height = tags[256][0], tags[257][0]
    if tags.get(277, (1,))[0] != 1:
        raise UnsupportedTiff(f"{path}: more than one sample per pixel")
    compression = tags.get(259, (1,))[0]
    if compression not in (1, *_DEFLATE):
        raise UnsupportedTiff(f"{path}: compression {compression} (only none and Deflate)")
    predictor = tags.get(317, (1,))[0]
    dtype = _dtype(tags, bo)

    if 322 in tags:
        bw, bh = tags[322][0], tags[323][0]
        offsets, counts = tags[324], tags[325]
    else:
        bw, bh = width, tags.get(278, (height,))[0]
        offsets, counts = tags[273], tags[279]
    across = -(-width // bw)
    out = np.empty((height, width), dtype=np.float32)
    for n, (off, cnt) in enumerate(zip(offsets, counts)):
        r0, c0 = (n // across) * bh, (n % across) * bw
        rows = min(bh, height - r0) if 322 not in tags else bh
        raw = buf[off : off + cnt]
        if compression in _DEFLATE:
            raw = zlib.decompress(raw)
        block = _undo_predictor(raw, predictor, dtype, (rows, bw))
        h, w = min(bh, height - r0), min(bw, width - c0)
        out[r0 : r0 + h, c0 : c0 + w] = block[:h, :w]

    nodata = None
    if 42113 in tags:
        text = tags[42113][0].strip()
        nodata = float(text) if text else None
    return Raster(array=out, grid=_grid(tags, width, height), nodata=nodata, metadata=gdal_metadata(tags))


_ITEM = re.compile(r'<Item name="([^"]+)"(?P<attrs>[^>]*)>(.*?)</Item>', re.S)
_XML = {"&lt;": "<", "&gt;": ">", "&quot;": '"', "&apos;": "'", "&amp;": "&"}


def gdal_metadata(tags: dict) -> dict[str, str]:
    """Dataset-level items of the GDAL_METADATA tag (42112), as rasterio's
    ``update_tags`` writes them; band-level items are left out."""
    text = (tags.get(42112) or ("",))[0]
    out = {}
    for m in _ITEM.finditer(text):
        if "sample=" in m.group("attrs"):
            continue
        value = m.group(3)
        for k, v in _XML.items():
            value = value.replace(k, v)
        out[m.group(1)] = value
    return out
