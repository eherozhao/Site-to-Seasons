"""Sprites for the viewer's sun scrubber.

``pack_shade`` turns a site's hourly shade masks into one palette PNG a month
(``scrub/shade_mMM.png``, 06:00-20:00 stacked top to bottom) and
``scrub/scrub.json`` with the corners, the hours and each frame's sun azimuth
and altitude from the mask tags. s2s.viewer.stage calls it.
"""

from __future__ import annotations

import json
from pathlib import Path

SCRUB_DIR = "scrub"
SCRUB_JSON = "scrub/scrub.json"
HOURS = tuple(range(6, 21))  # the shade step's Hour range
MONTHS = tuple(range(1, 13))
SUN_RGBA = (255, 255, 255, 0)  # direct sun: clear, so the sun-hours map shows through
SHADE_RGBA = (8, 12, 40, 165)  # shade: a translucent dark blue laid over the sun-hours map
SCRUB_BUDGET = 5 * 1024 * 1024  # bytes a site may spend on sprites


def mask_name(month: int, hour: int) -> str:
    return f"shade_m{month:02d}_h{hour:02d}.tif"


def sprite_name(month: int) -> str:
    return f"shade_m{month:02d}.png"


PALETTE = ((0, 0, 0, 0), SHADE_RGBA, SUN_RGBA)  # index 0 no surface, 1 shade, 2 direct sun


def palette_index(mask):
    """(rows, cols) uint8 shade mask (1 sun, 0 shade, 255 no surface) -> palette indices."""
    import numpy as np

    out = np.zeros(mask.shape, dtype=np.uint8)
    out[mask == 0] = 1
    out[mask == 1] = 2
    return out


def write_palette_png(path: Path, idx, palette=PALETTE) -> None:
    """An 8-bit palette PNG with a tRNS chunk (stdlib zlib): a quarter of RGBA's
    bytes, and zlib level 6 because level 9 is very slow on these masks."""
    import struct
    import zlib

    h, w = idx.shape
    raw = b"".join(b"\x00" + idx[r].tobytes() for r in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    plte = b"".join(bytes(c[:3]) for c in palette)
    trns = bytes(c[3] for c in palette)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 3, 0, 0, 0))
                           + chunk(b"PLTE", plte) + chunk(b"tRNS", trns) + chunk(b"IDAT", zlib.compress(raw, 6))
                           + chunk(b"IEND", b""))


def pack_shade(out: str | Path, shade_dir: str | Path | None = None) -> dict | None:
    """Pack ``out/shade/`` into one sprite a month and ``scrub/scrub.json``.

    A month is kept only when all 15 of its masks are there; with no month
    complete nothing is written and None is returned (the page then hides
    the scrubber). Frames are stacked top to bottom, 06:00 first."""
    import numpy as np
    import rasterio

    from s2s import summarize
    from s2s.grid import Grid

    out = Path(out)
    src = Path(shade_dir) if shade_dir else out / "shade"
    if not src.is_dir():
        return None
    done = out / SCRUB_JSON
    masks = list(src.glob("shade_m*_h*.tif"))
    if done.is_file() and masks and done.stat().st_mtime >= max(p.stat().st_mtime for p in masks):
        meta = json.loads(done.read_text())
        if meta.get("colours") == _colours():  # up to date: neither the masks nor the palette changed
            meta["bytes"] = scrub_bytes(out)
            return meta
    months, sun, tz, grid = [], {}, None, None
    for m in MONTHS:
        paths = [src / mask_name(m, h) for h in HOURS]
        if not all(p.is_file() for p in paths):
            continue
        frames, angles = [], []
        for p in paths:
            with rasterio.open(p) as ds:
                frames.append(ds.read(1))
                tags = ds.tags()
            if grid is None:
                grid = Grid.from_raster(p)
                tz = tags.get("TIMEZONE")
            angles.append([round(float(tags.get("SUN_AZIMUTH", "nan")), 1),
                           round(float(tags.get("SUN_ELEVATION", "nan")), 1)])
        if len({f.shape for f in frames}) != 1:
            raise ValueError(f"month {m}: shade masks differ in size")
        d = out / SCRUB_DIR
        d.mkdir(parents=True, exist_ok=True)
        write_palette_png(d / sprite_name(m), palette_index(np.concatenate(frames, axis=0)))
        months.append(m)
        sun[str(m)] = angles
    if not months:
        return None
    meta = {
        "months": months,
        "hours": list(HOURS),
        "width": grid.width,
        "height": grid.height,
        "frames": len(HOURS),
        "corners_lonlat": summarize.corners_lonlat(grid),
        "timezone": tz,
        "day": 15,
        "images": {str(m): sprite_name(m) for m in months},
        "sun": sun,
        "colours": _colours(),
    }
    (out / SCRUB_JSON).write_text(json.dumps(meta) + "\n")
    meta["bytes"] = scrub_bytes(out)
    return meta


def _colours() -> dict:
    return {"sun": list(SUN_RGBA), "shade": list(SHADE_RGBA)}


def scrub_bytes(out: str | Path) -> int:
    d = Path(out) / SCRUB_DIR
    return sum(p.stat().st_size for p in d.iterdir() if p.is_file()) if d.is_dir() else 0
