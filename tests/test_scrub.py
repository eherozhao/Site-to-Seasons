"""s2s.scrub: the sun scrubber's shade sprites. Tiny rasters, no Blender, no network."""

from __future__ import annotations

import json
import shutil
import struct
import zlib
from pathlib import Path

from s2s import scrub, viewer

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures"
PARCEL = FIXTURES / "parcel_spheres.geojson"


def _masks(d: Path, months=(6,), size=(6, 5)) -> None:
    """Shade masks as s2s.shade writes them, over the fixture parcel, EPSG:2926."""
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    d.mkdir(parents=True, exist_ok=True)
    h, w = size
    for m in months:
        for hr in scrub.HOURS:
            a = np.ones((h, w), dtype=np.uint8)
            a[:, : (hr - 6) % w] = 0  # the shadow grows west to east through the day
            a[0, 0] = 255
            with rasterio.open(d / scrub.mask_name(m, hr), "w", driver="GTiff", dtype="uint8", count=1, width=w,
                               height=h, crs="EPSG:2926", transform=from_origin(1269000, 228000, 1.6404, 1.6404),
                               nodata=255) as ds:
                ds.write(a, 1)
                ds.update_tags(TIMEZONE="America/Los_Angeles", SUN_AZIMUTH=f"{60 + 15 * (hr - 6):.4f}",
                               SUN_ELEVATION=f"{hr * 2.0:.4f}")


def _png_rows(path: Path) -> tuple[int, int, int, list[bytes]]:
    b = path.read_bytes()
    assert b[:8] == b"\x89PNG\r\n\x1a\n"
    i, idat, ihdr = 8, b"", None
    while i < len(b):
        n = struct.unpack(">I", b[i:i + 4])[0]
        kind, data = b[i + 4:i + 8], b[i + 8:i + 8 + n]
        if kind == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", data)
        if kind == b"IDAT":
            idat += data
        i += 12 + n
    w, h, depth, colour = ihdr[:4]
    raw = zlib.decompress(idat)
    rows = [raw[r * (w + 1) + 1:(r + 1) * (w + 1)] for r in range(h)]
    return w, h, colour, rows


# ---------------------------------------------------------------- sun scrubber sprites


def test_pack_shade_stacks_a_months_15_hours_top_to_bottom(tmp_path: Path) -> None:
    out = tmp_path / "site"
    _masks(out / "shade", months=(6, 12))
    meta = scrub.pack_shade(out)
    assert meta["months"] == [6, 12] and meta["hours"] == list(range(6, 21)) and meta["frames"] == 15
    assert (meta["width"], meta["height"]) == (5, 6) and meta["timezone"] == "America/Los_Angeles"
    assert meta["sun"]["6"][0] == [60.0, 12.0] and meta["sun"]["6"][14] == [270.0, 40.0]
    assert len(meta["corners_lonlat"]) == 4
    w, h, colour, rows = _png_rows(out / "scrub" / "shade_m06.png")
    assert (w, h, colour) == (5, 6 * 15, 3)  # one palette PNG, 15 frames high
    assert rows[0] == bytes([0, 2, 2, 2, 2])  # 06:00: no surface, then sun
    assert rows[6 * 3 + 1] == bytes([1, 1, 1, 2, 2])  # 09:00, row 1: three columns of shade
    assert json.loads((out / scrub.SCRUB_JSON).read_text())["images"] == {"6": "shade_m06.png", "12": "shade_m12.png"}


def _contrast(a, b) -> float:
    def lum(rgb):
        lin = [(c / 255) / 12.92 if c / 255 <= 0.04045 else ((c / 255 + 0.055) / 1.055) ** 2.4 for c in rgb[:3]]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    la, lb = lum(a), lum(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def test_the_shadow_is_a_translucent_dark_blue_and_sun_is_left_clear() -> None:
    """The scrubber draws the shadow over the colour map, so sun shows the
    map's own colours and shade darkens it at both ends of the ramp."""
    from s2s import summarize

    r, g, b, a = scrub.SHADE_RGBA
    assert b > r and b > g and max(r, g, b) <= 64  # dark blue
    assert 120 <= a <= 200  # translucent: the ramp reads through
    assert scrub.SUN_RGBA[3] == 0  # no warm wash
    assert scrub.PALETTE[2][3] == 0 and scrub.PALETTE[0][3] == 0
    stops = [c for _, c in summarize.COLOUR_STOPS]

    def over(base):
        return [x * (1 - a / 255) + y * a / 255 for x, y in zip(base, (r, g, b))]

    assert _contrast(stops[-1], over(stops[-1])) >= 4.5  # full sun, yellow
    assert _contrast(stops[2], over(stops[2])) >= 3  # middle of the ramp
    assert _contrast(stops[0], over(stops[0])) >= 1.15  # deep blue: as dark as an overlay gets it


def test_a_palette_change_repacks_sprites_even_when_the_masks_are_older(tmp_path: Path) -> None:
    out = tmp_path / "site"
    _masks(out / "shade")
    scrub.pack_shade(out)
    meta = json.loads((out / scrub.SCRUB_JSON).read_text())
    meta["colours"] = {"sun": [255, 196, 84, 46], "shade": [6, 10, 28, 178]}  # the pre-Unit-20 palette
    (out / scrub.SCRUB_JSON).write_text(json.dumps(meta))
    assert scrub.pack_shade(out)["colours"] == {"sun": list(scrub.SUN_RGBA), "shade": list(scrub.SHADE_RGBA)}
    b = (out / "scrub" / "shade_m06.png").read_bytes()
    trns = b[b.index(b"tRNS") + 4:b.index(b"tRNS") + 7]
    assert trns == bytes(c[3] for c in scrub.PALETTE)


def test_a_month_with_a_missing_hour_is_left_out_and_no_masks_means_no_scrubber(tmp_path: Path) -> None:
    out = tmp_path / "site"
    _masks(out / "shade", months=(6, 7))
    (out / "shade" / scrub.mask_name(7, 13)).unlink()
    assert scrub.pack_shade(out)["months"] == [6]
    assert scrub.pack_shade(tmp_path / "empty") is None
    assert not (tmp_path / "empty" / scrub.SCRUB_DIR).exists()


def test_a_full_years_sprites_stay_inside_the_site_budget(tmp_path: Path) -> None:
    """A month of 281 x 277 masks (the demo site's size) with noisy shadows, times 12."""
    import numpy as np

    out = tmp_path
    rng = np.random.default_rng(1)
    frames = rng.integers(0, 2, size=(15 * 277, 281), dtype=np.uint8)
    scrub.write_palette_png(out / "big.png", scrub.palette_index(frames))
    assert 12 * (out / "big.png").stat().st_size < scrub.SCRUB_BUDGET


def test_stage_packs_the_sprites_and_viewer_json_names_them(tmp_path: Path) -> None:
    out = tmp_path / "output"
    _masks(out / "shade")
    viewer.stage(out, parcel=PARCEL)
    idx = json.loads((out / "viewer.json").read_text())
    assert idx["scrub"] == scrub.SCRUB_JSON and (out / "scrub" / "shade_m06.png").is_file()
    assert scrub.scrub_bytes(out) < scrub.SCRUB_BUDGET
    for rel in ("demo_lib.js", "compare.js", "compare.css"):
        assert (out / rel).is_file(), rel
    shutil.rmtree(out / "shade")
    viewer.stage(out, parcel=PARCEL)  # the masks are gone: no stale scrubber
    assert json.loads((out / "viewer.json").read_text())["scrub"] is None and not (out / "scrub").exists()
