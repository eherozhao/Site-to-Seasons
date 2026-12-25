"""Blank-render check.

A render is blank when its pixel values barely vary: the camera faces or
stands inside a wall, so the frame is one flat grey. The measure is the
standard deviation of every red, green and blue value of the PNG (0-255).
Real renders measure 13-55; the flat frames of austin/0105001001 measure
4.3-5.6 and Waterfall Garden Park's 5.2-9.4. ``BLANK_STD`` sits between them.

The camera check adds the **near-wall check**: a render can vary enough to pass the
blank check and still be mostly one wall (a pale house
front 5.5 m away and a blurred tree). render_task.py writes the share of its
frame that meets a building or the LiDAR surface within 8 m
(``render_<season>_y<years>.json``); ``near_wall`` reads them. A site whose
renders predate it gets the plan camera's share from its geometry instead
(s2s.viewpoint), marked ``source: "plan camera"``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

BLANK_STD = 10.0
NEAR_WALL_MAX = 0.35  # s2s.viewpoint.NEAR_WALL_MAX: more of the frame than this is a near wall: check "fail"


def render_std(path: str | Path) -> float:
    import rasterio

    with rasterio.open(path) as r:
        a = r.read(indexes=list(range(1, min(3, r.count) + 1)))
    return float(np.asarray(a, np.float64).std())


def is_blank(path: str | Path, threshold: float = BLANK_STD) -> bool:
    return render_std(path) < threshold


def blank_renders(out: str | Path, threshold: float = BLANK_STD) -> list[dict]:
    """Every ``render/*.png`` under ``out`` below ``threshold``, with its std."""
    import warnings

    out = Path(out)
    found = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # rasterio: a PNG has no georeferencing
        for p in sorted((out / "render").glob("*.png")):
            try:
                sd = render_std(p)
            except Exception:  # noqa: BLE001 - rasterio.errors.RasterioIOError: not an image
                found.append({"file": p.relative_to(out).as_posix(), "std": None})
                continue
            if sd < threshold:
                found.append({"file": p.relative_to(out).as_posix(), "std": round(sd, 1)})
    return found


def near_wall(out: str | Path, fallback: float | None = None, threshold: float = NEAR_WALL_MAX) -> dict | None:
    """The near-wall share of a site's renders: the most of any
    ``render/render_*.json`` (the camera is the same in all twelve), else
    ``fallback`` (the plan camera's share), else None. ``check`` is "fail"
    over ``threshold``."""
    import json

    shares = []
    for p in sorted((Path(out) / "render").glob("render_*.json")):
        try:
            shares.append(float(json.loads(p.read_text())["nearWallShare"]))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    if shares:
        share, source = max(shares), "render"
    elif fallback is not None:
        share, source = float(fallback), "plan camera"
    else:
        return None
    return {"share": round(share, 3), "source": source, "max": threshold,
            "check": "fail" if share > threshold else "ok"}
