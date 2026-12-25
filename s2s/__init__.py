"""Site to Seasons: Seattle address to terrain, sun budget and seasonal renders."""

import os
import sys
from pathlib import Path


def _point_proj_at_this_env() -> None:
    # PDAL and rasterio from conda-forge find proj.db through PROJ_DATA, which
    # only `conda activate` sets. Set it when Python runs straight from the env.
    if os.environ.get("PROJ_DATA") or os.environ.get("PROJ_LIB"):
        return
    proj = Path(sys.prefix) / "share" / "proj"
    if (proj / "proj.db").is_file():
        os.environ["PROJ_DATA"] = str(proj)


_point_proj_at_this_env()
