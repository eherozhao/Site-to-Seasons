# Third-party notices

The code in this repository is licensed under the Apache License 2.0 (see
`LICENSE`). The items below have their own terms.

## Included in this repository

| Item | Where | Terms |
|---|---|---|
| deck.gl 9.4.2 | `viewer/vendor/` | MIT, copyright Vis.gl contributors (`viewer/vendor/deck.gl-LICENSE`) |
| OpenStreetMap extract (two buildings, test data) | `tests/fixtures/context/recorded.json` | Open Database License 1.0, © OpenStreetMap contributors, https://www.openstreetmap.org/copyright |
| City of Vancouver and Province of British Columbia extracts (test data) | `tests/fixtures/context/`, `tests/fixtures/lookup_cities/` | Contains information licensed under the Open Government Licence - Vancouver and the Open Government Licence - British Columbia |
| King County, City of Seattle, City of Austin and TCAD extracts (test data) | `tests/fixtures/` | Public open data; sources and attributions in `data/README.md` |
| USGS 3DEP LiDAR extract (test data) | `tests/fixtures/tile.laz` and the rasters made from it | Public domain |

The tree models in `assets/plants/` were generated with Blender's Sapling Tree
Gen add-on (GPL-2.0-or-later). The add-on is not included.

## Downloaded when you ask for them, not included

| Item | Command | Terms |
|---|---|---|
| Sand3D Nature plant and rock models, by Sandflow | `python -m s2s.sand3d fetch` | CC BY 4.0. Credit "Sand3D by Sandflow" when you share images made with them |
| RealVisXL V5.0 | `python -m s2s.stylize fetch` | CreativeML Open RAIL++-M, which restricts some uses |
| ControlNet Union SDXL 1.0 ProMax | `python -m s2s.stylize fetch` | Apache-2.0 |

## Software it runs with

PDAL, rasterio, Shapely, NumPy, scikit-image and PyTorch (BSD-style); pyproj,
PyYAML and pytest (MIT); Pillow (MIT-CMU); diffusers, transformers, accelerate
and safetensors (Apache-2.0).

Blender is GPL-3.0-or-later as distributed. Some scripts here run inside Blender
and use its Python API. Apache-2.0 is compatible with GPL version 3.
