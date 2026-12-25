# Site to Seasons

**[See the live site](https://eherozhao.github.io/Site-to-Seasons/)**: five
Seattle sites with sun maps, planting plans, seasonal renders and 3D views. The
renders there are plain Blender, without the optional SDXL step.

Site to Seasons turns a street address into a planting plan. It finds the
parcel, builds its terrain from public LiDAR, works out how much sun every half
metre of ground gets, draws a planting plan led by that sun, and renders the
garden through four seasons at years 0, 3 and 10.

The live site shows five finished Seattle examples. To try your own address, run
the code on your machine (see [Set up](#set-up)). Seattle is the tested city;
the code also has data sources for Austin and Vancouver BC, but those are
experimental.

It answers two questions about a real piece of ground: *will it be too shady?*
and *what will it look like when it fills in?*

The code runs on your own machine. The input data is public and needs no API
keys.

## How it works

| Step | What it does | Tasks per site |
|---|---|---|
| Look up | Geocode the address, fetch the parcel, clip the LiDAR (`s2s.lookup`) | |
| Terrain | LiDAR points to ground and surface rasters on a 0.5 m grid (`s2s.terrain`) | |
| Prepare | Building footprints, a planting plan, and the Blender scene (`s2s.prepare`) | 1 |
| Shade | Ray-march one shadow mask per month and hour, 06:00 to 20:00 (`s2s.shade`) | 180 |
| Summarize | Monthly and annual sun-hours maps (`s2s.summarize`) | 1 |
| Render | Colour and depth, four seasons at three ages (`s2s.render_task`) | 12 |
| Stylize (optional) | SDXL makes each render more realistic; ControlNet holds it to the render's depth and edges (`s2s.stylize`) | 12 |
| 3D view (optional) | The Blender scene as an interactive model on the site's page (`s2s.export3d`) | |

Each step is a separate command that reads and writes files, so any of them can
be run by hand or moved to a job scheduler. `s2s.pipeline` runs them from Terrain
to Stylize, in order, on one machine.

The neighbourhood is part of the scene. City footprints are extruded to the
height the LiDAR measured, and street trees are found as peaks in the canopy
height model, so the shade comes from what really stands there.

## Set up

PDAL comes from conda-forge:

```
micromamba create -y -p ~/.local/envs/s2s -f environment.yml
export PATH=~/.local/envs/s2s/bin:$PATH
python scripts/fetch_data.py        # one-time download of two sites into data/raw/
python -m pytest                    # no network, no Blender
```

Rendering needs [Blender 4.2 LTS](https://www.blender.org/download/lts/4-2/).
If `blender` is not on your PATH, point to it:

```
export S2S_BLENDER=/path/to/blender
```

## Run one site

```
python -m s2s.pipeline              # the example site: the Amazon Spheres block in Seattle
python -m s2s.viewer --serve        # open http://127.0.0.1:8000/
```

Without Blender, `--no-render` still makes the sun maps and the planting plan.

The defaults are quick, small renders. For finished images use
`--samples 64 --percent 100`.

For any other address, look it up first, which downloads its parcel, LiDAR,
building footprints and streets:

```
python -m s2s.lookup --address "219 2nd Ave S, Seattle"      # also --city austin, --city vancouver
python -m s2s.pipeline --address "219 2nd Ave S, Seattle" --terrain build/waterfall --output output/waterfall
python -m s2s.viewer --address "219 2nd Ave S, Seattle" --output output/waterfall --serve
```

The viewer is a static page. To serve a folder that is already built:

```
python -m http.server --bind 127.0.0.1 -d output 8000
```

### Realistic frames with SDXL and ControlNet

```
pip install torch diffusers transformers accelerate safetensors
python -m s2s.pipeline --stylize
```

This needs a CUDA GPU with 16 GB of memory, and downloads 9.5 GB of model files
once (each is pinned and checked against its SHA-256).

Blender decides the geometry, the sun and where every plant goes. SDXL starts
from the render and only changes how it looks. ControlNet, guided by the depth
pass and the render's edges, keeps it close to the original.

`s2s.stylize_sweep` measures how close, as the share of the render's edges that
still have an edge within 3 pixels afterwards. On three test frames at the
default settings (strength 0.6, edges 0.5, depth 0.6), 88 to 96% survived.
Two limits are worth knowing:

* Edge survival alone can mislead. At higher strength the model turned an Austin
  street into a beach, and 84 to 89% of the edges still survived. The reverse
  measure, how many of the new image's edges were in the render, is what drops.
* Results vary. Dense planting gains real texture; sparse planting still looks
  like a render.

## Run many sites

```
python -m s2s.batch run             # every line of batch/sites.txt
python -m s2s.serve                 # the ranking, with an address bar: http://127.0.0.1:8010/
```

`s2s.batch` ranks the sites by growing-season sun and writes a page for each one.
An interrupted run picks up where it stopped. `s2s.serve` adds a box for typing
new addresses: the plan appears in about a minute, and the renders follow.

`s2s.viewer --serve` and `s2s.serve` listen on 127.0.0.1 only.

### Put the results on a website

```
python -m s2s.publish --city seattle --zip     # writes _site/ and _site.zip
```

This makes a small static copy of the finished sites for GitHub Pages or any web
host. It includes only the sites in `batch/sites.txt`, turns the renders into
JPEGs, and leaves out the address bar, which needs `s2s.serve`.

The live site is built on GitHub Actions by `.github/workflows/site.yml`: five
Seattle sites at 32 samples and 75% size, with the Sand3D plants and the 3D
views, saved to the `gh-pages` branch. It runs when that file changes or by hand
from the Actions tab, and takes about 30 minutes. Other changes, page text
included, show on the live site after the next run.

## Optional 3D plant models

By default plants are procedural, with five generated tree models. For more
detailed plants from the open [Sand3D](https://github.com/Sandflow-ai/sand3d)
dataset (822 MB, CC BY 4.0):

```
python -m s2s.sand3d fetch
python -m s2s.sand3d bake --blender "${S2S_BLENDER:-blender}"
```

Later runs use them automatically.

## Optional 3D view

```
python -m s2s.export3d --site seattle/<parcel>      # or --all; uses Blender
```

This adds an interactive 3D tab to the page of a site that `s2s.batch` has
built.

## Change the design

* `plants/categories.yaml`: plant sizes, growth curves and seasonal colours.
* `plants/styles/*.yaml`: planting styles. Seattle and Vancouver use a Pacific
  Northwest woodland garden, Austin a dry Texas garden. No city uses
  `meadow`; it is there to try.
* `plans/demo.geojson`: a finished example plan. Pass your own with `--plan`.

## Limits

* Three cities only. `s2s/sources.py` has one entry per city; a new one needs a
  geocoder, a parcel layer and LiDAR.
* The scene shows the year the data was surveyed, not today's street. Seattle's
  LiDAR is from 2021, Austin's from 2017 and Vancouver's from 2025 where
  available.
* The planting plan is a starting point, not professional landscape advice.

## Data and credits

`data/README.md` lists every source with its licence and checksum. In short:

* Parcels, footprints and streets: King County, City of Seattle, City of Austin,
  TCAD and City of Vancouver open data; OpenStreetMap contributors (ODbL) where a
  city layer is missing.
* LiDAR: USGS 3DEP (public domain) and LidarBC (Open Government Licence - British
  Columbia).
* Plant and rock models: Sand3D by Sandflow, CC BY 4.0. Tree models: generated
  with Blender's Sapling Tree Gen.
* Models for the SDXL step: RealVisXL V5.0 (CreativeML Open RAIL++-M) and
  ControlNet Union SDXL (Apache-2.0). They are downloaded, not included.
* Map drawing: deck.gl (MIT), included in `viewer/vendor/`.

## License

Apache License 2.0; see `LICENSE`. Bundled and downloaded third-party items keep
their own terms, listed in `THIRD_PARTY_NOTICES.md`.
