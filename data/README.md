# Data

Input data is downloaded once into `data/raw/` (git-ignored); after that the
pipeline works offline.

```
micromamba create -y -p ~/.local/envs/s2s -f environment.yml
~/.local/envs/s2s/bin/python scripts/fetch_data.py      # parcels + LiDAR, ~1 min
~/.local/envs/s2s/bin/python scripts/make_fixtures.py   # re-cut tests/fixtures/
```

Downloaded 2026-12-02 by `scripts/fetch_data.py`.

## Sites

| Site | Address | King County PIN | Parcel area | Files |
|---|---|---|---|---|
| `spheres` (demo) | 2111 7TH AVE, Seattle, WA 98121 | 0660000220 | 1,808 m² | `data/raw/parcel.geojson`, `data/raw/tile.laz` |
| `denny_park` (fallback, `S2S_SITE=denny_park`) | 100 DEXTER AVE N, Seattle, WA 98109 | 1991201077 | 18,723 m² | `data/raw/denny_park/parcel.geojson`, `data/raw/denny_park/tile.laz` |

The demo address resolves to parcel 0660000220, the north-west part of the
Spheres block (the parcel that holds the address point), not the whole block.
In the LiDAR, 41% of its 1 m cells stand more than 2 m above ground and the
rest is open plaza, so the fallback is not needed; it is downloaded anyway.

## Looked-up sites

`python -m s2s.lookup --address "..."` caches any other King County address
in `data/raw/sites/<PIN>/` (`parcel.geojson`, `tile.laz`, `site.json`; the
sha256 of both files is in `site.json`). A fixed site whose files are not in
`data/raw/` resolves to its cached copy when there is one. Tests replay the
locator and parcel responses in `tests/fixtures/lookup/`, recorded by
`scripts/record_lookup_fixtures.py`.

## Cities

`s2s/sources.py` holds one row per city: geocoder, parcel layer, LiDAR, CRS,
time zone and planting style. `python -m s2s.lookup --city <city>` caches a
site in `data/raw/sites/<PIN>/` (Seattle) or `data/raw/sites/<city>-<PIN>/`
(Austin, Vancouver). Tests replay the Austin and Vancouver responses in
`tests/fixtures/lookup_cities/`, recorded by `scripts/record_city_fixtures.py`.

| City | CRS | Time zone | Style | PIN |
|---|---|---|---|---|
| Seattle | EPSG:2926 | America/Los_Angeles | `pnw_woodland` | King County PIN |
| Austin | EPSG:2277 | America/Chicago | `hill_country` | TCAD parcel ID (PID_10) |
| Vancouver | EPSG:26910 | America/Los_Angeles | `pnw_woodland` | City of Vancouver site_id |

| City | Data | Source | Licence |
|---|---|---|---|
| Seattle | Address → point | King County address locator (KingCo_ParcelAddress_locator) (`https://gismaps.kingcounty.gov/arcgis/rest/services/Address/KingCo_ParcelAddress_locator/GeocodeServer/findAddressCandidates`) | King County GIS open data; attribution: King County GIS Center |
| Seattle | Parcel polygon | King County parcels (KingCo_Parcels layer 0) (`https://gismaps.kingcounty.gov/arcgis/rest/services/Property/KingCo_Parcels/MapServer/0/query`) | King County GIS open data; attribution: King County GIS Center and King County Assessor's Office |
| Seattle | LiDAR | USGS 3DEP WA_KingCo_1_2021 (King County 2021 LiDAR) (`https://s3-us-west-2.amazonaws.com/usgs-lidar-public/WA_KingCo_1_2021/ept.json`) | Public domain (USGS 3D Elevation Program) |
| Austin | Address → point | City of Austin address locator (Geocode/COA_Locator) (`https://maps.austintexas.gov/arcgis/rest/services/Geocode/COA_Locator/GeocodeServer/findAddressCandidates`) | City of Austin public GIS service; no licence stated, used for lookup only (no data redistributed) |
| Austin | Parcel polygon | Travis Central Appraisal District parcels (EXTERNAL_tcad_parcel, published by the City of Austin) (`https://services.arcgis.com/0L95CJ0VTaxqcmED/ArcGIS/rest/services/EXTERNAL_tcad_parcel/FeatureServer/0/query`) | TCAD parcel data published by City of Austin Communications and Technology Management; for informational purposes, no warranty; attribution: Travis Central Appraisal District |
| Austin | LiDAR | USGS 3DEP TX_Central_B1_2017 (Texas Central LiDAR 2017) (`https://s3-us-west-2.amazonaws.com/usgs-lidar-public/USGS_LPC_TX_Central_B1_2017_LAS_2019/ept.json`) | Public domain (USGS 3D Elevation Program) |
| Vancouver | Address → point | BC Address Geocoder (DataBC) (`https://geocoder.api.gov.bc.ca/addresses.json`) | Open Government Licence - British Columbia; attribution: Province of British Columbia (DataBC) |
| Vancouver | Parcel polygon | City of Vancouver open data, property-parcel-polygons (`https://opendata.vancouver.ca/api/explore/v2.1/catalog/datasets/property-parcel-polygons/records`) | Open Government Licence - Vancouver; attribution: City of Vancouver |
| Vancouver | LiDAR | LidarBC point cloud tiles (Province of British Columbia, 2025 acquisition where available) (`https://services6.arcgis.com/ubm4tcTYICKBpist/arcgis/rest/services/LiDAR_BC_S3_Public/FeatureServer/4/query`) | Open Government Licence - British Columbia; attribution: Province of British Columbia (LidarBC) |

Notes:

* Austin: the TCAD parcels are the City of Austin's republished copy of the
  Travis Central Appraisal District layer, queried at the locator's point in
  EPSG:2277 (NAD83 / Texas Central, US survey feet). LiDAR is the 2017 USGS
  3DEP Texas Central acquisition, reprojected EPSG:3857 → EPSG:2277; Z is
  metres NAVD88.
* Vancouver: the City of Vancouver's own `lidar-2022` dataset (Open
  Government Licence - Vancouver) is listed on opendata.vancouver.ca, but
  its download host `webtransfer.vancouver.ca` answers scripted requests with
  HTTP 403 (a browser challenge), so the province's LidarBC tiles are used:
  2025, 8 points/m², classes 1, 2, 7, 12, Z in metres CGVD2013. Each 240 MB
  tile is downloaded once into `data/raw/cache/lidarbc/` and clipped with
  PDAL. The tiles are NAD83(CSRS) / UTM 10N and the parcels come as WGS84
  lon/lat; both are taken as EPSG:26910 without a datum shift, about a metre
  at most.

## Neighbourhood

The render draws the neighbours as buildings, trees and streets instead of
the draped LiDAR surface (`s2s/neighbourhood.py`); the shade pass keeps
using `dsm_occluders.tif` and reads none of this. `s2s.footprints` fetches the
building footprints and street centrelines of the occluder extent (parcel +
310 m) once, after `s2s.lookup` caches a site (or `python -m s2s.footprints
--address ...` for any site, the fixed ones included), into the site's
directory next to `parcel.geojson`: `buildings.geojson`, `streets.geojson`
(both in the site's CRS) and `context.json` (sources, licences, counts, fetch
date and the sha256 of both files). When a city layer fails, OpenStreetMap
stands in. No API keys. `s2s.terrain` also writes `dem_occluders.tif`, the
bare earth on the occluder grid, which the buildings and trees stand on.

| City | Data | Source | Licence |
|---|---|---|---|
| Seattle | Building footprints | City of Seattle Building Outlines 2023 (`https://services.arcgis.com/ZOyb2t4B0UYuYNYH/arcgis/rest/services/Building_Outlines_2023/FeatureServer/0/query`) | City of Seattle open data; no warranty; attribution: City of Seattle |
| Austin | Building footprints | City of Austin building footprints 2017 (UTILITIESCOMMUNICATION_building_footprints_2017) (`https://services.arcgis.com/0L95CJ0VTaxqcmED/ArcGIS/rest/services/UTILITIESCOMMUNICATION_building_footprints_2017/FeatureServer/0/query`) | City of Austin open data (Communications and Technology Management); for informational purposes, no warranty; attribution: City of Austin |
| Vancouver | Building footprints | City of Vancouver Building Footprints 2015 (`https://opendata.vancouver.ca/api/explore/v2.1/catalog/datasets/building-footprints-2015/exports/geojson`) | Open Government Licence - Vancouver; attribution: City of Vancouver |
| Seattle | Street centrelines | City of Seattle Street Network Database (SND) (`https://services.arcgis.com/ZOyb2t4B0UYuYNYH/arcgis/rest/services/Street_Network_Database_SND/FeatureServer/0/query`) | City of Seattle open data; no warranty; attribution: City of Seattle |
| Austin | Street centrelines | City of Austin street centerline (TRANSPORTATION_street_segment) (`https://services.arcgis.com/0L95CJ0VTaxqcmED/ArcGIS/rest/services/TRANSPORTATION_street_segment/FeatureServer/0/query`) | City of Austin open data (Communications and Technology Management); for informational purposes, no warranty; attribution: City of Austin |
| Vancouver | Street centrelines | City of Vancouver public streets (`https://opendata.vancouver.ca/api/explore/v2.1/catalog/datasets/public-streets/exports/geojson`) | Open Government Licence - Vancouver; attribution: City of Vancouver |
| Vancouver | Street centrelines | City of Vancouver lanes (`https://opendata.vancouver.ca/api/explore/v2.1/catalog/datasets/lanes/exports/geojson`) | Open Government Licence - Vancouver; attribution: City of Vancouver |
| Any | Fallback, footprints and streets | OpenStreetMap (Overpass API) (`https://overpass-api.de/api/interpreter`, mirror `https://maps.mail.ru/osm/tools/overpass/api/interpreter`) | Open Database Licence (ODbL) 1.0; attribution: (c) OpenStreetMap contributors |

The footprints date from the layer's survey (Seattle 2023, Austin 2017,
Vancouver 2015). A footprint the LiDAR no longer sees standing is left out;
a building the layer misses keeps its LiDAR surface. Tests replay real
responses for three small boxes in `tests/fixtures/context/recorded.json`
and use the Seattle output over the scene fixture
(`tests/fixtures/context/{buildings,streets}.geojson`), all recorded by
`scripts/make_context_fixtures.py`.

## Sources

| Data | Source | Notes |
|---|---|---|
| Address → PIN | King County GIS, `Address/KingCo_ParcelAddress_locator` GeocodeServer (gismaps.kingcounty.gov) | Score 100 match for both addresses |
| Parcel polygon | King County GIS, `Property/KingCo_Parcels` MapServer layer 0, queried by PIN with `outSR=2926` | EPSG:2926 (NAD83(HARN) / Washington North, US survey feet) |
| LiDAR | USGS 3DEP Entwine Point Tile `WA_KingCo_1_2021` (the 2021 King County acquisition) on the public `usgs-lidar-public` bucket, us-west-2 | Clipped to parcel + 310 m, reprojected EPSG:3857 → EPSG:2926 horizontally. Z is metres as delivered (NAVD88 per 3DEP). Classes present: 1 unclassified, 2 ground, 7 low noise, 18 high noise. About 5.5 points/m². |

Attribution: parcel data © King County, King County GIS Center and King County
Assessor's Office. LiDAR: King County 2021 LiDAR, distributed by USGS 3D
Elevation Program (public domain).

## Checksums (sha256)

Raw downloads (verified by `tests/test_data.py` when present):

```
3f01094a1f324906e97874f8bfac07e9df74a3100f835c8bddfab74827237989  data/raw/parcel.geojson
45207719daeb849416364f1095911f8017c7117c0e1aaa3c05bb320c1bf6ab4b  data/raw/tile.laz
d45af72cb903f9369d132681767a971b9520d3f099ea0485969ad0242c85b7e9  data/raw/denny_park/parcel.geojson
25c6e0801dd170e46d6bed33008f054e369b9c5e6b012b1c6e823161a5806be4  data/raw/denny_park/tile.laz
```

Test fixtures (checked in, cut by `scripts/make_fixtures.py`):

```
83ebcf9a304f84725e1e15e63c7b2c409255e501e20a84cb4d3549516c492b10  tests/fixtures/tile.laz
3f01094a1f324906e97874f8bfac07e9df74a3100f835c8bddfab74827237989  tests/fixtures/parcel_spheres.geojson
0248fe2302686d902d6193e067e4d5aaf85b971faadac97111459fe9f4ff20e9  tests/fixtures/mini_parcel.geojson
d82a601443ff2c5496c9be5ba8abbb3d428d2b657ab7fe6975d177653ab65349  tests/fixtures/terrain/dem.tif
209bb513e50f4bf1e7f3523388bec6a279bbed4ddfe89f04f2b7f0b056ee4c78  tests/fixtures/terrain/dsm.tif
cd043042528f8f3295dcca1b443cef5045678e3625e6f192087d5bce7486ee77  tests/fixtures/terrain/dsm_occluders.tif
3d5f216d4d2aeeca8875b4cc56bd2df1dd61b75eb0472fbbd1853dca0ff308f9  tests/fixtures/terrain/dem_occluders.tif
bb6891df297ffa16c31fa8479663128d791efa58db5738a44cc550d0118b7962  tests/fixtures/context/buildings.geojson
407d9eb53a5102ff546e943305e36d08d2ffa022e2e14f79553070965e3ee385  tests/fixtures/context/streets.geojson
30271570a9fe6dc71e84e1e92851264a86458cdd30d075ce4dcfcb488a446aad  tests/fixtures/context/recorded.json
995c484714f3c7fc78bf98f80a3e51856085610af13226feb7d9fae411492dff  tests/fixtures/mini_plan.geojson
95f479709593cf6702ab1bf845db001d7f7d1d31d049d919fbe2a9c066036a73  tests/fixtures/spheres_open.tif
2f527fa8d2dc0ab7802bfb36b2ee1fd80831a1c508a2bc907d13a9198f81f7e1  tests/fixtures/spheres_sun_growing.tif
```

`tests/fixtures/tile.laz` is a 45 m × 45 m window (16,929 points) over the
north half of the demo parcel, holding the Spheres, street trees, a tower edge
and open plaza. `mini_parcel.geojson` is a synthetic 10 m × 10 m square at its
centre, used to run terrain end to end inside the fixture.

Scene fixtures: `tests/fixtures/terrain/{dem,dsm,dsm_occluders}.tif`
and `dem_occluders.tif` are `s2s.terrain` rasters for `mini_parcel.geojson` with 5 m and 15 m buffers, cut
by `scripts/make_scene_fixtures.py` so the scene tests need no PDAL.
`mini_plan.geojson` is a hand-made planting plan with all six categories, a few
perennial habits (fern, flower, tall grass), one of each hardscape element and
a `persp` viewpoint inside that window.

Plan fixture: `tests/fixtures/spheres_open.tif` is a uint8 mask on
the DEM grid over the whole Spheres parcel (bounding box plus 2 m): 1 where the
parcel is open ground (DSM − DEM < 0.5 m), 0 elsewhere. It is cut from
`python -m s2s.terrain`'s full-parcel `dem.tif` and `dsm.tif` by
`scripts/make_open_ground_fixture.py`, and `tests/test_plan.py` checks every
plant and the `persp` viewpoint of `plans/demo.geojson` against it.

Sun fixture: `tests/fixtures/spheres_sun_growing.tif` is float32 on
the grid of `spheres_open.tif`: the mean of the April-September
`sun_hours_m04.tif` ... `sun_hours_m09.tif` (hours of direct sun a day), cut by
`scripts/make_sun_fixture.py --sun-hours output/sun_hours`.
`scripts/make_demo_plan.py` lays out `plans/demo.geojson` from it and
`tests/test_plan.py` checks every planting's sun zone against it.

## Tree models

The trees are five models in `assets/plants/`, made once with
`scripts/make_tree_assets.py` and committed, so the scene build
stays offline (scene.py appends them into `site.blend`). Grasses, sedges,
ferns, perennials, shrubs and groundcover stay procedural (`s2s/forms.py`).

| File | Made from | Used for | Licence |
|---|---|---|---|
| `douglas_fir.blend` | Sapling preset `douglas_fir`, seed 5 | canopy conifers (Douglas fir, western red cedar labels), the woodland's evergreen backdrop | Generated with Sapling Tree Gen 0.3.6 (GPL-2.0-or-later add-on); the generated mesh is the project's own work |
| `vine_maple.blend` | Sapling preset `japanese_maple`, seed 2 | understory tree (vine maple) variants 0 and 2 | Generated with Sapling Tree Gen 0.3.6 (GPL-2.0-or-later add-on); the generated mesh is the project's own work |
| `vine_maple_b.blend` | Sapling preset `japanese_maple`, seed 13, 3 base splits | understory tree (vine maple) variant 1 | Generated with Sapling Tree Gen 0.3.6 (GPL-2.0-or-later add-on); the generated mesh is the project's own work |
| `birch.blend` | Sapling preset `white_birch`, seed 4, more and larger leaves | broadleaf canopy tree variants 0 and 2 (meadow style) | Generated with Sapling Tree Gen 0.3.6 (GPL-2.0-or-later add-on); the generated mesh is the project's own work |
| `maple.blend` | Sapling preset `small_maple`, seed 7, more and larger leaves | broadleaf canopy tree variant 1 (meadow style) | Generated with Sapling Tree Gen 0.3.6 (GPL-2.0-or-later add-on); the generated mesh is the project's own work |

- Generator: Sapling Tree Gen 0.3.6, https://extensions.blender.org/add-ons/sapling-tree-gen/
  (archive `add-on-sapling-tree-gen-v0.3.6.zip`, sha256
  `49a1c484cd1cf535901f65f1425f06812bbef6c329a6cb1eb741b35c8ea17c06`).
- Source: https://projects.blender.org/extensions/add_curve_sapling (the
  manifest's website).
- Authors: copyright 2011-2022 Blender Foundation (`__init__.py`) and 2024
  Andrew Hale (TrumanBlending), Aaron Buchler and CansecoGPC
  (`blender_manifest.toml`); maintainer "Community".
- Licence: the add-on is GPL-2.0-or-later. It is not committed or installed:
  the script checks the zip's hash, unpacks it into a temporary folder and
  registers it for one run. The committed `.blend` files hold only the
  generated tree meshes, normalised to 1 m and given the `s2s_part` and
  `s2s_rand` face attributes the foliage material reads.
- No account, API key or token for any asset site is used or stored: the
  models were scanned for embedded text, images, libraries and key-like
  strings, and hold one mesh each.
- No downloaded textures or third-party models: Poly Haven's CC0 broadleaf
  trees were checked and are 46-215 MB each, over the 20 MB limit;
  BlenderKit was not used (it needs an account).

```
6fbcc8fa0dc3833b932ba587d23b4222216c049dc1e00fd12c368df285cfeaa3  assets/plants/birch.blend
6a77290615baf0748fe44bc98d3147c98647b62a818c61cda5ab731f578c4472  assets/plants/douglas_fir.blend
da83c8927e911ad0cbd225cdb64e5fc310e99ee1ecbae6e626ee5bb456a55da4  assets/plants/maple.blend
84600a276707d8ffadb988bd921eef2d72408ba42b150148252f3ad660e07323  assets/plants/vine_maple.blend
f90d14cfe6c486860264cd93749dafce8098bcc249a67b81be5fe650a1522ce7  assets/plants/vine_maple_b.blend
```

Regenerate (downloads nothing; fetch the zip from the URL above first). A rerun
gives the same meshes but not the same bytes (Blender stamps the file), so
update the checksums above after one:

```
blender -b --factory-startup -P scripts/make_tree_assets.py -- --sapling-zip add-on-sapling-tree-gen-v0.3.6.zip
```

## Sand3D plant and rock models

Austin's `hill_country` plants and limestone, and Seattle and Vancouver's
`pnw_woodland` plants, neighbour trees and mossy boulders, are models from **Sand3D Nature**
(`Sandflow/sand3d-nature` on Hugging Face), pinned to revision
`740f8e5971174df9652935adca632b113180302e`. Each asset ships as a Python program for the
`sand3d` library and a triangulated OpenUSD file; we use the OpenUSD files.
`plants/sand3d.yaml` maps example species to assets (`species`), the rock
elements to assets (`rocks`) and says which generic asset stands in where
Sand3D has no match (`stand_in`).

- **Licence:** the programs, renders and OpenUSD files are CC BY 4.0
  (https://creativecommons.org/licenses/by/4.0/). Attribution, shown in the
  viewer's footer: "Plant and rock models: Sand3D by Sandflow, CC BY 4.0". Every asset below has
  `license: CC-BY-4.0` and empty `source_license` and `attribution` fields in
  the dataset (the assets start from text prompts, not third-party objects).
- **The sand3d library** (https://github.com/Sandflow-ai/sand3d, Apache-2.0)
  is not used. sand3d 1.7.0 (PyPI wheel sha256
  `8e903ad1f79d5db13f98e3baa5ee8884e41b2d2c3b7aa4532c80cf72f6c9c8f1`) pins
  `bpy>=4.5,<4.6` for Python 3.11 and fails in Blender 4.2.23 LTS on the first solid it builds: `AttributeError:
  'BMLayerAccessFace' object has no attribute 'bool'` (`sand3d/_core.py`
  line 274; boolean BMesh layers arrived in Blender 4.3). So the programs'
  size parameters are not used for growth; plants scale by the category
  growth curves as before. Blender 4.2's own USD importer reads the shipped
  files without error.
- **Not in git:** `python -m s2s.sand3d fetch` downloads the files into
  `$S2S_SAND3D_CACHE` (default `~/.cache/s2s`) under `s2s-sand3d/usda/`,
  checking each against the sha256 below before moving it into place
  (822 MB for the 32 files). `python -m s2s.sand3d bake` (Blender 4.2,
  `scripts/bake_sand3d.py`, about 70 s for all 32) turns each into `s2s-sand3d/baked/<key>.blend`:
  the ground patch and props dropped, decimated or leaf-thinned to the
  asset's `max_triangles`, normalised to 1 m. scene.py appends the baked
  meshes into `site.blend`, so rendering needs neither the cache nor the
  network. With no baked model (no cache, a failed download) a species keeps
  its old form (the Sapling trees and the procedural plants) and a rock the
  procedural boulder.

| Key | Asset id | Sand3D subject (style) | Draws | Triangles | Baked | Baked file | OpenUSD path |
|---|---|---|---|---|---|---|---|
| `arborvitae` | `nature:2b515d9a64297afa2cba` | arborvitae (stylized) | nothing (baked to a thin spindle) | 286,268 | 42,916 | 1.01 MB | `usda/0000/nature-2b515d9a64297afa2cba.usda` |
| `bearberry` | `nature:c982b51ec332831f7d7e` | bearberry (stylized) | kinnikinnick | 111,208 | 6,744 | 0.25 MB | `usda/0000/nature-c982b51ec332831f7d7e.usda` |
| `black_currant` | `nature:176a8a15b3246970aa84` | black-currant-bush (stylized) | red-flowering currant | 249,842 | 14,544 | 0.42 MB | `usda/0000/nature-176a8a15b3246970aa84.usda` |
| `boulder_field` | `nature:a293a1957add4494b859` | boulder-field (stylized) | limestone rubble | 14,444 | 876 | 0.10 MB | `usda/0000/nature-a293a1957add4494b859.usda` |
| `camas` | `nature:d7d7ddf448d3ce017e62` | common-camas (low-poly) | common camas | 11,882 | 7,278 | 0.25 MB | `usda/0000/nature-d7d7ddf448d3ce017e62.usda` |
| `cedar` | `nature:442db5a16393731b2bc0` | cedar (stylized) | Ashe juniper, western red cedar | 110,900 | 39,502 | 0.98 MB | `usda/0000/nature-442db5a16393731b2bc0.usda` |
| `creeping_oxalis` | `nature:de5d98b730e1ced733d8` | creeping-oxalis (stylized) | redwood sorrel | 3,006 | 2,496 | 0.14 MB | `usda/0000/nature-de5d98b730e1ced733d8.usda` |
| `deer_fern` | `nature:fb2c7b688ac4bb72c87e` | deer-fern (stylized) | deer fern | 137,762 | 37,808 | 0.92 MB | `usda/0000/nature-fb2c7b688ac4bb72c87e.usda` |
| `douglas_fir` | `nature:1b59e7bd92dcbb8de934` | douglas-fir (realistic) | Douglas fir | 199,428 | 41,096 | 1.67 MB | `usda/0000/nature-1b59e7bd92dcbb8de934.usda` |
| `holly_fern` | `nature:11ebaaf348cf2e81ceb3` | braun-s-holly-fern (low-poly) | sword fern | 235,348 | 16,890 | 0.64 MB | `usda/0000/nature-11ebaaf348cf2e81ceb3.usda` |
| `huckleberry` | `nature:ec21f62fb39a3181dd69` | evergreen-huckleberry (stylized) | evergreen huckleberry | 280,116 | 43,574 | 1.09 MB | `usda/0000/nature-ec21f62fb39a3181dd69.usda` |
| `japanese_maple` | `nature:e5b3b3cda015b9f73c1c` | japanese-maple (stylized) | vine maple | 290,424 | 40,014 | 0.99 MB | `usda/0000/nature-e5b3b3cda015b9f73c1c.usda` |
| `juniper_desert` | `nature:8e6cfe580d5fd92fed4b` | juniper-tree (stylized) | Ashe juniper | 92,786 | 39,896 | 1.27 MB | `usda/0000/nature-8e6cfe580d5fd92fed4b.usda` |
| `liatris` | `nature:0e7eb24a820801ddd91a` | liatris (stylized) | gayfeather | 75,372 | 9,172 | 0.34 MB | `usda/0000/nature-0e7eb24a820801ddd91a.usda` |
| `limestone_boulder` | `nature:f1f395c21651d7b55a17` | limestone-rock-outcrop (realistic) | limestone boulder | 296,792 | 2,996 | 0.16 MB | `usda/0000/nature-f1f395c21651d7b55a17.usda` |
| `limestone_outcrop` | `nature:0eb9f1d89e1f17aee3a6` | limestone-rock-outcrop (toy-like) | limestone outcrop | 1,952 | 1,288 | 0.11 MB | `usda/0000/nature-0eb9f1d89e1f17aee3a6.usda` |
| `lupine` | `nature:44e45c7cb315f5d93fe6` | lupine (realistic) | Texas bluebonnet | 138,462 | 9,620 | 0.31 MB | `usda/0000/nature-44e45c7cb315f5d93fe6.usda` |
| `oak_dense` | `nature:d4b87172a2e1c45991bd` | american-white-oak (stylized) | Texas live oak | 286,182 | 40,142 | 1.05 MB | `usda/0000/nature-d4b87172a2e1c45991bd.usda` |
| `oak_lowpoly` | `nature:9c786aac0571b5801c5d` | american-white-oak (low-poly) | cedar elm | 180,468 | 44,674 | 1.13 MB | `usda/0000/nature-9c786aac0571b5801c5d.usda` |
| `oregon_grape` | `nature:4cfd7dd7ab054b229592` | oregon-grape (stylized) | low Oregon grape, tall Oregon grape | 116,402 | 34,468 | 0.91 MB | `usda/0000/nature-4cfd7dd7ab054b229592.usda` |
| `oregon_grape_bush` | `nature:ba792f7b3eb499d10697` | oregon-grape-bush (stylized) | agarita | 64,240 | 15,590 | 0.43 MB | `usda/0000/nature-ba792f7b3eb499d10697.usda` |
| `paper_birch` | `nature:b3acb2a1d19083b9411e` | paper-birch (low-poly) | paper birch | 218,870 | 38,718 | 0.98 MB | `usda/0000/nature-b3acb2a1d19083b9411e.usda` |
| `pitcher_sage` | `nature:b1ba2a2e3e2c0c1b8d0e` | pitcher-sage (stylized) | cedar sage | 73,908 | 9,950 | 0.33 MB | `usda/0000/nature-b1ba2a2e3e2c0c1b8d0e.usda` |
| `red_maple` | `nature:fd2079a26c4815975018` | red-maple (stylized) | bigleaf maple | 287,500 | 39,526 | 0.98 MB | `usda/0000/nature-fd2079a26c4815975018.usda` |
| `rhododendron` | `nature:d469e24191562c862e04` | rhododendron (stylized) | Pacific rhododendron | 215,046 | 15,912 | 0.49 MB | `usda/0000/nature-d469e24191562c862e04.usda` |
| `river_boulder` | `nature:2c624d6dc8ace77b6a27` | boulder (realistic) | mossy boulder (PNW) | 230,794 | 3,150 | 0.16 MB | `usda/0000/nature-2c624d6dc8ace77b6a27.usda` |
| `sagebrush` | `nature:7764e5c28b730318516c` | sagebrush (stylized) | Texas sage, cenizo | 138,612 | 15,994 | 0.49 MB | `usda/0000/nature-7764e5c28b730318516c.usda` |
| `salal` | `nature:4fc934532e7f52927fff` | salal (stylized) | salal | 100,312 | 11,350 | 0.35 MB | `usda/0000/nature-4fc934532e7f52927fff.usda` |
| `sedge_clump` | `nature:0da91210fc99c311681f` | sedge-clump (stylized) | slough sedge, foothill sedge | 29,102 | 8,338 | 0.26 MB | `usda/0000/nature-0da91210fc99c311681f.usda` |
| `sideoats_grama` | `nature:a5e1c23056e51bf9dfec` | sideoats-grama (stylized) | little bluestem, sideoats grama | 46,942 | 7,958 | 0.26 MB | `usda/0000/nature-a5e1c23056e51bf9dfec.usda` |
| `stone_pine` | `nature:0e0b5a51f1b2ca17a27e` | italian-stone-pine (low-poly) | Texas live oak | 95,054 | 38,786 | 1.11 MB | `usda/0000/nature-0e0b5a51f1b2ca17a27e.usda` |
| `switch_grass` | `nature:136d47298652c9ecc758` | switch-grass (stylized) | Lindheimer muhly | 22,290 | 8,120 | 0.27 MB | `usda/0000/nature-136d47298652c9ecc758.usda` |

The PNW picks, and what stands in where Sand3D has no match (the
`stand_in` section of `plants/sand3d.yaml` says the same per species): Douglas fir,
paper birch, deer fern, salal, evergreen huckleberry, Oregon grape, camas and
kinnikinnick (bearberry) are the same species; western red cedar is the
cedar, vine maple the Japanese maple, bigleaf maple the red maple,
sword fern Braun's holly fern (*Polystichum*), red-flowering currant the black
currant bush (*Ribes*), redwood sorrel the creeping oxalis, the sedges a generic
sedge clump and the Pacific rhododendron a generic rhododendron. Sand3D's basalt
is columns and cliffs, with no mossy boulder, so the PNW boulder is the realistic
grey `boulder`, coloured dark grey with moss on its upward faces by the rock
material (`look.rock`, `look.rock_moss` in `plants/styles/pnw_woodland.yaml`).
Wild ginger, Oregon sunshine and Roemer's fescue have no match and keep their
procedural forms. `holly_fern` bakes to 16,890 triangles, over its 10,000
budget: its fronds are few large meshes, which the bake decimates only so far.

OpenUSD sha256 (the dataset's `usda_sha256`, checked on download) and
program sha256 (the dataset's `program_sha256`, recorded only):

```
6a8be34629acc28aebbee36e175feca6f0b7728831fc670514f0e5ebaf17eca8  usda/0000/nature-2b515d9a64297afa2cba.usda  (program ef35afed23498331c9fe49cbaea91f0976dbd02c94796a8faa81a973add8162f)
e8621a0173fc8d9d6337a7d33fc68fb7db6fb83e29233da34df80a89dfa765a2  usda/0000/nature-c982b51ec332831f7d7e.usda  (program 543b5fc37001337da10caafa40874984a7ffe1156b238a543df5c8d8da0b9e57)
9798dff342c423088a77e020d9629e32fb4ca3ade84aac68097fa0c055fdef12  usda/0000/nature-176a8a15b3246970aa84.usda  (program 4cbbb9cc4d054d98f6fc187c8b0f9fad5d324f0fa2cb2ec4fd564fa9a6c0b572)
ab40dc6af4c03566022121096e80e3428768e8e43275c50a0355964afad712c4  usda/0000/nature-a293a1957add4494b859.usda  (program 89e31afa45bb4ed3fd5179985f4766185eec69cf26639fe6558cc4992b133378)
a09189877bcd729c7d860fc1a5dc610e865e2d04e8e45c145551d4970d28109a  usda/0000/nature-d7d7ddf448d3ce017e62.usda  (program 903c96765041ee8714c20c443b470881588058c919b76c2e6f1b3110817e9fb1)
d9e7170007e2206bddec0e4565d92fdf61a52f6bfb4d5bc312270b6c03f17f74  usda/0000/nature-442db5a16393731b2bc0.usda  (program c5e56ce987acc6b88f2193d70ea400959f13ed5bf134cb60a65ed1490931426f)
bb116a8de6516d435746332e443cfbe4de873f35cd1d4de1c0ae611245bac82a  usda/0000/nature-de5d98b730e1ced733d8.usda  (program 66583c1d57697baf09156432925b27f9d0fd4383e0efa2e68a2ac11dbee5852a)
0c227abde214ad25556b93730e668a99ec386ea371a928737818468c3a1d3eb3  usda/0000/nature-fb2c7b688ac4bb72c87e.usda  (program 3197b8542c3da04c504d40a2b128642a470238732fa0c10f3efbb4ac9512b2b4)
2d674479852b410ec43afe0b1243b570aa2f90b4f104742eaa2148b22b0281de  usda/0000/nature-1b59e7bd92dcbb8de934.usda  (program 5cfc2a59f55c92668d1a05249fb7badc32f8f6b239cb0cf38858731bd643cc1b)
51475a1808e709a064ecf4f6158e42ede1f93a8103aa39b601fc04dcddd9c1e8  usda/0000/nature-11ebaaf348cf2e81ceb3.usda  (program 5692837d4f2527ee65ef04fcbc341e5a243aa38d8f84c370b8f9e13d233f3b8e)
d6128010a5eac09d099ae9350b409c68767535bcc00969702fcf2493a8dcc4fe  usda/0000/nature-ec21f62fb39a3181dd69.usda  (program 2fbe016ff9c32d9b635117283a514002a2ab6db936bbdef930aac37f2876cda7)
e889ae1f69856cec59dd53b9c49a96b8111197c522556a7879c11811e2344925  usda/0000/nature-e5b3b3cda015b9f73c1c.usda  (program c086218e91e2823aa6422eb146407cccca9e738eca285abf942a772fbe47a978)
9099cfa64ff9b2df479fad006e322c89c169a7532b39e796e679fd9bb4068795  usda/0000/nature-8e6cfe580d5fd92fed4b.usda  (program a2c1badfef7eab0bb2ffc63304b28d1ad5b90644e47ecca44c3577031445b8f5)
1b8b7202004f6b1e0daae03ae10f121c0f3ff7c51f48f73697608e3603587d9e  usda/0000/nature-0e7eb24a820801ddd91a.usda  (program 1b10802181d34d5ff243eb38a746542241d3048ffbca774e32f89134296b193a)
f658bca1959b63fb240440ce32358da2e521ba97f59cc85fc4abe72194fb7431  usda/0000/nature-f1f395c21651d7b55a17.usda  (program 587475e6ca7ed65f125ba6fc435a0e7aad06d690ba8f2a29be7c72d16dad084a)
3de4b343f290b8257294495427dfcc5a80696dedcf164ad6dbd7f5e0d763e92f  usda/0000/nature-0eb9f1d89e1f17aee3a6.usda  (program 7b46f544360a217cc99a5d52f6125fede6aae469587b7115827e5023bfebfdec)
d997e142970a89e9d425773abaa0a8e6bcfd39dfe80d2651ed7cb15f07068e77  usda/0000/nature-44e45c7cb315f5d93fe6.usda  (program bed5c7c089ac664939bdc060385dec4064685b691e27eb33349e851eed27f432)
f73748d4d73c8c909f041a255eea63bc6dff368abb2632476a943a2b5747ec65  usda/0000/nature-d4b87172a2e1c45991bd.usda  (program 6288957905712efd31092a34a7c1d5537e0af90380f1d4aaa4f80ac8319c23b7)
18569adec7fb07b997b8ee41da956869a66d547368e441ab845a1b4f06767b44  usda/0000/nature-9c786aac0571b5801c5d.usda  (program 2b1bf16a4a358f74f2e928dd6cba23f8d9053b8c60704e107c1b4f8e2d5666e8)
493889e9ca49cc27144151785bebf8a166ee9dc7c967a1a3f251d2241c3c41fe  usda/0000/nature-4cfd7dd7ab054b229592.usda  (program 20f8b777950227e8cb8782a9253801a16e998204911e66a25965f0b8145b2f06)
5985222d1416ae31573c0a772d6c535fbefef63f2157f9024a7885931d984673  usda/0000/nature-ba792f7b3eb499d10697.usda  (program 8f8d7c22ec82820fbc89af8d7f47b757aa7e810574363a3ff802133f0c2c837a)
35ad3e95cfee9b30defaa5bd6ad015149d2a6a9a926e90fd163b16666c781fb9  usda/0000/nature-b3acb2a1d19083b9411e.usda  (program d0afdebdfd373bf328ac16d910ade6a910fb142aa673a4d1d531bf283b2f9111)
5b89b8df8a528ebcef17ff9c658f758b8b658feec84db4964be8413b42a87c9f  usda/0000/nature-b1ba2a2e3e2c0c1b8d0e.usda  (program 0cdca6848dd9b0f49d7ed0d6b623f18d776f696059a0ffefb5496ca7b064e9ce)
1d8498f3174a0167f5fd20fc8e84860767cdcc7de45d9988e996d19f8369a3f6  usda/0000/nature-fd2079a26c4815975018.usda  (program d3d84a147ab3d74ab3a787418050973144b1a025f35f61bb46340a3066b5ae25)
e7f4f54f0ffee2313dfa203e0fecb030e62585a9c5ebcb057769bedbec3ed3d8  usda/0000/nature-d469e24191562c862e04.usda  (program 6fa5bfea01554f3b9763f4c325c488d4acd82a04c1da4670fa2f04ea3e648474)
f1f8566c02979283df56eebf428585bb264f5e204055d938872204a6784d2cea  usda/0000/nature-2c624d6dc8ace77b6a27.usda  (program 85cb5d5d94e56aba34674512a5875b8e52e68fc52212380ef5bb603d75720075)
5b991536e90b1fa77a7425a7d234aafa1fdc782d75b5a18286079ec6d383aef1  usda/0000/nature-7764e5c28b730318516c.usda  (program 680eb312fc3ed6cb4fd3b0005e93d5af6cc346779e335b5e660aa2327e236ba2)
c0bc0740179b94107bce66b38b7a81d0ca18448c688221fd1cc4bfc1ee6a534f  usda/0000/nature-4fc934532e7f52927fff.usda  (program 18b46545441b08903f90a8985974b66df0d5749897938c287417a5c9ad38d92f)
1ee938772a1df0e701b279f777bc8a85153feeec49ba531541c884e37e1f57be  usda/0000/nature-0da91210fc99c311681f.usda  (program d6f22d2197601516cd4d8acb4077e7351063900aa074c85d5ff09da2790f806e)
dba87258c50c5eb2e322aaceea69779709ca0eceae885acbe7e16d47544b0888  usda/0000/nature-a5e1c23056e51bf9dfec.usda  (program 8ac59af1a279454102ad9ab781eaa9b07800d5363de6c3b8bd381e139c9081de)
28c6471566989fc61c63ba9c2a94bbf345b595c91b60390dd900eba4c57d2d3a  usda/0000/nature-0e0b5a51f1b2ca17a27e.usda  (program ff897787534a2d13e43a00489ea6dce1b33965aa1a069b104b58186f9dd521ec)
cd1202f1670a5b5986258ac1629002e373be2deb51fa9cfa252fb58e45e9f062  usda/0000/nature-136d47298652c9ecc758.usda  (program aca56bdf779c3231b59f62890105517c7af4d7498e48aea8f980497fb40c1ba2)
```

## Stylize models

`python -m s2s.stylize fetch --cache <cache>` downloads these once into
`<cache>/s2s-stylize/`. Each file is checked against its sha256
before it is moved into place. No weights, tokens or accounts are in git, and
the downloads need no Hugging Face login. Every URL pins a repository
revision. `s2s/stylize.py` `FILES` lists all 17 files with their sha256: the
two weights below, plus 14 diffusers config and tokenizer files from the
same RealVisXL revision and the ControlNet's `config_promax.json`. After
that, loading runs offline (`HF_HUB_OFFLINE=1`). `tests/test_stylize.py`
checks this table against the code.

| Model (cache path) | Source | Licence | Size | sha256 |
|---|---|---|---|---|
| RealVisXL V5.0 fp16 (`realvisxl-v5/RealVisXL_V5.0_fp16.safetensors`) | https://huggingface.co/SG161222/RealVisXL_V5.0/resolve/ac93e0dda1f6d448cae19bbfab8c5e720a5e48bc/RealVisXL_V5.0_fp16.safetensors | CreativeML Open RAIL++-M | 6.94 GB | `6a35a7855770ae9820a3c931d4964c3817b6d9e3c6f9c4dabb5b3a94e5643b80` |
| ControlNet Union SDXL 1.0 ProMax (`controlnet-union-promax/diffusion_pytorch_model.safetensors`) | https://huggingface.co/xinsir/controlnet-union-sdxl-1.0/resolve/801a4a3fa3d4c936f4feea95b98607bc6726f80c/diffusion_pytorch_model_promax.safetensors | Apache-2.0 | 2.51 GB | `9fae2e50cb431bfcbe05822b59ec2228df545ef27f711dea8949e9f4ed9f7cdc` |

- RealVisXL V5.0 is a photoreal fine-tune of Stable Diffusion XL 1.0. Its
  model card declares `license: openrail++`, which is SDXL's CreativeML Open
  RAIL++-M
  (https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md).
  The licence allows use, modification and sharing of the model and its
  outputs, commercial use included, under the use restrictions in its
  Attachment A (no illegal, harmful or deceptive use, among others).
  Restyling our own garden renders is allowed. We don't redistribute the
  model; if we did, the copy would have to carry the same restrictions. The
  card says the model can produce NSFW images, so the negative prompt starts
  with `nsfw`.
- xinsir ControlNet Union SDXL 1.0 ProMax is Apache-2.0. One ControlNet
  takes several controls in one pass; we give it depth (type 1) and canny
  (type 3).
- The software comes from conda-forge: PyTorch (BSD-3-Clause), diffusers,
  transformers and accelerate (Apache-2.0), safetensors (Apache-2.0),
  scikit-image (BSD-3-Clause) and Pillow (MIT-CMU).
- Considered and rejected: FLUX.1 [dev] and the FLUX.1 ControlNets built on
  it, because of the FLUX.1 [dev] Non-Commercial License. FLUX.2 [klein] 4B
  is Apache-2.0 but has no structure ControlNet, so it can move the plants.
  Stable Diffusion 1.5 (CreativeML OpenRAIL-M) is allowed but looks worse at
  this size.
