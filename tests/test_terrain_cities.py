"""Terrain and shade for sites outside Seattle.

The 50 m fixture tile and parcel are reprojected into UTM 10N (metres, the
Vancouver CRS) so the same LiDAR runs through the metre code path, and the
rasters are tagged with the site's time zone, which the shade pass then
uses for its clock.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from pyproj import Transformer

from s2s import geotiff, shade, terrain
from s2s.parcel import load_parcel

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="module")
def utm_site(tmp_path_factory):
    import pdal

    d = tmp_path_factory.mktemp("utm")
    t = Transformer.from_crs("EPSG:2926", "EPSG:26910", always_xy=True)
    fc = json.loads((FIXTURES / "mini_parcel.geojson").read_text())
    for f in fc["features"]:
        f["geometry"]["coordinates"] = [[list(t.transform(x, y)) for x, y in ring] for ring in f["geometry"]["coordinates"]]
    fc["crs"] = {"type": "name", "properties": {"name": "EPSG:26910"}}
    parcel = d / "parcel.geojson"
    parcel.write_text(json.dumps(fc))
    tile = d / "tile.laz"
    pipe = [
        {"type": "readers.las", "filename": str(FIXTURES / "tile.laz")},
        {"type": "filters.reprojection", "out_srs": "EPSG:26910"},
        {"type": "writers.las", "filename": str(tile), "compression": "laszip", "a_srs": "EPSG:26910",
         "scale_x": 0.01, "scale_y": 0.01, "scale_z": 0.01, "offset_x": "auto", "offset_y": "auto", "offset_z": "auto"},
    ]
    pdal.Pipeline(json.dumps(pipe)).execute()
    site = {"city": "vancouver", "timezone": "America/Los_Angeles", "lidar_source": "test tile in UTM 10N",
            "vertical_datum": "CGVD2013"}
    out = d / "terrain"
    paths = terrain.build_terrain(parcel, tile, out, buffer_m=5.0, occluder_buffer_m=15.0, site=site)
    return parcel, paths


def test_metre_crs_terrain_is_on_a_half_metre_utm_grid(utm_site):
    parcel, paths = utm_site
    for p in paths.values():
        with rasterio.open(p) as ds:
            assert ds.crs.to_string() == "EPSG:26910"
            assert ds.transform.a == pytest.approx(0.5) and ds.transform.e == pytest.approx(-0.5)
            assert ds.transform.c / 0.5 == pytest.approx(round(ds.transform.c / 0.5))
            tags = ds.tags()
            assert tags["VERTICAL_DATUM"] == "CGVD2013" and tags["CITY"] == "vancouver"
    with rasterio.open(paths["dem"]) as ds:
        w, s, e, n = ds.bounds
    pw, ps, pe, pn = load_parcel(parcel).geometry.bounds
    # parcel + 5 m on every side, to within one pixel
    assert pw - w == pytest.approx(5.0, abs=0.5) and n - pn == pytest.approx(5.0, abs=0.5)


def test_metre_crs_dsm_keeps_the_trees(utm_site):
    _, paths = utm_site
    with rasterio.open(paths["dem"]) as a, rasterio.open(paths["dsm"]) as b:
        h = b.read(1, masked=True) - a.read(1, masked=True)
    assert float(np.nanmax(h.filled(np.nan))) > 2.0


def test_the_stdlib_reader_sees_the_time_zone_tag(utm_site):
    _, paths = utm_site
    r = geotiff.read(paths["dem"])
    assert r.metadata["TIMEZONE"] == "America/Los_Angeles"
    assert r.grid.crs == "EPSG:26910" and r.grid.pixel_m == 0.5


def test_terrain_tags_default_to_seattle(tmp_path):
    assert terrain.site_tags(None)["timezone"] == "America/Los_Angeles"
    p = tmp_path / "site.json"
    p.write_text(json.dumps({"timezone": "America/Chicago", "city": "austin"}))
    t = terrain.site_tags(p)
    assert t["timezone"] == "America/Chicago" and t["city"] == "austin" and t["vertical_datum"] == "NAVD88"


def test_shade_reads_the_clock_from_the_grid_raster(utm_site, tmp_path):
    _, paths = utm_site
    with rasterio.open(paths["dem"], "r+") as ds:
        tags = ds.tags()
    out = shade.run(paths["dsm_occluders"], paths["dem"], 6, 14, 2026, tmp_path)
    with rasterio.open(out) as ds:
        t = ds.tags()
    assert t["TIMEZONE"] == tags["TIMEZONE"]
    assert t["LOCAL_TIME"].endswith("-07:00")
    out2 = shade.run(paths["dsm_occluders"], paths["dem"], 6, 14, 2026, tmp_path / "chi", timezone="America/Chicago")
    with rasterio.open(out2) as ds:
        assert ds.tags()["LOCAL_TIME"].endswith("-05:00")
        assert float(ds.tags()["SUN_ELEVATION"]) != float(t["SUN_ELEVATION"])
