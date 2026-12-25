"""small checked-in fixtures and a data README with provenance."""

import hashlib
import json
import re

import pytest

from s2s.site import SITES

MAX_FIXTURE_M = 50.0


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_lidar_fixture_is_at_most_50_m_across(fixtures):
    import pdal

    from s2s.grid import FT_PER_M

    pipe = pdal.Pipeline(json.dumps([str(fixtures / "tile.laz")]))
    pipe.execute()
    pts = pipe.arrays[0]
    width_m = (pts["X"].max() - pts["X"].min()) / FT_PER_M
    height_m = (pts["Y"].max() - pts["Y"].min()) / FT_PER_M
    assert width_m <= MAX_FIXTURE_M and height_m <= MAX_FIXTURE_M
    assert len(pts) > 1000


def test_fixtures_are_small(fixtures):
    total = sum(p.stat().st_size for p in fixtures.iterdir() if p.is_file())
    assert total < 2_000_000


def test_data_raw_is_git_ignored(repo):
    assert "data/raw/" in (repo / ".gitignore").read_text().split()


def test_data_readme_records_source_date_and_attribution(repo):
    text = (repo / "data" / "README.md").read_text()
    assert "King County" in text
    assert "WA_KingCo_1_2021" in text
    assert re.search(r"\b20\d\d-\d\d-\d\d\b", text), "download date"
    assert "scripts/fetch_data.py" in text


def test_data_readme_lists_a_sha256_for_every_raw_and_fixture_file(repo):
    text = (repo / "data" / "README.md").read_text()
    names = [s.parcel_path for s in SITES.values()] + [s.lidar_path for s in SITES.values()]
    names += ["tests/fixtures/tile.laz", "tests/fixtures/parcel_spheres.geojson"]
    for name in names:
        assert re.search(r"\b[0-9a-f]{64}\b\s+`?" + re.escape(name), text), name


SCENE_FIXTURES = (
    "tests/fixtures/terrain/dem.tif",
    "tests/fixtures/terrain/dsm.tif",
    "tests/fixtures/terrain/dsm_occluders.tif",
    "tests/fixtures/mini_plan.geojson",
    "tests/fixtures/spheres_open.tif",
)


def test_scene_fixtures_are_small(fixtures):
    total = sum(p.stat().st_size for p in (fixtures / "terrain").iterdir())
    assert total < 200_000


def test_fixture_checksums_match_the_readme(repo):
    text = (repo / "data" / "README.md").read_text()
    for name in ("tests/fixtures/tile.laz", "tests/fixtures/parcel_spheres.geojson", *SCENE_FIXTURES):
        digest = re.search(r"\b([0-9a-f]{64})\b\s+`?" + re.escape(name), text).group(1)
        assert _sha256(repo / name) == digest, name


def test_raw_checksums_match_the_readme_when_downloaded(repo):
    text = (repo / "data" / "README.md").read_text()
    present = [n for s in SITES.values() for n in (s.parcel_path, s.lidar_path) if (repo / n).is_file()]
    if not present:
        pytest.skip("data/raw not downloaded on this machine")
    for name in present:
        digest = re.search(r"\b([0-9a-f]{64})\b\s+`?" + re.escape(name), text).group(1)
        assert _sha256(repo / name) == digest, name
