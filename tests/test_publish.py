"""s2s.publish: finished sites -> a small static website, with nothing else in it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from s2s import publish

pytest.importorskip("PIL")

SUN = {"medianGrowing": 6.5, "medianAnnual": 5.0, "shares": {"fullSun": 0.6, "partSun": 0.3, "shade": 0.1}}
MACHINE_ID = "worker-" + "0123456789abcdef" * 2


def _site(root: Path, city: str, pin: str) -> None:
    from PIL import Image

    d = root / city / pin
    for folder, stem in (("render", "render"), ("stylize", "stylized")):
        (d / folder).mkdir(parents=True)
        Image.effect_noise((1920, 1080), 60).convert("RGB").save(d / folder / f"{stem}_summer_y10.png")
    (d / "sun_hours").mkdir()
    Image.new("RGB", (4, 4)).save(d / "sun_hours" / "sun_hours_annual.png")
    (d / "sun_hours" / "sun_hours.json").write_text("{}")
    (d / "parcel.geojson").write_text("{}")
    (d / "manifest.json").write_text(json.dumps({"tasks": [{"worker": MACHINE_ID}]}))
    (d / "farm.json").write_text("{}")
    years = {"0": None, "3": None, "10": "x"}
    (d / "viewer.json").write_text(json.dumps({
        "site": {"title": "A Park", "pin": pin, "secret": MACHINE_ID}, "seasons": ["summer"], "years": [0, 3, 10],
        "months": [1], "parcel": "parcel.geojson", "plan": "plan.geojson", "sunHours": "sun_hours/sun_hours.json",
        "manifest": "farm.json", "renders": {"summer": years}, "stylized": {"summer": years}, "parcelSun": SUN,
        "garden": {"designed": True, "note": None}}))


@pytest.fixture
def sites(tmp_path):
    """One listed park and one address that is not in the list, as an older index wrote them."""
    root = tmp_path / "sites"
    _site(root, "seattle", "1731800300")
    _site(root, "seattle", "1111111111")
    rows = [{"city": "seattle", "cityName": "Seattle", "address": a, "pin": p, "title": a, "place": "Seattle",
             "parcelSun": SUN, "verdict": "Full sun", "garden": True, "lat": 47.6, "lon": -122.3,
             "annualPng": f"seattle/{p}/sun_hours/sun_hours_annual.png",
             "job": {"state": "SUCCEEDED", "tasks": {"render": 12}}, "instanceTypes": {"c5.large": 9}}
            for a, p in (("211 W Highland Dr, Seattle", "1731800300"), ("1 Private Ln, Seattle", "1111111111"))]
    (root / "index.json").write_text(json.dumps({"sites": rows}))
    return root


def test_only_listed_sites_and_known_files_are_published(sites, tmp_path):
    out = tmp_path / "web"
    assert publish.publish(sites, out, log=lambda *_: None) == ["seattle/1731800300"]
    names = {p.name for p in out.rglob("*")}
    assert "1111111111" not in names and not names & {"manifest.json", "farm.json"}
    text = "".join(p.read_text() for p in out.rglob("*") if p.suffix in (".json", ".html"))
    assert "Private Ln" not in text and MACHINE_ID not in text and "c5.large" not in text
    v = json.loads((out / "seattle" / "1731800300" / "viewer.json").read_text())
    assert set(v["site"]) <= set(publish.SITE_KEYS) | {"back"} and v["plan"] is None
    assert (out / ".nojekyll").is_file() and (out / "index.html").is_file()


def test_renders_become_smaller_jpegs_and_the_pages_point_to_them(sites, tmp_path):
    from PIL import Image

    out = tmp_path / "web"
    publish.publish(sites, out, log=lambda *_: None)
    d = out / "seattle" / "1731800300"
    v = json.loads((d / "viewer.json").read_text())
    for kind in ("renders", "stylized"):
        rel = v[kind]["summer"]["10"]
        assert rel.endswith(".jpg") and Image.open(d / rel).width == publish.WIDTH and v[kind]["summer"]["0"] is None
    assert not list(d.glob("render/*.png"))
    page = (out / "ranking" / "index.html").read_text()
    assert "render_summer_y10.jpg" in page and 'id="address-form"' not in page
    assert 'src="../../vendor/' in (d / "index.html").read_text() and (out / "vendor").is_dir()


def test_a_leak_stops_the_build_and_leaves_nothing(sites, tmp_path):
    (sites / "seattle" / "1731800300" / "parcel.geojson").write_text(json.dumps({"note": MACHINE_ID}))
    with pytest.raises(publish.PublishError, match="parcel.geojson"):
        publish.publish(sites, tmp_path / "web", log=lambda *_: None)
    assert not (tmp_path / "web").exists()


def test_it_never_overwrites_a_folder_it_did_not_make(sites, tmp_path):
    out = tmp_path / "mine"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    with pytest.raises(publish.PublishError, match="empty folder"):
        publish.publish(sites, out)
    with pytest.raises(publish.PublishError, match="different folder"):
        publish.publish(sites, sites)
    assert (out / "keep.txt").is_file() and (sites / "index.json").is_file()


def test_one_city_can_be_published_alone(sites, tmp_path):
    kept = publish.publish(sites, tmp_path / "web", log=lambda *_: None, city="seattle")
    assert kept == ["seattle/1731800300"]
    with pytest.raises(publish.PublishError, match="no site"):
        publish.publish(sites, tmp_path / "other", log=lambda *_: None, city="austin")
