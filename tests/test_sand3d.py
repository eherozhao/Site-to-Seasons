"""The Sand3D mapping, cache and fetch (no network, no Blender)."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest

from s2s import sand3d

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def lib():
    return sand3d.load()


def test_mapping_is_pinned_and_attributed(lib):
    assert lib.dataset == "Sandflow/sand3d-nature"
    assert len(lib.revision) == 40 and all(c in "0123456789abcdef" for c in lib.revision)
    assert lib.licence == "CC-BY-4.0"
    assert lib.attribution == "Plant and rock models: Sand3D by Sandflow, CC BY 4.0"
    for a in lib.assets.values():
        assert a.asset_id.startswith("nature:") and len(a.usda_sha256) == 64 and len(a.program_sha256) == 64
        assert a.licence == "CC-BY-4.0" and a.kind in ("plant", "rock")
        assert 0 < a.max_triangles <= 45000, a.key
        assert a.url == f"{sand3d.BASE_URL}/{lib.revision}/{a.usda_path}"


def test_every_species_and_rock_names_known_assets(lib):
    for sp, keys in lib.species.items():
        assert keys and all(lib.assets[k].kind == "plant" for k in keys), sp
        assert sp in lib.stand_in, f"{sp}: say which asset stands in"
    for rock, keys in lib.rocks.items():
        assert keys and all(lib.assets[k].kind == "rock" for k in keys), rock


def test_the_hill_country_species_all_have_assets(lib):
    from s2s import styles

    style = styles.load_style("hill_country")
    labels = {sp for p in style.palette.values() for sp in p.species.values()}
    labels |= {sp for _, sp in style.canopy.trees}
    wanted = {"Quercus fusiformis (Texas live oak)", "Juniperus ashei (Ashe juniper)", "Ulmus crassifolia (cedar elm)",
              "Salvia roemeriana (cedar sage)", "Leucophyllum frutescens (Texas sage, cenizo)",
              "Mahonia trifoliolata (agarita)", "Muhlenbergia lindheimeri (Lindheimer muhly)",
              "Schizachyrium scoparium (little bluestem)", "Lupinus texensis (Texas bluebonnet)",
              "Liatris punctata (gayfeather)"}
    assert wanted <= labels
    assert wanted <= set(lib.species)


def test_every_pnw_woodland_species_has_an_asset(lib):
    # Seattle and Vancouver's pnw_woodland is on Sand3D too.
    from s2s import styles

    style = styles.load_style("pnw_woodland")
    labels = {sp for p in style.palette.values() for sp in p.species.values()}
    labels |= {sp for _, sp in style.canopy.trees} | {sp for _, sp in style.understory.trees}
    missing = labels - set(lib.species)
    # wild ginger, oregon sunshine and fescue have no Sand3D match: they keep the procedural forms
    assert missing == {"Asarum caudatum (wild ginger)", "Eriophyllum lanatum (Oregon sunshine)",
                       "Festuca roemeri (Roemer's fescue)"}
    for sp in ("Acer macrophyllum (bigleaf maple)", "Betula papyrifera (paper birch)"):
        assert sp in lib.species  # the neighbours' broadleaf trees
    assert lib.rocks["mossy_boulder"] == ("river_boulder",)
    assert "mossy_boulder" in lib.stand_in
    assert style.hardscape["boulder"]["rock"] == "mossy_boulder"


def test_neighbours_must_name_mapped_species(lib):
    from s2s.plants import parse_yaml_subset

    doc = parse_yaml_subset(sand3d.MAPPING.read_text())
    doc["neighbours"] = {"pnw_woodland": {"broadleaf": ["Nobody (unknown)"]}}
    with pytest.raises(sand3d.Sand3DError, match="neighbours.pnw_woodland.broadleaf"):
        sand3d.parse(doc)
    assert lib.neighbour_species("pnw_woodland", True, 1) == "Thuja plicata (western red cedar)"
    assert lib.neighbour_species("meadow", False, 0) is None


def test_asset_for_cycles_variants_and_needs_the_baked_file(lib, tmp_path):
    sp = "Quercus fusiformis (Texas live oak)"
    assert lib.asset_for(sp, 0, tmp_path) is None  # nothing baked: the old form
    for k in set(lib.species[sp]):
        p = sand3d.baked_path(tmp_path, k)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    assert [lib.asset_for(sp, v, tmp_path) for v in range(3)] == ["oak_dense", "stone_pine", "oak_dense"]
    assert lib.asset_for("Nobody (unknown)", 0, tmp_path) is None
    assert lib.asset_for("", 0, tmp_path) is None


def test_cache_is_outside_git(monkeypatch, tmp_path):
    monkeypatch.setenv("S2S_SAND3D_CACHE", str(tmp_path))
    assert sand3d.cache_dir() == tmp_path
    monkeypatch.delenv("S2S_SAND3D_CACHE")
    assert REPO not in sand3d.cache_dir().resolve().parents


def _fake_open(blobs):
    def opener(url):
        return io.BytesIO(blobs[url])
    return opener


def test_fetch_checks_sha256_and_skips_hits(lib, tmp_path, monkeypatch):
    a = lib.assets["limestone_outcrop"]
    good = b"#usda 1.0\n"
    fake = sand3d.Library(lib.dataset, lib.revision, lib.licence, lib.attribution,
                          {a.key: sand3d.Asset(**{**a.__dict__, "usda_sha256": hashlib.sha256(good).hexdigest()})},
                          {}, {}, {})
    monkeypatch.setattr(sand3d, "_open_url", _fake_open({a.url: good}))
    got = sand3d.fetch(tmp_path, fake)
    assert got == [a.key] and sand3d.usda_path(tmp_path, a.key).read_bytes() == good
    monkeypatch.setattr(sand3d, "_open_url", lambda url: pytest.fail("a cache hit downloads nothing"))
    assert sand3d.fetch(tmp_path, fake) == []


def test_fetch_refuses_a_wrong_file(lib, tmp_path, monkeypatch):
    a = lib.assets["limestone_outcrop"]
    fake = sand3d.Library(lib.dataset, lib.revision, lib.licence, lib.attribution, {a.key: a}, {}, {}, {})
    monkeypatch.setattr(sand3d, "_open_url", _fake_open({a.url: b"tampered"}))
    with pytest.raises(sand3d.Sand3DError, match="sha256"):
        sand3d.fetch(tmp_path, fake)
    assert not sand3d.usda_path(tmp_path, a.key).exists()
    assert not list((tmp_path / sand3d.CACHE_SUBDIR).rglob("*.partial*"))


def test_readme_records_every_asset(lib):
    readme = (REPO / "data" / "README.md").read_text()
    assert lib.revision in readme and "CC BY 4.0" in readme and "Apache-2.0" in readme
    for a in lib.assets.values():
        assert a.asset_id in readme and a.usda_sha256 in readme and a.program_sha256 in readme, a.key


def test_viewer_credits_sand3d(lib):
    html = (REPO / "viewer" / "index.html").read_text()
    assert lib.attribution in html


def test_stdlib_only():
    import ast

    tree = ast.parse((REPO / "s2s" / "sand3d.py").read_text())
    mods = {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    mods |= {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert mods <= {"__future__", "argparse", "dataclasses", "hashlib", "json", "os", "pathlib", "subprocess", "sys",
                    "tempfile", "time", "urllib", "s2s", "shutil", "html"}, mods


def test_runs_in_blenders_python():
    from tests.blender_safe import assert_blender_safe

    assert_blender_safe("s2s.sand3d")


# --- The gallery ------------------------------------------------------------------

def test_gallery_specs_size_and_label_every_asset(lib, tmp_path):
    import json

    rep = sand3d.baked_path(tmp_path, "x").parent / "report.json"
    rep.parent.mkdir(parents=True)
    rep.write_text(json.dumps({"douglas_fir": {"triangles": 41096, "bytes": 1670000}}))
    specs = {s["key"]: s for s in sand3d.gallery_specs(lib, tmp_path)}
    assert set(specs) == set(lib.assets)
    fir = specs["douglas_fir"]
    assert fir["label"] == "Douglas fir -> douglas-fir (realistic) · 199,428 -> 41,096 tris · 1.67 MB"
    assert fir["height_m"] > 10 and fir["baked"] is False  # a canopy tree, drawn at its mature height
    assert specs["salal"]["height_m"] < 2 and specs["river_boulder"]["kind"] == "rock"
    assert "mossy_boulder rock" in specs["river_boulder"]["label"]


def test_source_renders_come_from_the_pinned_revision(lib, tmp_path):
    import io

    rev = lib.revision
    rows = {"salal": {"render": {"src": f"https://x/--/{rev}/--/default/train/1/render/image.jpg?Sig=s"},
                      "cycles_path": "cycles/0000/a.webp"},
            "camas": {"render": {"src": "https://x/--/0123abc/--/default/train/2/render/image.jpg?Sig=s"},
                      "cycles_path": "cycles/0000/b.webp"}}
    asked = []

    def opener(url):
        asked.append(url)
        return io.BytesIO(b"img")

    got = sand3d.fetch_source_renders(tmp_path, lib, ["salal", "camas"], rows=rows, opener=opener)
    assert got["salal"]["url"] == f"https://x/--/{rev}/--/default/train/1/render/image.jpg"  # no signed query kept
    assert got["camas"]["url"] == f"{sand3d.BASE_URL}/{rev}/cycles/0000/b.webp"  # another revision: the pinned WebP
    assert sand3d.source_render_path(tmp_path, "salal").name == "salal.jpg"
    assert sand3d.source_render_path(tmp_path, "camas").name == "camas.webp"
    assert sand3d.fetch_source_renders(tmp_path, lib, ["salal"], rows=rows, opener=opener) == {}  # cached
    assert len(asked) == 2


def test_gallery_html_puts_the_source_beside_the_baked_views(lib, tmp_path):
    specs = [s for s in sand3d.gallery_specs(lib, tmp_path) if s["key"] == "salal"]
    (tmp_path / "salal_eye.png").write_bytes(b"x")
    html = sand3d.gallery_html(specs, tmp_path, tmp_path, lib)
    assert lib.attribution in html and lib.revision in html
    assert 'src="salal_eye.png"' in html and "no source render" in html and "not rendered" in html
