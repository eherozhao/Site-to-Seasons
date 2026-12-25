"""The 3D view of the demo site (s2s.export3d), without Blender.

The Blender half (s2s/export3d_blender.py) is tested by
tests/test_export3d_blender.py when S2S_BLENDER is set; here a small
hand-made export stands in for its output, so the staging, the plant
formula, the binary layouts, the size budget and viewer.json are checked
in a fraction of a second.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from s2s import export3d as ex
from s2s import export3d_blender as exb
from s2s import geo, viewer
from s2s.plants import SEASONS

REPO = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
LON, LAT = -122.35988, 47.62915
CRS = "EPSG:2926"


def _attrs(n: int = 6) -> dict:
    """Plant points as export3d_blender.py writes them: slots out of order,
    one neighbour tree (f0 = 1, never grows) and one perennial that dies back
    in winter (hf 0)."""
    rng = np.random.default_rng(1)
    a = {
        "position": np.column_stack([np.arange(n, dtype=np.float32), np.zeros(n), np.full(n, 100.0)]).astype(np.float32),
        "s2s_form": np.array([3, 0, 3, 0, 6, 6][:n], np.int32),
        "s2s_rot": np.linspace(0, math.pi, n).astype(np.float32),
        "s2s_vigor": np.ones(n, np.float32),
        "s2s_tint": np.linspace(0, 1, n).astype(np.float32),
        "s2s_hs": np.ones(n, np.float32), "s2s_ss": np.ones(n, np.float32),
        "s2s_h_mature": np.full(n, 10.0, np.float32), "s2s_s_mature": np.full(n, 4.0, np.float32),
        "s2s_f0": np.array([0.2, 1.0, 0.2, 0.2, 0.5, 0.5][:n], np.float32),
        "s2s_T": np.full(n, 10.0, np.float32), "s2s_k": np.ones(n, np.float32),
    }
    for i in range(4):
        a[f"s2s_col_{i}"] = np.tile(np.array([[0.1, 0.3, 0.05]], np.float32), (n, 1))
        a[f"s2s_acc_{i}"] = np.tile(np.array([[0.8, 0.2, 0.1]], np.float32), (n, 1))
        a[f"s2s_fol_{i}"] = np.full(n, 0.0 if SEASONS[i] == "winter" else 1.0, np.float32)
        hf = np.ones(n, np.float32)
        if SEASONS[i] == "winter":
            hf[4:] = 0.0
        a[f"s2s_hf_{i}"] = hf
    return a


def _terrain(nx: int = 9, ny: int = 7) -> dict:
    x = (np.arange(nx) - nx // 2) * 0.5
    y = (np.arange(ny) - ny // 2) * 0.5
    gx, gy = np.meshgrid(x, y)
    return {"x": x.astype(np.float32), "y": y.astype(np.float32), "z": (100 + 0.1 * gx + 0.2 * gy).astype(np.float32)}


FRAME = {"rotation_deg": 1.0, "z0": 100.0}


# ---------------------------------------------------------------- the plant formula


def test_plant_stage_follows_the_geometry_nodes_growth_curve():
    a = _attrs()
    y0 = ex.plant_stage(a, 0, "summer")
    assert y0["height"][0] == pytest.approx(0.2 * 10)  # f0 at planting
    y5 = ex.plant_stage(a, 5, "summer")
    assert y5["height"][0] == pytest.approx((0.2 + 0.8 * 0.5) * 10)
    y20 = ex.plant_stage(a, 20, "summer")
    assert y20["height"][0] == pytest.approx(10) and y20["spread"][0] == pytest.approx(4)
    assert ex.plant_stage(a, 0, "summer")["height"][1] == pytest.approx(10)  # a neighbour tree never grows
    assert ex.plant_stage(a, 10, "winter")["height"][4] == 0  # cut back in winter


def test_looks_are_deduplicated_and_in_srgb():
    table, look = ex.looks(_attrs())
    assert len(table) == 2 and set(look) == {0, 1}  # the dieback perennials differ in winter only
    t = table[0]
    assert t["color"][0] == [round(255 * ex.linear_to_srgb(c)) for c in (0.1, 0.3, 0.05)]
    assert t["foliage"] == [1.0, 1.0, 1.0, 0.0]


def test_plants_binary_sorts_by_form_and_turns_into_true_north():
    a = _attrs()
    blob, meta = ex.plants_binary(a, FRAME)
    assert meta["count"] == 6 and meta["years"] == [0, 3, 10]
    assert meta["ranges"] == {0: {"start": 0, "count": 2}, 3: {"start": 2, "count": 2}, 6: {"start": 4, "count": 2}}
    for spec in meta["arrays"].values():
        assert spec["offset"] % 4 == 0
    lay = meta["arrays"]
    pos = np.frombuffer(blob, "<f4", 6 * 3, lay["position"]["offset"]).reshape(6, 3)
    # slot 0 holds points 1 and 3: (1, 0) and (3, 0) turned 1 degree counterclockwise, z - z0
    assert pos[0] == pytest.approx([math.cos(math.radians(1)), math.sin(math.radians(1)), 0.0], abs=1e-5)
    assert pos[1][:2] == pytest.approx([3 * math.cos(math.radians(1)), 3 * math.sin(math.radians(1))], abs=1e-5)
    height = np.frombuffer(blob, "<f4", 6 * 3, lay["height"]["offset"]).reshape(6, 3)
    assert height[2] == pytest.approx([2.0, 2.0 + 8 * 0.3, 10.0])  # point 0 at years 0, 3, 10
    yaw = np.frombuffer(blob, "<f4", 6, lay["yaw"]["offset"])
    assert yaw[0] == pytest.approx(math.degrees(a["s2s_rot"][1]) + 1.0, abs=1e-4)
    assert len(blob) >= lay["tint"]["offset"] + 6


def test_thin_faces_keeps_the_budget_and_the_cover():
    rand = np.linspace(0, 1, 1000, endpoint=False)
    keep, grow = exb.thin_faces(rand, 250)
    assert keep.sum() == 250 and grow == pytest.approx(2.0)  # area kept: 250 * 2^2 = 1000
    again, _ = exb.thin_faces(rand, 250)
    assert (keep == again).all()
    # an even sample: every leaf quarter (the season's leaf drop) keeps about a quarter of the cards
    q = np.minimum((rand[keep] * 4).astype(int), 3)
    assert np.bincount(q).min() > 40
    keep, grow = exb.thin_faces(rand[:100], 250)
    assert keep.all() and grow == 1.0
    assert exb.safe_name("S2S tree.001") == "S2S_tree_001"


# ---------------------------------------------------------------- ground and parcel


def test_ground_mesh_drapes_the_sun_raster_pixel_for_pixel():
    t = _terrain()
    blob, meta = ex.ground_binary(t, FRAME, {"width": 9, "height": 7}, step=2)
    # every other vertex plus the last row and column: 5 x 4
    assert meta["vertices"] == 20 and meta["triangles"] == 2 * 4 * 3 and meta["draped"]
    lay = meta["arrays"]
    uv = np.frombuffer(blob, "<f4", 40, lay["texCoord"]["offset"]).reshape(4, 5, 2)
    assert uv[0, 0] == pytest.approx([0.5 / 9, 6.5 / 7])  # south-west vertex: bottom image row
    assert uv[-1, -1] == pytest.approx([8.5 / 9, 0.5 / 7])  # north-east: top row, last column
    pos = np.frombuffer(blob, "<f4", 60, lay["position"]["offset"]).reshape(4, 5, 3)
    assert pos[..., 2].min() == pytest.approx(-0.2 * 1.5 - 0.1 * 2, abs=1e-4)
    nrm = np.frombuffer(blob, "<f4", 60, lay["normal"]["offset"]).reshape(4, 5, 3)
    assert np.linalg.norm(nrm, axis=-1) == pytest.approx(np.ones((4, 5)), abs=1e-5)
    idx = np.frombuffer(blob, "<u4", 24 * 3, lay["indices"]["offset"])
    assert idx.max() == 19
    with pytest.raises(ex.ExportError, match="9 x 7"):
        ex.ground_binary(t, FRAME, {"width": 10, "height": 7})


def test_parcel_outline_sits_on_the_ground():
    x0, y0 = geo.from_lonlat(LON, LAT, CRS)
    meta = {"s2s_crs": CRS, "s2s_origin_x": x0, "s2s_origin_y": y0}
    ft = 1 / 0.3048006096012192
    ring = [geo.to_lonlat(x0 + dx * ft, y0 + dy * ft, CRS) for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
    parcel = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": {
        "type": "Polygon", "coordinates": [[list(p) for p in ring]]}}]}
    rings = ex.parcel_outline(parcel, meta, _terrain(), {"rotation_deg": 0.0, "z0": 100.0})
    assert len(rings) == 1
    pts = np.array(rings[0])
    assert pts[0] == pytest.approx(pts[-1])
    assert pts[:, :2].min() == pytest.approx(-1, abs=0.01) and pts[:, :2].max() == pytest.approx(1, abs=0.01)
    # the plane z = 100 + 0.1 x + 0.2 y, lifted PARCEL_LIFT_M
    for x, y, z in pts:
        assert z == pytest.approx(0.1 * x + 0.2 * y + ex.PARCEL_LIFT_M, abs=0.02)


def test_material_colours_name_every_scene_material():
    c = ex.material_colours("pnw_woodland")
    for name in ("S2S Paving", "S2S Mulch", "S2S Street", "S2S Sidewalk", "S2S Lawn", "S2S Walls", "S2S Roofs",
                 "S2S Occluder", "S2S Cedar", "S2S Stone", "S2S Gravel", "S2S Bark", "S2S Timber", "S2S Bench",
                 "S2S Railing"):
        assert name in c and all(0 <= v <= 1 for v in c[name]), name
    assert c["S2S Lawn"] == [round(ex.srgb_to_linear(v), 4) for v in ex.hex_rgb("#5b7447")]


def test_any_batch_site_exports_and_the_path_is_checked(tmp_path):
    """The Kerry-only allowlist is gone; any <city>/<PIN> exports,
    from the local site.blend or else the pipeline's prepare/site.blend."""
    assert not hasattr(ex, "DEMO_SITES")
    p = ex.site_paths("seattle/1731800300/", tmp_path)
    assert p.blend == tmp_path / "build/sites/seattle/1731800300/site.blend"
    assert p.viewer == tmp_path / "output/sites/seattle/1731800300"
    assert ex.site_paths("seattle/0000000001", tmp_path).site == "seattle/0000000001"  # fictional parcel
    built = tmp_path / "output/sites/austin/0206010701/prepare/site.blend"
    built.parent.mkdir(parents=True)
    built.write_bytes(b"x")
    assert ex.site_paths("austin/0206010701", tmp_path).blend == built
    for bad in ("paris/123", "seattle/../x", "seattle/1/2", "seattle/"):
        with pytest.raises(ex.ExportError, match="<city>/<PIN>"):
            ex.site_paths(bad, tmp_path)


# ---------------------------------------------------------------- staging and the budget


def _fake_export(tmp_path: Path) -> tuple[Path, Path]:
    """A Blender export for the plant fixture and a staged viewer folder."""
    work, view = tmp_path / "work", tmp_path / "viewer"
    (work / "forms").mkdir(parents=True)
    view.mkdir()
    glb = b"glTF" + b"\0" * 60
    (work / "scene.glb").write_bytes(glb)
    slots = []
    for slot, form in ((0, "tree"), (1, "tree"), (3, "mound"), (6, "flower")):
        pieces = {}
        for piece in ("wood", "leaf0", "leaf3"):
            rel = f"forms/m{slot}_{piece}.glb"
            (work / rel).write_bytes(glb)
            pieces[piece] = {"file": rel, "faces": 10}
        slots.append({"slot": slot, "object": f"Form{slot:02d}_{form}_0", "form": form, "mesh": f"m{slot}",
                      "pieces": pieces if slot != 1 else {}})
    x0, y0 = geo.from_lonlat(LON, LAT, CRS)
    meta = {"s2s_crs": CRS, "s2s_origin_x": x0, "s2s_origin_y": y0, "s2s_lon": LON, "s2s_lat": LAT,
            "s2s_timezone": "America/Los_Angeles", "s2s_pin": "1731800300", "s2s_style": "pnw_woodland"}
    (work / "export.json").write_text(json.dumps({"meta": meta, "frame": FRAME, "plants": 6, "slots": slots,
                                                  "static": {"Context": 12}, "missingColours": []}))
    np.savez(work / "plants.npz", **_attrs())
    np.savez(work / "terrain.npz", **_terrain())
    (view / "sun_hours").mkdir()
    (view / "sun_hours" / "sun_hours.json").write_text(json.dumps({"width": 9, "height": 7, "year": "2026"}))
    (view / "viewer.json").write_text(json.dumps({"site": {"pin": "1731800300"}, "renders": {}}))
    return work, view


def test_build_and_stage_write_the_3d_view_and_name_it_in_viewer_json(tmp_path):
    work, view = _fake_export(tmp_path)
    v = ex.build(work, view)
    assert v["origin"]["lon"] == LON and v["frame"]["z0"] == 100.0
    assert [s["slot"] for s in v["plants"]["slots"]] == [0, 3, 6]  # slot 1 has no plants
    assert v["plants"]["slots"][1] == {"slot": 3, "form": "mound", "start": 2, "count": 2,
                                       "pieces": {p: {"file": f"forms/m3_{p}.glb", "faces": 10}
                                                  for p in ("wood", "leaf0", "leaf3")}}
    assert set(v["sun"]) == set(SEASONS) and v["year"] == 2026
    assert v["sun"]["summer"]["elevation"] > v["sun"]["winter"]["elevation"] > 0
    assert v["totalBytes"] < v["budgetBytes"] == 10_000_000
    assert "plants.bin" in v["sizes"] and "forms/m6_leaf3.glb" in v["sizes"]
    out = ex.stage(work, view)
    assert out == view / "3d" / "view3d.json"
    assert (view / "3d" / "forms" / "m0_wood.glb").is_file() and not (view / "3d.new").exists()
    assert json.loads((view / "viewer.json").read_text())["view3d"] == viewer.VIEW3D == ex.VIEW3D_JSON
    # restaging replaces the folder
    (view / "3d" / "stale.glb").write_bytes(b"x")
    ex.stage(work, view)
    assert not (view / "3d" / "stale.glb").exists()


def test_over_the_budget_nothing_is_staged(tmp_path):
    work, view = _fake_export(tmp_path)
    with pytest.raises(ex.ExportError, match="over the 0.001 MB budget"):
        ex.build(work, view, budget_mb=0.001)
    assert not (view / "3d").exists()
    assert ex.main(["--root", str(tmp_path), "--work-dir", str(work), "--viewer-dir", str(view), "--reuse",
                    "--budget-mb", "0.001"]) == 1
    assert ex.main(["--root", str(tmp_path), "--work-dir", str(work), "--viewer-dir", str(view), "--reuse"]) == 0
    assert (view / "3d" / "view3d.json").is_file()


def test_main_refuses_a_bad_site_and_a_missing_blend(tmp_path, capsys):
    assert ex.main(["--site", "paris/0219160515", "--root", str(tmp_path)]) == 1
    assert "<city>/<PIN>" in capsys.readouterr().err
    work, view = _fake_export(tmp_path)
    assert ex.main(["--root", str(tmp_path), "--viewer-dir", str(view)]) == 1
    assert "site.blend not found" in capsys.readouterr().err


def test_an_over_budget_site_loses_its_stale_tab_and_all_lists_it(tmp_path, monkeypatch, capsys):
    """Over the budget a site gets no 3D tab (an old one is removed),
    and --all goes on with the other sites and lists it in the summary."""
    work, view = _fake_export(tmp_path)
    (view / "3d").mkdir()
    (view / "3d" / "view3d.json").write_text("{}")
    with pytest.raises(ex.OverBudget):
        ex.export_site(ex.Paths("seattle/1", view / "none.blend", view, work), "blender", 0.001, None, reuse=True)
    assert not (view / "3d").exists()
    done = []

    def fake(p, blender, budget_mb, year, reuse=False):
        if p.site == "austin/2":
            raise ex.OverBudget("the 3D view is 12.00 MB, over the 10 MB budget")
        if p.site == "vancouver/3":
            raise ex.ExportError("blender failed (1)")
        done.append(p.site)
        return {"totalBytes": 4_200_000}

    monkeypatch.setattr(ex, "export_site", fake)
    summary = ex.export_all(["seattle/1", "austin/2", "vancouver/3"], tmp_path, "blender", 10.0)
    assert done == ["seattle/1"]
    assert summary["exported"] == {"seattle/1": 4_200_000}
    assert list(summary["overBudget"]) == ["austin/2"] and list(summary["failed"]) == ["vancouver/3"]
    assert json.loads((tmp_path / "build/export3d/summary.json").read_text()) == summary


def test_viewer_json_names_the_3d_view_and_video_only_when_staged(tmp_path):
    from s2s import site as sites

    s = sites.Site("x", "X", "1 Main St", "123", "p.geojson", "t.laz")
    assert viewer.index(tmp_path, s)["view3d"] is None and viewer.index(tmp_path, s)["video"] is None
    (tmp_path / "3d").mkdir()
    (tmp_path / "3d" / "view3d.json").write_text("{}")
    (tmp_path / "video").mkdir()
    (tmp_path / "video" / "turntable.mp4").write_bytes(b"")
    assert viewer.index(tmp_path, s)["view3d"] == "3d/view3d.json"
    assert viewer.index(tmp_path, s)["video"] == "video/turntable.mp4"
    assert viewer.index(tmp_path, s, garden={"designed": False, "note": "n"})["view3d"] is None
    for f in ("view3d.js", "view3d_lib.js", "view3d.css"):
        assert f in viewer.PAGE_FILES and (REPO / "viewer" / f).is_file()


def test_page_loads_the_3d_scripts_after_app_js_and_nothing_from_the_network():
    html = (REPO / "viewer" / "index.html").read_text()
    assert html.index('src="app.js"') < html.index('src="view3d_lib.js"') < html.index('src="view3d.js"')
    assert 'href="view3d.css"' in html
    for f in ("view3d.js", "view3d_lib.js", "view3d.css"):
        text = (REPO / "viewer" / f).read_text()
        assert "http://" not in text and "https://" not in text, f


@pytest.mark.skipif(NODE is None, reason="node is not on PATH")
def test_view3d_lib_in_node():
    proc = subprocess.run([NODE, "--test", str(REPO / "tests" / "view3d_lib.test.js")], capture_output=True,
                          text=True, timeout=60, env=dict(os.environ))
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_triangles_and_ngons_become_quads_for_the_sand3d_forms():
    """The baked Sand3D forms are triangles (The 3D export assumed quads).
    A triangle becomes a quad repeating its last corner; an n-gon is fanned
    into such quads; each piece keeps its face's index for the attributes."""
    lv = np.array([0, 1, 2, 3,  4, 5, 6,  7, 8, 9, 10, 11], np.int32)
    start = np.array([0, 4, 7], np.int32)
    total = np.array([4, 3, 5], np.int32)
    q, face = exb.as_quads(lv, start, total)
    assert q.tolist() == [[0, 1, 2, 3], [4, 5, 6, 6], [7, 8, 9, 9], [7, 9, 10, 10], [7, 10, 11, 11]]
    assert face.tolist() == [0, 1, 2, 2, 2]
    q, face = exb.as_quads(lv[:4], start[:1], total[:1])
    assert q.tolist() == [[0, 1, 2, 3]] and face.tolist() == [0]


def test_the_context_ground_is_collapsed_without_a_planar_dissolve():
    """The planar dissolve ran over 10 minutes on Republic Square's
    flat 468k-face context (collapse alone: 8 s), so the ground is only
    triangulated and collapsed."""
    dec = ex.settings()["decimate"]["Context"]
    assert "angle_deg" not in dec and 0 < dec["ratio"] <= 0.1
    d = ex.settings()["decimate"]
    assert ex.decimate_for("Rock012_limestone_boulder", d) == d["Rock*"] and ex.decimate_for("Context", d) == dec
    assert ex.decimate_for("Buildings", d) is None
