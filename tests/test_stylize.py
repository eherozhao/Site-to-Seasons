"""The stylize step (spike): the AI stylize step, offline.

s2s.stylize restyles a Blender render toward a photoreal garden with
diffusers: SDXL img2img held to the frame by ControlNet Union (the Blender
depth pass and the render's canny edges). These tests cover the prompt (from
the plan's style, plantings, hardscape and the season), output names, fixed
seeds, the pipeline settings, the SHA-256-checked model cache. No GPU, torch or network.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from s2s import stylize

REPO = Path(__file__).resolve().parents[1]
DEMO_PLAN = REPO / "plans" / "demo.geojson"
MINI_PLAN = REPO / "tests" / "fixtures" / "mini_plan.geojson"


def _hill_country_plan(tmp_path: Path) -> Path:
    feats = [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [0, 0]},
         "properties": {"kind": "planting", "category": "perennial", "species": sp, "habit": "x"}}
        for sp in ["Bouteloua curtipendula (sideoats grama)"] * 5
        + ["Muhlenbergia capillaris (Gulf muhly)"] * 4
        + ["Salvia greggii (autumn sage)"] * 3
        + ["Quercus fusiformis (Texas live oak)"]
    ]
    feats.append({"type": "Feature", "geometry": None,
                  "properties": {"kind": "viewpoint", "name": "persp"}})
    p = tmp_path / "plan.geojson"
    p.write_text(json.dumps({"type": "FeatureCollection", "style": "hill_country", "features": feats}))
    return p


# --- names and seeds -----------------------------------------------------------

def test_output_name_follows_the_render_name():
    assert stylize.output_name("summer", 10) == "stylized_summer_y10.png"
    assert stylize.output_name("winter", 0) == "stylized_winter_y0.png"
    assert stylize.render_name("fall", 3) == "render_fall_y3.png"
    assert stylize.depth_name("fall", 3) == "depth_fall_y3.png"


def test_render_names_parse_back_to_season_and_years():
    assert stylize.parse_frame("render_summer_y10.png") == ("summer", 10)
    assert stylize.parse_frame("output/render/depth_winter_y3.png") == ("winter", 3)
    with pytest.raises(ValueError):
        stylize.parse_frame("render_monsoon_y3.png")
    with pytest.raises(ValueError):
        stylize.parse_frame("notes.png")


def test_each_frame_has_a_fixed_seed():
    a = stylize.task_seed(2026, "summer", 10)
    assert a == stylize.task_seed(2026, "summer", 10)
    seeds = {stylize.task_seed(2026, s, y) for s in ("spring", "summer", "fall", "winter") for y in (0, 3, 10)}
    assert len(seeds) == 12
    assert stylize.task_seed(7, "summer", 10) != a
    assert all(0 <= s < 2**32 for s in seeds)


# --- the prompt ----------------------------------------------------------------

def test_common_names_come_from_the_species_labels():
    assert stylize.common_name("Polystichum munitum (sword fern)") == "sword fern"
    assert stylize.common_name("Leucophyllum frutescens (Texas sage, cenizo)") == "Texas sage"
    assert stylize.common_name("Moss") == "Moss"


def test_plan_summary_reads_style_plants_and_hardscape():
    s = stylize.plan_summary(DEMO_PLAN)
    assert s.style == "pnw_woodland"
    # The commonest plantings of the Spheres plan, most planted first.
    assert s.plants == ("foothill sedge", "tall Oregon grape", "sword fern", "salal")
    assert len(s.plants) <= stylize.MAX_PLANTS
    assert s.path == "flagstone"
    assert s.bench == "cedar"


def test_plan_summary_of_a_plan_without_hardscape(tmp_path):
    s = stylize.plan_summary(_hill_country_plan(tmp_path))
    assert s.style == "hill_country"
    assert s.plants[:3] == ("sideoats grama", "Gulf muhly", "autumn sage")
    assert s.path is None and s.bench is None


def test_prompt_is_grounded_in_the_style_plants_and_season():
    s = stylize.plan_summary(DEMO_PLAN)
    p = stylize.build_prompt(s, "winter", 10)
    pos = p.positive.lower()
    assert "pacific northwest woodland garden" in pos
    assert "sword fern" in pos and "salal" in pos
    assert "flagstone path" in pos and "cedar bench" in pos
    assert "winter" in pos
    assert "photo" in pos
    # Things the model must not add to the planting.
    neg = p.negative.lower()
    for word in ("people", "text", "watermark", "cartoon"):
        assert word in neg


def test_the_season_and_growth_change_the_prompt():
    s = stylize.plan_summary(DEMO_PLAN)
    summer = stylize.build_prompt(s, "summer", 10).positive
    winter = stylize.build_prompt(s, "winter", 10).positive
    young = stylize.build_prompt(s, "summer", 0).positive
    assert summer != winter and summer != young
    assert "newly planted" in young.lower()
    assert "mature" in summer.lower()


def test_every_prompt_fits_clips_77_tokens(tmp_path):
    # SDXL's text encoders read 77 tokens and silently drop the rest.
    for plan in (DEMO_PLAN, _hill_country_plan(tmp_path)):
        s = stylize.plan_summary(plan)
        for season in ("spring", "summer", "fall", "winter"):
            for years in (0, 3, 10):
                p = stylize.build_prompt(s, season, years)
                assert stylize.token_estimate(p.positive) <= stylize.MAX_TOKENS, p.positive
                assert stylize.token_estimate(p.negative) <= stylize.MAX_TOKENS


def test_the_plan_comes_before_the_photo_words():
    p = stylize.build_prompt(stylize.plan_summary(DEMO_PLAN), "summer", 10).positive
    assert p.index("sword fern") < p.index("photo")


def test_hill_country_prompt_is_texan(tmp_path):
    s = stylize.plan_summary(_hill_country_plan(tmp_path))
    pos = stylize.build_prompt(s, "summer", 10).positive.lower()
    assert "texas hill country" in pos
    assert "gulf muhly" in pos
    assert "fern" not in pos


def test_every_style_and_season_has_words():
    for style in stylize.STYLE_SCENES:
        for season in ("spring", "summer", "fall", "winter"):
            assert stylize.season_words(style, season)
    assert set(stylize.STYLE_SCENES) >= {"pnw_woodland", "hill_country", "meadow"}


def test_an_unknown_style_is_refused():
    s = stylize.PlanSummary("tropical", ("palm",), None, None)
    with pytest.raises(ValueError, match="tropical"):
        stylize.build_prompt(s, "summer", 10)


# --- the diffusers pipeline settings ----------------------------------------------

def test_settings_are_img2img_held_by_depth_and_canny():
    p = stylize.Prompt("a garden photo", "people")
    kw = stylize.pipeline_kwargs(p, seed_device="cpu", depth=True)
    assert kw["prompt"] == "a garden photo" and kw["negative_prompt"] == "people"
    assert 0.3 <= kw["strength"] < 1.0  # img2img: the render's colours and layout survive
    assert kw["control_mode"] == [stylize.UNION_DEPTH, stylize.UNION_CANNY]
    assert (kw["width"], kw["height"]) == stylize.SIZE
    assert kw["num_inference_steps"] == stylize.STEPS
    assert 0 < kw["control_guidance_end"] <= 1


def test_without_depth_the_canny_control_alone_holds_the_frame():
    kw = stylize.pipeline_kwargs(stylize.Prompt("a", "b"), seed_device="cpu", depth=False)
    assert kw["control_mode"] == [stylize.UNION_CANNY]


def test_union_control_types_match_controlnet_union_promax():
    # xinsir ControlNet Union: openpose 0, depth 1, hed 2, canny 3, ...
    assert (stylize.UNION_DEPTH, stylize.UNION_CANNY) == (1, 3)


def test_size_is_an_sdxl_size_close_to_16_by_9():
    w, h = stylize.SIZE
    assert w % 64 == 0 and h % 64 == 0 and abs(w / h - 16 / 9) < 0.05


def test_every_cached_file_is_pinned_to_one_revision_with_sha256():
    revs = set()
    for rel, f in stylize.FILES.items():
        assert re.fullmatch(r"[0-9a-f]{64}", f.sha256), rel
        m = re.fullmatch(r"https://huggingface\.co/([^/]+/[^/]+)/resolve/([0-9a-f]{40})/.+", f.url)
        assert m, f.url
        revs.add(m.groups())
        assert not rel.startswith("/") and ".." not in rel
    assert len(revs) == 2  # one revision of each repository
    assert {m.path for m in stylize.MODELS.values()} <= set(stylize.FILES)
    # The diffusers configs and tokenizers the single-file checkpoint needs.
    for rel in ("model_index.json", "unet/config.json", "vae/config.json", "tokenizer/vocab.json",
                "tokenizer_2/vocab.json", "scheduler/scheduler_config.json"):
        assert f"{stylize.CHECKPOINT_DIR}/{rel}" in stylize.FILES
    assert f"{stylize.CONTROLNET_DIR}/config.json" in stylize.FILES
    assert f"{stylize.CONTROLNET_DIR}/diffusion_pytorch_model.safetensors" in stylize.FILES


def _fake_fetch(monkeypatch, payloads):
    calls = []

    def opener(url):
        calls.append(url)
        import io
        return io.BytesIO(payloads[url])

    monkeypatch.setattr(stylize, "_open_url", opener)
    return calls


def test_fetch_downloads_checks_and_then_hits_the_cache(tmp_path, monkeypatch, capsys):
    import hashlib
    data = {"a/x.json": b"{}", "b/y.bin": b"weights"}
    files = {rel: stylize.CachedFile(f"https://huggingface.co/o/r/resolve/{'0' * 40}/{rel}",
                                     hashlib.sha256(body).hexdigest()) for rel, body in data.items()}
    monkeypatch.setattr(stylize, "FILES", files)
    calls = _fake_fetch(monkeypatch, {f.url: data[rel] for rel, f in files.items()})
    stylize.fetch(tmp_path)
    assert (tmp_path / stylize.CACHE_SUBDIR / "b/y.bin").read_bytes() == b"weights"
    assert len(calls) == 2
    stylize.fetch(tmp_path)
    assert len(calls) == 2  # cached
    out = capsys.readouterr().out
    assert out.count("s2s cache: miss") == 2 and out.count("s2s cache: hit") == 2


def test_fetch_refuses_a_bad_checksum_and_leaves_nothing(tmp_path, monkeypatch):
    files = {"a.bin": stylize.CachedFile(f"https://huggingface.co/o/r/resolve/{'0' * 40}/a.bin", "0" * 64)}
    monkeypatch.setattr(stylize, "FILES", files)
    _fake_fetch(monkeypatch, {files["a.bin"].url: b"tampered"})
    with pytest.raises(stylize.StylizeError, match="sha256"):
        stylize.fetch(tmp_path)
    assert list((tmp_path / stylize.CACHE_SUBDIR).rglob("*.bin")) == []
    assert list((tmp_path / stylize.CACHE_SUBDIR).rglob("*.partial*")) == []


def test_run_meta_records_prompt_seed_and_times():
    m = stylize.run_meta("summer", 10, "pnw_woodland", stylize.Prompt("p", "n"), seed=5, depth=True,
                         load_s=12.3, gen_s=4.56, device="NVIDIA L4")
    assert m["seed"] == 5 and m["load_s"] == 12.3 and m["generate_s"] == 4.56
    assert m["render"] == "render_summer_y10.png" and m["depth"] == "depth_summer_y10.png"
    assert m["positive"] == "p" and m["device"] == "NVIDIA L4"


def test_models_have_permissive_licences():
    assert len(stylize.MODELS) == 2
    for name, m in stylize.MODELS.items():
        assert m.licence in ("CreativeML Open RAIL++-M", "Apache-2.0"), name
        assert stylize.FILES[m.path].sha256 == m.sha256
        assert stylize.FILES[m.path].url == m.url


def test_models_are_recorded_in_data_readme():
    text = (REPO / "data" / "README.md").read_text()
    for m in stylize.MODELS.values():
        assert m.sha256 in text
        assert m.url in text
        assert m.licence in text


def test_stylize_imports_only_the_standard_library_at_the_top():
    # torch, diffusers, PIL, numpy and skimage are imported inside the GPU code
    # only, so the offline tests (and `prompt`, `fetch`) need none of them.
    import ast
    tree = ast.parse((REPO / "s2s" / "stylize.py").read_text())
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names.add(node.module.split(".")[0])
    assert names <= set(sys.stdlib_module_names) | {"__future__"}


def test_prompt_command_prints_the_prompt(capsys):
    assert stylize.main(["prompt", "--plan", str(DEMO_PLAN), "--season", "fall", "--years", "3", "--seed", "2026"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["output"] == "stylized_fall_y3.png"
    assert out["seed"] == stylize.task_seed(2026, "fall", 3)
    assert "fall" in out["positive"].lower()


def test_a_long_plant_list_is_cut_to_fit_not_failed():
    """Kerry Park's winter y0 prompt was 67 > 66 tokens and failed
    the stylize task twice. The least planted names are dropped until the
    prompt fits; the most planted stay first."""
    s = stylize.PlanSummary("pnw_woodland", ("Douglas fir", "vine maple", "tall Oregon grape", "red-flowering currant"),
                            "flagstone", "cedar")
    for season in ("spring", "summer", "fall", "winter"):
        for years in (0, 3, 10):
            p = stylize.build_prompt(s, season, years)
            assert stylize.token_estimate(p.positive) <= stylize.MAX_TOKENS, p.positive
            assert "Douglas fir, vine maple" in p.positive
    long = stylize.PlanSummary("pnw_woodland", ("supercalifragilistic expialidocious " * 6,), "flagstone", "cedar")
    p = stylize.build_prompt(long, "winter", 0)
    assert stylize.token_estimate(p.positive) <= stylize.MAX_TOKENS and "supercal" not in p.positive
