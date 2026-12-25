"""The stylize step (spike): restyle a Blender render toward a photoreal garden photo.

    python -m s2s.stylize prompt --plan plans/demo.geojson --season summer --years 10
    python -m s2s.stylize fetch --cache DIR
    python -m s2s.stylize run --render-dir R --plan P --season summer --years 10 \\
        --out-dir O --cache DIR [--seed 2026] [--no-depth] \\
        [--strength 0.6] [--canny-scale 0.6] [--depth-scale 0.6] [--tag-setting]

Blender keeps the geometry, the sun and where the plan put each plant; an
image model only changes how it looks. ``run`` is diffusers'
StableDiffusionXLControlNetUnionImg2ImgPipeline: SDXL img2img on a photoreal
checkpoint (RealVisXL V5.0), held to the frame by one ControlNet Union model
(xinsir ProMax) given the render's Blender depth pass (``render_task.py
--depth``) and the canny edges of the render together.

The prompt is built from the plan: its style (``pnw_woodland``,
``hill_country``, ``meadow``), the commonest plantings (the common name in
each species label), the path and bench, the season and the growth stage.
Each frame gets a fixed seed from ``--seed``, the season and the years.

``fetch`` downloads every file in FILES (the two weights and the diffusers
configs and tokenizers, each pinned to a repository revision) into
``<cache>/s2s-stylize/`` unless it is there, and checks its SHA-256 before
moving it into place. ``run`` then loads only from the cache, offline.

``run`` writes ``<out-dir>/stylized_<season>_y<years>.png`` and a ``.json``
with the prompt, seed, settings, model load time and generation time. With
``--tag-setting`` the name carries the setting too,
``stylized_<season>_y<years>_s70_c30_d60.png`` (strength, canny scale and
depth scale in hundredths), so a sweep's images can share one directory.

The module imports only the standard library at the top; torch, diffusers,
PIL, numpy and scikit-image are imported inside ``run``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import urllib.request
import zlib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

SEASONS = ("spring", "summer", "fall", "winter")
MAX_PLANTS = 4
MAX_TOKENS = 66  # estimate cap: CLIP reads 77 tokens (2 are start/end); the estimate runs about 6 low
SIZE = (1344, 768)  # an SDXL training size, 16:9 like the 1920x1080 render

# Sampling: strength under 1 keeps the render's colours and layout; the
# ControlNet keeps its depth and edges for most of the steps.
STEPS = 30  # diffusers runs about STEPS x STRENGTH of them in img2img
GUIDANCE = 5.0
STRENGTH = 0.6  # the defaults are The stylize step's; Settings overrides them
CONTROL_SCALE = 0.6  # both the canny and the depth scale
CONTROL_END = 0.8
CANNY_SIGMA = 2.0  # skimage.feature.canny on the grey render
CANNY_THRESHOLDS = (0.05, 0.15)  # low, high, of the 0-1 gradient

UNION_DEPTH = 1  # xinsir ControlNet Union control types
UNION_CANNY = 3

CACHE_SUBDIR = "s2s-stylize"
CHECKPOINT_DIR = "realvisxl-v5"
CONTROLNET_DIR = "controlnet-union-promax"
_RV = "https://huggingface.co/SG161222/RealVisXL_V5.0/resolve/ac93e0dda1f6d448cae19bbfab8c5e720a5e48bc/"
_CN = "https://huggingface.co/xinsir/controlnet-union-sdxl-1.0/resolve/801a4a3fa3d4c936f4feea95b98607bc6726f80c/"
CHECKPOINT = f"{CHECKPOINT_DIR}/RealVisXL_V5.0_fp16.safetensors"
CONTROLNET = f"{CONTROLNET_DIR}/diffusion_pytorch_model.safetensors"


@dataclass(frozen=True)
class CachedFile:
    url: str
    sha256: str


@dataclass(frozen=True)
class Model:
    path: str  # under the cache
    url: str
    sha256: str
    size: int
    licence: str
    licence_url: str


MODELS = {
    "RealVisXL V5.0 (fp16)": Model(
        CHECKPOINT, _RV + "RealVisXL_V5.0_fp16.safetensors",
        "6a35a7855770ae9820a3c931d4964c3817b6d9e3c6f9c4dabb5b3a94e5643b80", 6938065488,
        "CreativeML Open RAIL++-M",
        "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md",
    ),
    "ControlNet Union SDXL 1.0 ProMax": Model(
        CONTROLNET, _CN + "diffusion_pytorch_model_promax.safetensors",
        "9fae2e50cb431bfcbe05822b59ec2228df545ef27f711dea8949e9f4ed9f7cdc", 2513342408,
        "Apache-2.0", "https://www.apache.org/licenses/LICENSE-2.0",
    ),
}

# The diffusers configs and tokenizers from_single_file needs, from the same
# revision of the checkpoint's repository, so loading never goes online.
_RV_CONFIGS = {
    "model_index.json": "f15de0dfcd39efb54005fe7110fc07580dc7b90e73b2a7fb2ad4500381592e96",
    "scheduler/scheduler_config.json": "4276ecb13fc42b6667fe47bac67a376e99e4c26d477e189c4630dd7037a25a9a",
    "text_encoder/config.json": "c5975e04befd9ced7cb307e2b6e935449e775d1963445c139d0bae8abdfacc34",
    "text_encoder_2/config.json": "a07d5cbb8a2b6c5834e67008de0aee108bd6396edfe909ef7b6c08c21d5c4c07",
    "tokenizer/merges.txt": "0bc7695944744789d6fd6d0ab754bcbbb9e36f1c182df0a006d619ce70a1e052",
    "tokenizer/special_tokens_map.json": "c8227988aadac941e93b5ffef08b4add8ccbdb26404a62b3e41f61eef119b252",
    "tokenizer/tokenizer_config.json": "2edbd316072af0382bb999f82b007ad8af159d6277648e29b7747d72c3add791",
    "tokenizer/vocab.json": "fd67774a869730a6b27bf53d3e434e72054f2a825873c7af3bece183bb1f791e",
    "tokenizer_2/merges.txt": "0bc7695944744789d6fd6d0ab754bcbbb9e36f1c182df0a006d619ce70a1e052",
    "tokenizer_2/special_tokens_map.json": "a83f5831a70d1d21c057186d35aaa504894103d24ee905baa99bc7e83ceb70ee",
    "tokenizer_2/tokenizer_config.json": "6e6c80bd367c7b39df2d7add74577ffd79d0840f3aa96e3b5893b95230743bcf",
    "tokenizer_2/vocab.json": "fd67774a869730a6b27bf53d3e434e72054f2a825873c7af3bece183bb1f791e",
    "unet/config.json": "a7f46710bde141386d8b1249b16beabb769affd8873eb9c6def581e8a110798a",
    "vae/config.json": "5d301324288c14277bab2b284004b91b81faffc800202ddba59e401c82683959",
}

FILES = {
    **{f"{CHECKPOINT_DIR}/{rel}": CachedFile(_RV + rel, sha) for rel, sha in _RV_CONFIGS.items()},
    f"{CONTROLNET_DIR}/config.json": CachedFile(
        _CN + "config_promax.json", "6653ad6a0ed181f0d4a7225f1b1c037405d98573fbf0862b1ca3ab6c99b52c21"),
    **{m.path: CachedFile(m.url, m.sha256) for m in MODELS.values()},
}

# What each style's garden is, in words a photo caption would use.
STYLE_SCENES = {
    "pnw_woodland": (
        "Pacific Northwest woodland garden, Douglas fir, vine maple, mossy boulders"
    ),
    "hill_country": (
        "Texas Hill Country garden, live oak, limestone boulders, decomposed granite"
    ),
    "meadow": (
        "New Perennial meadow garden, ornamental grasses, airy multi-stem trees"
    ),
}

_SEASON_WORDS = {
    "pnw_woodland": {
        "spring": "spring, fresh green growth, pink blossom",
        "summer": "summer, lush greens, dappled sunlight",
        "fall": "fall, orange and red vine maple, golden light",
        "winter": "winter, evergreen ferns, bare branches, low sun",
    },
    "hill_country": {
        "spring": "spring, wildflowers, purple mountain laurel",
        "summer": "summer, bright sun, clear sky, silver foliage",
        "fall": "fall, pink muhly plumes, golden grasses",
        "winter": "winter, tawny dormant grasses, clear sky",
    },
    "meadow": {
        "spring": "spring, fresh green growth, early flowers",
        "summer": "summer, perennials in full flower, hazy light",
        "fall": "fall, seed heads, amber grasses",
        "winter": "winter, frosted seed heads, misty light",
    },
}


def _growth_words(years: int) -> str:
    if years <= 0:
        return "newly planted, young plants, mulch"
    if years < 6:
        return "filling in"
    return "mature, fully grown"


NEGATIVE = (
    "nsfw, people, person, car, text, watermark, signature, logo, cartoon, illustration, painting, "
    "3d render, cgi, video game, blurry, distorted, deformed, oversaturated"
)
PHOTO = "photo, eye level, photorealistic"


class StylizeError(RuntimeError):
    """A download or a stylize run failed."""


_TAG = re.compile(r"^s(\d+)_c(\d+)_d(\d+)$")


@dataclass(frozen=True)
class Settings:
    """How free the image model is: img2img strength (the share of the
    denoising steps that run) and the weight of each ControlNet input."""

    strength: float = STRENGTH
    canny_scale: float = CONTROL_SCALE
    depth_scale: float = CONTROL_SCALE

    def __post_init__(self):
        if not 0 < self.strength <= 1:
            raise ValueError(f"strength must be in (0, 1], got {self.strength}")
        for name in ("canny_scale", "depth_scale"):
            v = getattr(self, name)
            if not 0 <= v <= 2:
                raise ValueError(f"{name} must be in [0, 2], got {v}")

    @property
    def tag(self) -> str:
        """'s70_c30_d60': the three values in hundredths."""
        return "_".join(f"{k}{round(v * 100)}" for k, v in
                        (("s", self.strength), ("c", self.canny_scale), ("d", self.depth_scale)))

    @classmethod
    def from_tag(cls, tag: str) -> "Settings":
        m = _TAG.match(tag)
        if not m:
            raise ValueError(f"not a setting tag: {tag}")
        return cls(*(int(g) / 100 for g in m.groups()))


@dataclass(frozen=True)
class PlanSummary:
    style: str
    plants: tuple  # common names, most planted first
    path: str | None  # path surface
    bench: str | None  # bench material


@dataclass(frozen=True)
class Prompt:
    positive: str
    negative: str


# --- names and seeds -----------------------------------------------------------

def render_name(season: str, years: int) -> str:
    return f"render_{season}_y{years}.png"


def depth_name(season: str, years: int) -> str:
    return f"depth_{season}_y{years}.png"


def output_name(season: str, years: int, settings: Settings | None = None) -> str:
    tag = f"_{settings.tag}" if settings is not None else ""
    return f"stylized_{season}_y{years}{tag}.png"


_FRAME = re.compile(r"^(?:render|depth|stylized)_([a-z]+)_y(\d+)(?:_(s\d+_c\d+_d\d+))?\.png$")


def parse_frame(name: str | Path) -> tuple[str, int]:
    m = _FRAME.match(Path(name).name)
    if not m or m.group(1) not in SEASONS:
        raise ValueError(f"not a frame name: {name}")
    return m.group(1), int(m.group(2))


def parse_setting(name: str | Path) -> Settings | None:
    """The setting a tagged output name carries, or None for an untagged one."""
    m = _FRAME.match(Path(name).name)
    if not m:
        raise ValueError(f"not a frame name: {name}")
    return Settings.from_tag(m.group(3)) if m.group(3) else None


def task_seed(base: int, season: str, years: int) -> int:
    """A fixed seed per frame: the same base, season and years give the same image."""
    return zlib.crc32(f"{base}:{season}:{years}".encode()) & 0xFFFFFFFF


# --- the prompt ----------------------------------------------------------------

def common_name(species: str) -> str:
    """'Polystichum munitum (sword fern)' -> 'sword fern'; the first common name."""
    m = re.search(r"\(([^)]*)\)", species)
    return (m.group(1).split(",")[0] if m else species).strip()


def plan_summary(plan: str | Path) -> PlanSummary:
    doc = json.loads(Path(plan).read_text())
    counts: Counter = Counter()
    path = bench = None
    for f in doc.get("features", []):
        p = f.get("properties") or {}
        if p.get("kind") == "planting" and p.get("species"):
            counts[common_name(p["species"])] += 1
        elif p.get("kind") == "hardscape":
            if p.get("element") == "path" and path is None:
                path = p.get("surface")
            elif p.get("element") == "bench" and bench is None:
                bench = p.get("material")
    plants = tuple(name for name, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_PLANTS])
    return PlanSummary(doc.get("style", "pnw_woodland"), plants, path, bench)


def season_words(style: str, season: str) -> str:
    return _SEASON_WORDS[style][season]


def build_prompt(summary: PlanSummary, season: str, years: int) -> Prompt:
    if summary.style not in STYLE_SCENES:
        raise ValueError(f"no stylize words for style {summary.style!r}; add it to STYLE_SCENES")
    if season not in SEASONS:
        raise ValueError(f"unknown season {season!r}")
    # The content first, so nothing the plan says is past the 77-token cut.
    # A long plant list is cut, least planted first, until it fits.
    plants = list(summary.plants)
    while True:
        parts = [STYLE_SCENES[summary.style]]
        if plants:
            parts.append(", ".join(plants))
        if summary.path:
            parts.append(f"{summary.path} path")
        if summary.bench:
            parts.append(f"{summary.bench} bench")
        parts += [season_words(summary.style, season), _growth_words(years), PHOTO]
        text = ", ".join(parts)
        if token_estimate(text) <= MAX_TOKENS or not plants:
            break
        plants.pop()
    if token_estimate(text) > MAX_TOKENS:
        raise ValueError(f"prompt too long for CLIP ({token_estimate(text)} > {MAX_TOKENS} tokens): {text}")
    return Prompt(text, NEGATIVE)


def token_estimate(text: str) -> int:
    """An upper estimate of CLIP's token count: each word piece and mark, plus
    one more per long word (CLIP splits rare long words)."""
    words = re.findall(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]", text)
    return sum(1 + (len(w) > 8) for w in words)


# --- the model cache -------------------------------------------------------------

def _open_url(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "s2s-stylize"}), timeout=120)


def fetch(cache: str | Path) -> Path:
    """Download every file in FILES that is not in the cache, checking its
    sha256 before an atomic move into place. Returns the s2s-stylize dir."""
    root = Path(cache) / CACHE_SUBDIR
    for rel, f in FILES.items():
        target = root / rel
        if target.is_file():
            print(f"s2s cache: hit {rel}", flush=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        fd, tmp = tempfile.mkstemp(prefix=target.name + ".partial.", dir=target.parent)
        try:
            digest = hashlib.sha256()
            size = 0
            with os.fdopen(fd, "wb") as out, _open_url(f.url) as src:
                while chunk := src.read(1 << 22):
                    digest.update(chunk)
                    out.write(chunk)
                    size += len(chunk)
            if digest.hexdigest() != f.sha256:
                raise StylizeError(f"sha256 mismatch for {rel}: got {digest.hexdigest()}, want {f.sha256}")
            os.chmod(tmp, 0o644)
            os.replace(tmp, target)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        print(f"s2s cache: miss {rel}, {size / 1e6:.1f} MB downloaded and checked in "
              f"{time.monotonic() - t0:.1f} s", flush=True)
    return root


# --- the diffusers pipeline --------------------------------------------------------

def pipeline_kwargs(prompt: Prompt, seed_device: str = "cpu", depth: bool = True,
                    settings: Settings | None = None) -> dict:
    """The settings of one pipeline call, without the images and generator.

    With depth, the Union ControlNet gets one scale per control image, in
    control_mode order (depth, then canny); diffusers weights each image's
    conditioning by it. The stylize step passed one 0.6 float, which diffusers spreads
    to [0.6, 0.6], so the defaults give the same images."""
    s = settings or Settings()
    w, h = SIZE
    return {
        "prompt": prompt.positive,
        "negative_prompt": prompt.negative,
        "width": w,
        "height": h,
        "strength": s.strength,
        "num_inference_steps": STEPS,
        "guidance_scale": GUIDANCE,
        "controlnet_conditioning_scale": [s.depth_scale, s.canny_scale] if depth else s.canny_scale,
        "control_guidance_end": CONTROL_END,
        "control_mode": [UNION_DEPTH, UNION_CANNY] if depth else [UNION_CANNY],
    }


def run_meta(season: str, years: int, style: str, prompt: Prompt, seed: int, depth: bool,
             load_s: float, gen_s: float, device: str, settings: Settings | None = None) -> dict:
    s = settings or Settings()
    return {
        "render": render_name(season, years), "depth": depth_name(season, years) if depth else None,
        "season": season, "years": years, "style": style, "seed": seed, "size": list(SIZE),
        "steps": STEPS, "strength": s.strength, "guidance": GUIDANCE, "canny_scale": s.canny_scale,
        "depth_scale": s.depth_scale if depth else None, "setting": s.tag, "control_end": CONTROL_END, "models": sorted(MODELS), "device": device,
        "load_s": round(load_s, 2), "generate_s": round(gen_s, 2), **asdict(prompt),
    }


def _load_pipeline(root: Path):
    import torch
    from diffusers import (ControlNetUnionModel, DPMSolverMultistepScheduler,
                           StableDiffusionXLControlNetUnionImg2ImgPipeline)

    cuda = torch.cuda.is_available()
    dtype = torch.float16 if cuda else torch.float32
    cn = ControlNetUnionModel.from_pretrained(root / CONTROLNET_DIR, torch_dtype=dtype, local_files_only=True)
    pipe = StableDiffusionXLControlNetUnionImg2ImgPipeline.from_single_file(
        str(root / CHECKPOINT), config=str(root / CHECKPOINT_DIR), controlnet=cn, torch_dtype=dtype,
        local_files_only=True)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
    pipe.set_progress_bar_config(disable=True)
    device = "cuda" if cuda else "cpu"
    pipe.to(device)
    return pipe, (torch.cuda.get_device_name(0) if cuda else "cpu")


def _canny(image):
    import numpy as np
    from PIL import Image
    from skimage import feature

    grey = np.asarray(image.convert("L"), dtype=np.float64) / 255.0
    edges = feature.canny(grey, sigma=CANNY_SIGMA, low_threshold=CANNY_THRESHOLDS[0],
                          high_threshold=CANNY_THRESHOLDS[1])
    e = (edges * 255).astype(np.uint8)
    return Image.fromarray(np.stack([e] * 3, axis=-1))


def run(a: argparse.Namespace) -> int:
    render = Path(a.render_dir) / render_name(a.season, a.years)
    if not render.is_file():
        raise SystemExit(f"error: no render {render}")
    depth_file = Path(a.render_dir) / depth_name(a.season, a.years)
    use_depth = depth_file.is_file() and not a.no_depth
    summary = plan_summary(a.plan)
    prompt = build_prompt(summary, a.season, a.years)
    seed = task_seed(a.seed, a.season, a.years)
    settings = settings_from(a)
    out = Path(a.out_dir) / output_name(a.season, a.years, settings if a.tag_setting else None)
    root = Path(a.cache) / CACHE_SUBDIR
    missing = [rel for rel in FILES if not (root / rel).is_file()]
    if missing:
        raise SystemExit(f"error: the model cache lacks {missing[:3]}; run `python -m s2s.stylize fetch`")
    print(f"Stylizing {render.name} (seed {seed}, depth {'yes' if use_depth else 'no'}, "
          f"setting {settings.tag})", flush=True)
    print(f"prompt: {prompt.positive}", flush=True)

    import torch
    from PIL import Image

    t0 = time.monotonic()
    pipe, device = _load_pipeline(root)
    load_s = time.monotonic() - t0
    print(f"s2s timing: pipeline loaded on {device} in {load_s:.1f} s", flush=True)
    image = Image.open(render).convert("RGB").resize(SIZE, Image.LANCZOS)
    controls = [Image.open(depth_file).convert("RGB").resize(SIZE, Image.BILINEAR)] if use_depth else []
    controls.append(_canny(image))
    t1 = time.monotonic()
    # A CPU generator gives the same starting noise on any GPU.
    result = pipe(image=image, control_image=controls, generator=torch.Generator("cpu").manual_seed(seed),
                  **pipeline_kwargs(prompt, depth=use_depth, settings=settings)).images[0]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    gen_s = time.monotonic() - t1
    out.parent.mkdir(parents=True, exist_ok=True)
    result.save(out)
    if a.save_canny:
        controls[-1].save(out.with_name(f"canny_{a.season}_y{a.years}.png"))
    meta = run_meta(a.season, a.years, summary.style, prompt, seed, use_depth, load_s, gen_s, device, settings)
    if torch.cuda.is_available():
        meta["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"s2s stylize: {out.name} generated in {gen_s:.1f} s (load {load_s:.1f} s)", flush=True)
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m s2s.stylize", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prompt", "run"):
        p = sub.add_parser(name)
        p.add_argument("--plan", required=True, type=Path)
        p.add_argument("--season", required=True, choices=SEASONS)
        p.add_argument("--years", required=True, type=int)
        p.add_argument("--seed", type=int, default=2026, help="base seed; each frame's seed comes from it")
    r = sub.choices["run"]
    r.add_argument("--render-dir", required=True, type=Path)
    r.add_argument("--out-dir", required=True, type=Path)
    r.add_argument("--cache", required=True, type=Path, help="the model cache (see fetch)")
    r.add_argument("--no-depth", action="store_true", help="canny only, even when a depth pass exists")
    r.add_argument("--save-canny", action="store_true", help="also write the canny control image")
    r.add_argument("--strength", type=float, default=STRENGTH, help="img2img strength, (0, 1]")
    r.add_argument("--canny-scale", type=float, default=CONTROL_SCALE, help="ControlNet weight of the canny edges")
    r.add_argument("--depth-scale", type=float, default=CONTROL_SCALE, help="ControlNet weight of the depth pass")
    r.add_argument("--tag-setting", action="store_true", help="put the setting in the output name (sweeps)")
    f = sub.add_parser("fetch")
    f.add_argument("--cache", required=True, type=Path)
    return ap.parse_args(argv)


def settings_from(a: argparse.Namespace) -> Settings:
    try:
        return Settings(a.strength, a.canny_scale, a.depth_scale)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None


def main(argv: list[str] | None = None) -> int:
    a = parse_args(sys.argv[1:] if argv is None else argv)
    if a.cmd == "fetch":
        t0 = time.monotonic()
        fetch(a.cache)
        print(f"s2s timing: models ready in {time.monotonic() - t0:.1f} s", flush=True)
        return 0
    if a.cmd == "prompt":
        p = build_prompt(plan_summary(a.plan), a.season, a.years)
        print(json.dumps({"output": output_name(a.season, a.years), "seed": task_seed(a.seed, a.season, a.years),
                          **asdict(p)}, indent=2))
        return 0
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
