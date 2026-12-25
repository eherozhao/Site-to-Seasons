"""Planting styles: plants/styles/<style>.yaml.

A style is data, one file per style, so a city gets its own garden without
code. Each file holds:

* ``palette``: the plants the style may use, each a category of
  plants/categories.yaml with a habit, a bed spacing, example species per
  sun tier, the sun ``zones`` it may be planted in (s2s.zones) and its role;
* ``pick``: which palette entries go in which sun tier (``shade``,
  ``part``, ``sun``, ``full``, each also ``_edge`` for beds by the path,
  and ``canopy`` for beds under the style's canopy trees), and ``fallback``;
* ``canopy`` and ``understory``: the trees (habit and species) and the zones
  they go in; optional ``accents`` for the sunniest cells;
* ``hardscape``: path surface and width, bench material, boulder sizes, and
  optionally ``rocks``: limestone boulders, outcrops and rubble on
  the open ground;
* ``habits``: style habits added to the shared categories, each with its
  form, size scales and seasonal colour (the six categories and their growth
  curves stay shared);
* ``look``: sky, sun, haze, grade and the hardscape and ground colours
  scene.py renders with.

``bright_h`` splits part sun into ``part`` and the brighter ``sun`` tier.
Blender's Python has no PyYAML, so the files use the subset
s2s.plants.parse_yaml_subset reads. Standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from s2s import zones

REPO = Path(__file__).resolve().parents[1]
STYLES_DIR = REPO / "plants" / "styles"
TIERS = ("shade", "part", "sun", "full")
PICK_KEYS = tuple(f"{t}{e}" for t in TIERS for e in ("", "_edge")) + ("canopy",)
LOOK_KEYS = (
    "sky", "sky_horizon", "sky_zenith", "sky_full_at", "sun_energy", "sun_angle_deg", "fill_strength",
    "haze", "mist_start_m", "mist_depth_m", "mist_max", "saturation", "value", "glow", "bed_ground", "towers",
    "timber", "bench", "cedar", "flagstone", "gravel", "bark", "railing",
)
SURFACES = ("plank", "flagstone", "gravel")
LAYOUT_KEYS = ("m2_per_tree", "max", "lattice_m", "gap_m")
ROCK_KINDS = ("boulder", "outcrop", "rubble")  # hardscape.rocks kinds
BENCH_MATERIALS = ("stone", "cedar")


class StyleError(ValueError):
    """A style file is missing something or names something unknown."""


@dataclass(frozen=True)
class Plant:
    key: str
    category: str
    habit: str | None
    spacing_m: float
    species: dict  # tier -> example species label
    zones: frozenset
    role: str

    def species_for(self, tier: str) -> str:
        sp = self.species
        return sp.get(tier) or sp.get("sun") or sp.get("part") or sp.get("full") or next(iter(sp.values()))


@dataclass(frozen=True)
class Trees:
    trees: tuple  # ((habit or None, species), ...)
    zones: frozenset
    role: str
    layout: dict = field(default_factory=dict)  # M2_per_tree, max, lattice_m, gap_m (plangen's defaults when empty)


@dataclass(frozen=True)
class Style:
    name: str
    title: str
    description: str
    cities: tuple
    bright_h: float
    canopy_shadow_check: bool
    palette: dict  # key -> Plant
    pick: dict  # pick key -> tuple of palette keys
    fallback: tuple
    canopy: Trees
    understory: Trees
    hardscape: dict
    look: dict
    habits: dict = field(default_factory=dict)  # category -> {habit: raw mapping}
    accents: dict = field(default_factory=dict)

    def tier(self, hours: float) -> str:
        """The sun tier of a bed with ``hours`` of growing-season sun."""
        z = zones.zone(hours)
        if z == "shade":
            return "shade"
        if z == "full_sun":
            return "full"
        return "sun" if hours >= self.bright_h else "part"

    def allowed(self, category: str, habit: str | None) -> frozenset:
        """The zones a (category, habit) may go in under this style: the
        style's own rule for its habits and trees, else s2s.zones'."""
        for p in self.palette.values():
            if (p.category, p.habit) == (category, habit):
                return p.zones
        if category == "canopy_tree" and any(h == habit for h, _ in self.canopy.trees):
            return self.canopy.zones
        if category == "understory_tree" and any(h == habit for h, _ in self.understory.trees):
            return self.understory.zones
        return zones.allowed(category, habit)

    def fits(self, category: str, habit: str | None, hours: float) -> bool:
        return zones.zone(hours) in self.allowed(category, habit)


def _need(d: dict, key: str, where: str):
    if not isinstance(d, dict) or key not in d or d[key] is None and key not in ("habit",):
        raise StyleError(f"{where}: missing {key!r}")
    return d[key]


def _zones(v, where: str) -> frozenset:
    if not isinstance(v, list) or not v or any(z not in zones.ZONES for z in v):
        raise StyleError(f"{where}: zones must be a non-empty list of {zones.ZONES}, got {v!r}")
    return frozenset(v)


def _trees(d, where: str) -> Trees:
    trees = _need(d, "trees", where)
    if not isinstance(trees, list) or not trees:
        raise StyleError(f"{where}.trees: a non-empty list of {{habit, species}}")
    out = []
    for i, t in enumerate(trees):
        if not isinstance(t, dict) or not t.get("species"):
            raise StyleError(f"{where}.trees[{i}]: needs a species")
        out.append((t.get("habit"), str(t["species"])))
    layout = d.get("layout") or {}
    bad = sorted(set(layout) - set(LAYOUT_KEYS))
    if bad or any(isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0 for v in layout.values()):
        raise StyleError(f"{where}.layout: positive numbers among {LAYOUT_KEYS}, got {layout!r}")
    return Trees(tuple(out), _zones(_need(d, "zones", where), where), str(_need(d, "role", where)), dict(layout))


def parse_style(doc: dict, where: str = "style") -> Style:
    """Check and build a Style from a parsed style file."""
    if not isinstance(doc, dict):
        raise StyleError(f"{where}: not a mapping")
    name = str(_need(doc, "name", where))
    palette = {}
    for k, p in (_need(doc, "palette", where) or {}).items():
        pw = f"{where}.palette.{k}"
        species = _need(p, "species", pw)
        if not isinstance(species, dict) or not species or any(t not in TIERS + ("canopy",) for t in species):
            raise StyleError(f"{pw}: species maps tiers {TIERS} to labels")
        spacing = _need(p, "spacing_m", pw)
        if isinstance(spacing, bool) or not isinstance(spacing, (int, float)) or spacing <= 0:
            raise StyleError(f"{pw}: spacing_m must be a positive number")
        palette[str(k)] = Plant(str(k), str(_need(p, "category", pw)), p.get("habit"), float(spacing),
                                {str(a): str(b) for a, b in species.items()}, _zones(_need(p, "zones", pw), pw),
                                str(_need(p, "role", pw)))
    if not palette:
        raise StyleError(f"{where}: empty palette")
    pick_raw = _need(doc, "pick", where)
    pick = {}
    for key in PICK_KEYS:
        keys = pick_raw.get(key)
        if not isinstance(keys, list) or not keys:
            raise StyleError(f"{where}.pick: missing {key!r}")
        unknown = [k for k in keys if k not in palette]
        if unknown:
            raise StyleError(f"{where}.pick.{key}: not in the palette: {unknown}")
        pick[key] = tuple(keys)
    fallback = _need(doc, "fallback", where)
    if not isinstance(fallback, list) or any(k not in palette for k in fallback):
        raise StyleError(f"{where}.fallback: a list of palette keys")
    hard = _need(doc, "hardscape", where)
    path = _need(hard, "path", f"{where}.hardscape")
    if path.get("surface") not in SURFACES:
        raise StyleError(f"{where}.hardscape.path.surface: one of {SURFACES}")
    if _need(hard, "bench", f"{where}.hardscape").get("material") not in BENCH_MATERIALS:
        raise StyleError(f"{where}.hardscape.bench.material: one of {BENCH_MATERIALS}")
    _need(hard, "boulder", f"{where}.hardscape")
    rocks = hard.get("rocks")
    if rocks is not None:
        rw = f"{where}.hardscape.rocks"
        kinds = rocks.get("kinds") if isinstance(rocks, dict) else None
        if not isinstance(kinds, list) or not kinds or any(k not in ROCK_KINDS for k in kinds):
            raise StyleError(f"{rw}.kinds: a non-empty list of {ROCK_KINDS}")
        sizes = rocks.get("sizes_m") or {}
        if any(not isinstance(sizes.get(k), list) or len(sizes[k]) != 2 or not 0 < sizes[k][0] <= sizes[k][1]
               for k in kinds):
            raise StyleError(f"{rw}.sizes_m: [min, max] metres for every kind")
        for k in ("per_100_m2", "path_clear_m"):
            v = rocks.get(k)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
                raise StyleError(f"{rw}.{k}: a number >= 0")
        _need(rocks, "reason", rw)
    look = _need(doc, "look", where)
    missing = [k for k in LOOK_KEYS if k not in look]
    if missing:
        raise StyleError(f"{where}.look: missing {missing}")
    accents = doc.get("accents") or {}
    if accents and any(k not in palette for k in accents.get("keys") or []):
        raise StyleError(f"{where}.accents.keys: not all in the palette")
    return Style(
        name=name,
        title=str(_need(doc, "title", where)),
        description=str(doc.get("description") or ""),
        cities=tuple(doc.get("cities") or ()),
        bright_h=float(_need(doc, "bright_h", where)),
        canopy_shadow_check=bool(doc.get("canopy_shadow_check", True)),
        palette=palette,
        pick=pick,
        fallback=tuple(fallback),
        canopy=_trees(_need(doc, "canopy", where), f"{where}.canopy"),
        understory=_trees(_need(doc, "understory", where), f"{where}.understory"),
        hardscape=dict(hard),
        look=dict(look),
        habits=dict(doc.get("habits") or {}),
        accents=dict(accents),
    )


def _read(path: Path) -> dict:
    from s2s.plants import parse_yaml_subset

    text = path.read_text()
    try:
        import yaml
    except ImportError:
        return parse_yaml_subset(text)
    return yaml.safe_load(text)


def names(styles_dir: str | Path = STYLES_DIR) -> tuple:
    """Every style with a file, sorted."""
    d = Path(styles_dir)
    return tuple(sorted(p.stem for p in d.glob("*.yaml"))) if d.is_dir() else ()


@lru_cache(maxsize=None)
def _load(path: str) -> Style:
    p = Path(path)
    s = parse_style(_read(p), p.name)
    if s.name != p.stem:
        raise StyleError(f"{p}: name {s.name!r} does not match the file name")
    return s


def load_style(name: str, styles_dir: str | Path = STYLES_DIR) -> Style:
    path = Path(styles_dir) / f"{name}.yaml"
    if not path.is_file():
        raise StyleError(f"unknown style {name!r}; one of {names(styles_dir)}")
    return _load(str(path.resolve()))


def for_city(city: str, styles_dir: str | Path = STYLES_DIR) -> Style:
    """The style a city's sites are planted in (s2s.sources)."""
    from s2s import sources

    return load_style(sources.city(city).style, styles_dir)
