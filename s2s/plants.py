"""Plant categories: growth curves and seasonal looks.

Reads plants/categories.yaml. Runs inside Blender, whose Python has no
PyYAML, so when PyYAML is missing the file is read by ``parse_yaml_subset``,
which handles the subset the file uses and refuses anything else.

The growth curve is the one the Geometry Nodes tree in scene.py evaluates:

    f(years) = planted_fraction + (1 - planted_fraction) * min(1, years / years_to_maturity) ** curve_exponent
    height(years) = mature_height_m * f(years), spread likewise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CATEGORIES = REPO / "plants" / "categories.yaml"

CATEGORY_KEYS = ("canopy_tree", "understory_tree", "large_shrub", "small_shrub", "perennial", "groundcover")
SEASONS = ("spring", "summer", "fall", "winter")
FORMS = ("tree", "mound", "tuft", "mat", "flower", "fern", "small_tree", "conifer")
LEAVES = ("deciduous", "evergreen")


class CategoryError(ValueError):
    """plants/categories.yaml is malformed."""


@dataclass(frozen=True)
class Look:
    color: tuple[float, float, float]  # sRGB, 0-1
    foliage: float
    height_factor: float
    accent: tuple[float, float, float] | None = None  # bloom or plume colour; None: the foliage colour

    def __post_init__(self):
        if self.accent is None:
            object.__setattr__(self, "accent", self.color)


@dataclass(frozen=True)
class Habit:
    """A growth habit within a category: its shape, a height multiplier and
    its own seasonal looks (a perennial can be a grass, a fern or a flower)."""

    key: str
    label: str
    form: str
    height_scale: float
    looks: dict[str, Look]
    spread_scale: float = 1.0

    def look(self, season: str) -> Look:
        try:
            return self.looks[season]
        except KeyError:
            raise ValueError(f"unknown season {season!r}; one of {SEASONS}") from None

    @property
    def form_index(self) -> int:
        return FORMS.index(self.form)


@dataclass(frozen=True)
class PlantCategory:
    key: str
    index: int
    label: str
    form: str
    leaf: str
    mature_height_m: float
    mature_spread_m: float
    years_to_maturity: float
    planted_fraction: float
    curve_exponent: float
    looks: dict[str, Look]
    habits: dict[str, Habit] = None  # type: ignore[assignment]

    def habit(self, key: str | None = None) -> Habit:
        """``key`` from the category's habits, or with None the category's
        own form and looks."""
        if key is None:
            return Habit("default", self.label, self.form, 1.0, self.looks, 1.0)
        if not self.habits or key not in self.habits:
            raise ValueError(f"{self.key}: unknown habit {key!r}; one of {sorted(self.habits or {})}")
        return self.habits[key]

    def growth_fraction(self, years: float) -> float:
        if years < 0:
            raise ValueError(f"growth years must be >= 0, got {years}")
        progress = min(1.0, years / self.years_to_maturity)
        return self.planted_fraction + (1 - self.planted_fraction) * progress**self.curve_exponent

    def height_m(self, years: float) -> float:
        return self.mature_height_m * self.growth_fraction(years)

    def spread_m(self, years: float) -> float:
        return self.mature_spread_m * self.growth_fraction(years)

    def look(self, season: str) -> Look:
        try:
            return self.looks[season]
        except KeyError:
            raise ValueError(f"unknown season {season!r}; one of {SEASONS}") from None

    @property
    def form_index(self) -> int:
        return FORMS.index(self.form)


# --- reading -----------------------------------------------------------------


def _hex(value: object, where: str, name: str = "color") -> tuple[float, float, float]:
    if not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        raise CategoryError(f"{where}.{name} must be an sRGB hex like '#5a8f3e', got {value!r}")
    return tuple(int(value[i : i + 2], 16) / 255 for i in (1, 3, 5))  # type: ignore[return-value]


def _number(d: dict, name: str, where: str, lo: float, hi: float | None = None, lo_open: bool = False) -> float:
    if name not in d:
        raise CategoryError(f"{where}: missing {name}")
    v = d[name]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise CategoryError(f"{where}.{name} must be a number, got {v!r}")
    if (v <= lo if lo_open else v < lo) or (hi is not None and v > hi):
        bound = f"({lo}, {hi}]" if lo_open else f"[{lo}, {hi}]"
        raise CategoryError(f"{where}.{name} = {v} is outside {bound}")
    return float(v)


def _choice(d: dict, name: str, where: str, options: tuple[str, ...]) -> str:
    v = d.get(name)
    if v not in options:
        raise CategoryError(f"{where}.{name} must be one of {options}, got {v!r}")
    return v


def _looks(looks_raw: object, where: str) -> dict[str, Look]:
    if not isinstance(looks_raw, dict):
        raise CategoryError(f"{where}: missing looks")
    looks = {}
    for season in SEASONS:
        if season not in looks_raw:
            raise CategoryError(f"{where}.looks: missing {season}")
        lw = f"{where}.looks.{season}"
        look = looks_raw[season]
        if not isinstance(look, dict):
            raise CategoryError(f"{lw} must be a mapping")
        accent = look.get("accent")
        looks[season] = Look(
            color=_hex(look.get("color"), lw),
            foliage=_number(look, "foliage", lw, 0, 1, lo_open=True),
            height_factor=_number(look, "height_factor", lw, 0, 1, lo_open=True),
            accent=None if accent is None else _hex(accent, lw, "accent"),
        )
    return looks


def _habits(raw: object, where: str, form: str, looks: dict[str, Look]) -> dict[str, Habit]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise CategoryError(f"{where}.habits must be a mapping")
    out = {}
    for hk, hd in raw.items():
        hw = f"{where}.habits.{hk}"
        hd = hd or {}
        if not isinstance(hd, dict):
            raise CategoryError(f"{hw} must be a mapping")
        out[str(hk)] = Habit(
            key=str(hk),
            label=str(hd.get("label", hk)),
            form=_choice(hd, "form", hw, FORMS) if "form" in hd else form,
            height_scale=_number(hd, "height_scale", hw, 0, 3, lo_open=True) if "height_scale" in hd else 1.0,
            looks=_looks(hd["looks"], hw) if "looks" in hd else looks,
            spread_scale=_number(hd, "spread_scale", hw, 0, 3, lo_open=True) if "spread_scale" in hd else 1.0,
        )
    return out


def _category(key: str, index: int, d: object) -> PlantCategory:
    where = f"categories.{key}"
    if not isinstance(d, dict):
        raise CategoryError(f"{where} must be a mapping")
    looks = _looks(d.get("looks"), where)
    form = _choice(d, "form", where, FORMS)
    return PlantCategory(
        key=key,
        index=index,
        label=str(d.get("label", key)),
        form=form,
        leaf=_choice(d, "leaf", where, LEAVES),
        mature_height_m=_number(d, "mature_height_m", where, 0, lo_open=True),
        mature_spread_m=_number(d, "mature_spread_m", where, 0, lo_open=True),
        years_to_maturity=_number(d, "years_to_maturity", where, 0, lo_open=True),
        planted_fraction=_number(d, "planted_fraction", where, 0, 1, lo_open=True),
        curve_exponent=_number(d, "curve_exponent", where, 0, lo_open=True),
        looks=looks,
        habits=_habits(d.get("habits"), where, form, looks),
    )


def load_categories(path: str | Path = DEFAULT_CATEGORIES, style=None) -> dict[str, PlantCategory]:
    """The six categories, in file order, keyed by name. With ``style`` (an
    s2s.styles.Style or a style name) its habits are added to the categories;
    a style habit may not replace a shared one."""
    path = Path(path)
    text = path.read_text()
    try:
        import yaml
    except ImportError:
        doc = parse_yaml_subset(text)
    else:
        doc = yaml.safe_load(text)
    cats = (doc or {}).get("categories") if isinstance(doc, dict) else None
    if not isinstance(cats, dict):
        raise CategoryError(f"{path}: no 'categories' mapping")
    if set(cats) != set(CATEGORY_KEYS):
        missing = sorted(set(CATEGORY_KEYS) - set(cats))
        extra = sorted(set(cats) - set(CATEGORY_KEYS))
        raise CategoryError(f"{path}: need exactly the six categories {CATEGORY_KEYS}; missing {missing}, extra {extra}")
    out = {key: _category(key, i, d) for i, (key, d) in enumerate(cats.items())}
    if style is None:
        return out
    if isinstance(style, str):
        from s2s import styles

        style = styles.load_style(style)
    for cat_key, raw in (style.habits or {}).items():
        if cat_key not in out:
            raise CategoryError(f"style {style.name}: habits for unknown category {cat_key!r}")
        c = out[cat_key]
        extra = _habits(raw, f"style {style.name}.habits.{cat_key}", c.form, c.looks)
        clash = sorted(set(extra) & set(c.habits or {}))
        if clash:
            raise CategoryError(f"style {style.name}: habits {clash} already exist in {cat_key}")
        out[cat_key] = replace(c, habits={**(c.habits or {}), **extra})
    return out


# --- a YAML subset reader, for Blender's Python ------------------------------

_SCALAR_INT = re.compile(r"[-+]?\d+")
_SCALAR_FLOAT = re.compile(r"[-+]?(\d+\.\d*|\.\d+|\d+)([eE][-+]?\d+)?")


def _strip_comment(line: str) -> str:
    out, quote = [], None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            break
        out.append(ch)
    return "".join(out).rstrip()


def _scalar(token: str) -> object:
    t = token.strip()
    if not t:
        return None
    if t[0] in "&*!|>" or t.startswith("- "):
        raise CategoryError(f"YAML feature not supported here: {t!r}")
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'":
        return t[1:-1]
    low = t.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "~"):
        return None
    if _SCALAR_INT.fullmatch(t):
        return int(t)
    if _SCALAR_FLOAT.fullmatch(t):
        return float(t)
    return t


def _split_flow(body: str) -> list[str]:
    parts, depth, quote, cur = [], 0, None, []
    for ch in body:
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "\"'":
            quote = ch
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
            continue
        cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur))
    return parts


def _value(token: str) -> object:
    t = token.strip()
    if t.startswith("{") and t.endswith("}"):
        out = {}
        for part in _split_flow(t[1:-1]):
            k, sep, v = part.partition(":")
            if not sep:
                raise CategoryError(f"flow mapping entry without ':': {part!r}")
            out[str(_scalar(k))] = _value(v)
        return out
    if t.startswith("[") and t.endswith("]"):
        return [_value(p) for p in _split_flow(t[1:-1])]
    return _scalar(t)


def parse_yaml_subset(text: str) -> dict:
    """Parse block mappings (indented by spaces) whose leaves are scalars,
    quoted strings, or one-line flow mappings and lists. Raises
    CategoryError on anything else (sequences, anchors, multi-line strings)."""
    root: dict = {}
    stack: list[tuple[int, dict]] = [(-1, root)]
    blocks: list[tuple[dict, str]] = []  # (parent, key) of every "key:" with no inline value
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = _strip_comment(raw)
        if not line.strip() or line.strip() in ("---", "..."):
            continue
        if "\t" in line[: len(line) - len(line.lstrip())]:
            raise CategoryError(f"line {lineno}: tabs in indentation")
        indent = len(line) - len(line.lstrip(" "))
        body = line.strip()
        if body.startswith("- "):
            raise CategoryError(f"line {lineno}: block sequences are not supported")
        key, sep, rest = body.partition(":")
        if not sep or (rest and not rest.startswith(" ")):
            raise CategoryError(f"line {lineno}: expected 'key: value', got {body!r}")
        while stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        k = str(_scalar(key))
        if rest.strip():
            parent[k] = _value(rest)
        else:
            parent[k] = {}
            blocks.append((parent, k))
            stack.append((indent, parent[k]))
    for parent, k in reversed(blocks):
        if parent[k] == {}:
            parent[k] = None  # as PyYAML reads "key:" with nothing under it
    return root
