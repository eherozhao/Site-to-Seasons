"""Procedural plant forms, in numpy.

Each form is a unit-size mesh, base at the origin, 1 m across and 1 m tall;
the Geometry Nodes tree in scene.py scales it to the plant's spread and
height. Every face carries:

* ``part``: LEAF (foliage colour), ACCENT (flower, plume or berry colour)
  or WOOD (bark material);
* ``rand``: one random number per element (a leaf card, a blade, a frond),
  which the foliage material compares with the season's leaf cover, so a
  tree drops whole leaves in fall and stands bare in winter;
* ``element``: which element the face belongs to.

Forms (plants.FORMS): ``tree`` and ``small_tree`` (multi-stem trunk,
branching to three orders, clustered leaf cards with gaps; scene.py uses the
Sapling tree models in assets/plants/ for these instead, and the procedural
tree only when a model file is missing), ``mound`` (a shrub of leaf cards
in lumps), ``tuft`` (a clump of thin arching grass blades with plumes),
``mat`` (a groundcover carpet of overlapping leaves), ``flower`` (leaves,
stems and flower heads: spikes, flat umbels or daisies by variant) and
``fern`` (arching fronds with leaflets). ``build(form, variant)`` is
deterministic. No downloaded assets: everything is made here. Standard
library and numpy only, so it runs in Blender's Python.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import numpy as np

LEAF, ACCENT, WOOD = 0, 1, 2


@dataclass(frozen=True)
class Form:
    verts: np.ndarray  # (N, 3)
    faces: list  # tuples of vertex indices (tris and quads)
    part: np.ndarray  # (F,) LEAF / ACCENT / WOOD
    rand: np.ndarray  # (F,) in [0, 1), one value per element
    element: np.ndarray  # (F,)

    @property
    def elements(self) -> int:
        return len(np.unique(self.element[self.part != WOOD]))


class _Builder:
    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.verts: list = []
        self.faces: list = []
        self.part: list = []
        self.rand: list = []
        self.element: list = []
        self._el = -1
        self._r = 0.0

    def new_element(self) -> None:
        self._el += 1
        self._r = float(self.rng.random())

    def _add(self, pts, faces, part):
        base = len(self.verts)
        self.verts.extend(np.asarray(pts, dtype=float).tolist())
        for f in faces:
            self.faces.append(tuple(base + i for i in f))
            self.part.append(part)
            self.rand.append(0.0 if part == WOOD else self._r)
            self.element.append(self._el)

    def card(self, centre, w, h, normal=None, part=LEAF, up_bias=0.0, new=True):
        """A quad ``w`` x ``h`` at ``centre``, facing ``normal`` (random if None)."""
        n = _unit(self.rng.normal(size=3) if normal is None else np.asarray(normal, float))
        if up_bias:
            n = _unit(n + np.array([0, 0, up_bias]))
        a = _unit(np.cross(n, [0.0, 0.0, 1.0]) if abs(n[2]) < 0.95 else np.cross(n, [1.0, 0.0, 0.0]))
        b = np.cross(n, a)
        spin = self.rng.uniform(0, math.pi)
        a, b = a * math.cos(spin) + b * math.sin(spin), b * math.cos(spin) - a * math.sin(spin)
        c = np.asarray(centre, float)
        # A leaf, not a square: the tip narrower than the middle.
        pts = [c - a * w / 2, c - b * h / 2, c + a * w / 2 * 0.8, c + b * h / 2]
        if new:
            self.new_element()
        self._add(pts, [(0, 1, 2, 3)], part)

    def strip(self, points, widths, side, part=LEAF, new=True):
        """A ribbon along ``points`` (k, 3), ``widths`` (k,) wide across ``side``;
        ends in a point when the last width is 0."""
        if new:
            self.new_element()
        points = np.asarray(points, float)
        side = _unit(np.asarray(side, float))
        pts, faces = [], []
        for p, w in zip(points, widths):
            pts.extend([p - side * w / 2, p + side * w / 2])
        for i in range(len(points) - 1):
            faces.append((2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2))
        self._add(pts, faces, part)

    def tube(self, p0, p1, r0, r1, sides=5):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        d = _unit(p1 - p0)
        a = _unit(np.cross(d, [0.0, 0.0, 1.0]) if abs(d[2]) < 0.95 else np.cross(d, [1.0, 0.0, 0.0]))
        b = np.cross(d, a)
        pts = []
        for p, r in ((p0, r0), (p1, r1)):
            for k in range(sides):
                t = 2 * math.pi * k / sides
                pts.append(p + r * (a * math.cos(t) + b * math.sin(t)))
        faces = [(k, (k + 1) % sides, sides + (k + 1) % sides, sides + k) for k in range(sides)]
        self.new_element()
        self._add(pts, faces, WOOD)

    def finish(self) -> Form:
        v = np.array(self.verts, dtype=float)
        v[:, 2] -= min(0.0, v[:, 2].min())
        v[:, 2] = np.maximum(v[:, 2], 0.0)
        reach = np.abs(v[:, :2]).max()
        v[:, :2] *= 0.5 / reach
        v[:, 2] /= v[:, 2].max()
        return Form(
            v,
            self.faces,
            np.array(self.part, dtype=np.int8),
            np.array(self.rand, dtype=np.float64),
            np.array(self.element, dtype=np.int32),
        )


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


def _rotate(v, axis, angle):
    axis = _unit(axis)
    return v * math.cos(angle) + np.cross(axis, v) * math.sin(angle) + axis * (axis @ v) * (1 - math.cos(angle))


def _perp(d, rng):
    p = np.cross(d, rng.normal(size=3))
    return _unit(p)


# --- forms ------------------------------------------------------------------------

def _tree(b: _Builder, variant: int) -> None:
    rng = b.rng
    n_stems = (3, 2, 4)[variant % 3]
    depth = 3
    cluster_cards = 42

    def cluster(c, r):
        for _ in range(cluster_cards):
            off = rng.normal(size=3)
            off = _unit(off) * r * rng.random() ** 0.4
            b.card(c + off * np.array([1, 1, 0.75]), 0.034, 0.024, up_bias=0.6)

    def grow(p, d, length, radius, level):
        bend = _perp(d, rng) * rng.uniform(0.05, 0.18)
        mid = p + d * length / 2 + bend * length
        end = mid + _unit(d + bend * 0.5) * length / 2
        b.tube(p, mid, radius, radius * 0.85)
        b.tube(mid, end, radius * 0.85, radius * 0.65)
        if level == depth:
            cluster(end, rng.uniform(0.08, 0.13))
            if rng.random() < 0.7:
                cluster(mid, 0.07)
            return
        if level >= 2:
            cluster(mid + _perp(d, rng) * 0.04, 0.07)
        for _ in range(int(rng.integers(2, 4))):
            nd = _rotate(d, _perp(d, rng), rng.uniform(0.35, 0.85))
            nd = _unit(nd + np.array([0, 0, 0.25]))
            grow(end, nd, length * rng.uniform(0.62, 0.8), radius * 0.62, level + 1)

    for k in range(n_stems):
        a = 2 * math.pi * k / n_stems + rng.uniform(-0.4, 0.4)
        out = np.array([math.cos(a), math.sin(a), 0.0])
        base = out * rng.uniform(0.01, 0.04)
        tilt = rng.uniform(0.08, 0.32) if n_stems > 1 else rng.uniform(0.0, 0.1)
        d = _unit(np.array([0, 0, 1.0]) + out * math.tan(tilt))
        grow(base, d, rng.uniform(0.3, 0.38), 0.022, 1)


def _mound(b: _Builder, variant: int) -> None:
    rng = b.rng
    for k in range(4):  # a few short stems inside
        a = 2 * math.pi * k / 4
        b.tube((0, 0, 0), (0.15 * math.cos(a), 0.15 * math.sin(a), 0.35), 0.02, 0.012)
    lumps = [_unit(rng.normal(size=3) * np.array([1, 1, 0.6]) + np.array([0, 0, 0.4])) for _ in range(9 + variant)]
    # Many small leaves in lumps, so a shrub reads as foliage, not as chips;
    # a fifth of the cards take the accent (blossom, berries).
    for _ in range(1100):
        c = lumps[int(rng.integers(len(lumps)))]
        centre = np.array([0, 0, 0.42]) + c * np.array([0.42, 0.42, 0.38]) + rng.normal(size=3) * 0.08
        centre[2] = max(centre[2], 0.04)
        part = ACCENT if rng.random() < 0.2 else LEAF
        size = 0.032 if part == ACCENT else 0.042
        b.card(centre, size, size * 0.7, up_bias=0.4, part=part)


def _blade(b, base, out, height, lean, droop, width, side=None, part=LEAF, segs=4):
    t = np.linspace(0, 1, segs + 1)
    horiz = math.sin(lean) * height * t + droop * height * t**2
    vert = math.cos(lean) * height * t - 0.6 * droop * height * t**2
    pts = base + np.outer(horiz, out) + np.outer(vert, [0, 0, 1.0])
    widths = width * (1 - t) ** 0.7 + 1e-4
    b.strip(pts, widths, np.cross(out, [0, 0, 1.0]) if side is None else side, part=part)


def _tuft(b: _Builder, variant: int) -> None:
    rng = b.rng
    n = (64, 52, 76)[variant % 3]
    for _ in range(n):
        a = rng.uniform(0, 2 * math.pi)
        out = np.array([math.cos(a), math.sin(a), 0.0])
        base = out * rng.uniform(0.0, 0.1)
        lean = rng.uniform(0.05, 0.55)
        _blade(b, base, out, rng.uniform(0.55, 0.95), lean, rng.uniform(0.0, 0.35) * lean, rng.uniform(0.012, 0.022))
    for _ in range((8, 12, 6)[variant % 3]):  # flowering stems with plumes
        a = rng.uniform(0, 2 * math.pi)
        out = np.array([math.cos(a), math.sin(a), 0.0])
        base = out * rng.uniform(0.0, 0.06)
        top = rng.uniform(0.95, 1.15)
        lean = rng.uniform(0.0, 0.18)
        side = np.cross(out, [0, 0, 1.0])
        tip = base + out * math.sin(lean) * top + np.array([0, 0, math.cos(lean) * top])
        cut = base + (tip - base) * 0.7
        b.strip([base, cut], [0.006, 0.005], side)
        b.strip([cut, base + (tip - base) * 0.85, tip], [0.035, 0.03, 0.0], side, part=ACCENT, new=False)


def _mat(b: _Builder, variant: int) -> None:
    rng = b.rng
    for _ in range(170 + 20 * variant):
        r = 0.5 * math.sqrt(rng.random())
        a = rng.uniform(0, 2 * math.pi)
        z = 0.25 + 0.7 * (1 - (r / 0.5) ** 2) * rng.uniform(0.6, 1.0)
        b.card((r * math.cos(a), r * math.sin(a), z), 0.13, 0.1, normal=(0, 0, 1) + rng.normal(size=3) * 0.5)
    b.card((0, 0, 1.0), 0.05, 0.05, normal=(0, 0, 1))  # sets the unit height


def _flower(b: _Builder, variant: int) -> None:
    rng = b.rng
    for _ in range(26):  # basal leaves
        r = 0.32 * math.sqrt(rng.random())
        a = rng.uniform(0, 2 * math.pi)
        b.card((r * math.cos(a), r * math.sin(a), rng.uniform(0.04, 0.32)), 0.1, 0.06, up_bias=0.8)
    for _ in range((9, 12, 8)[variant % 3]):
        a = rng.uniform(0, 2 * math.pi)
        out = np.array([math.cos(a), math.sin(a), 0.0])
        base = out * rng.uniform(0.0, 0.1)
        h = rng.uniform(0.7, 1.0)
        lean = rng.uniform(0.02, 0.25)
        top = base + out * math.sin(lean) * h + np.array([0, 0, math.cos(lean) * h])
        side = np.cross(out, [0, 0, 1.0])
        b.strip([base, (base + top) / 2, top], [0.008, 0.007, 0.005], side)
        b.card((base + top) / 2 + out * 0.03, 0.06, 0.035, up_bias=0.5)  # a stem leaf
        if variant % 3 == 0:  # spike (Salvia, Veronica): florets up the top third
            for k in range(7):
                p = base + (top - base) * (0.68 + 0.05 * k)
                b.card(p + rng.normal(size=3) * 0.012, 0.035, 0.035, part=ACCENT)
        elif variant % 3 == 1:  # flat umbel (Achillea): a dome of small florets
            for _ in range(8):
                off = rng.normal(size=3) * np.array([0.04, 0.04, 0.008])
                b.card(top + off, 0.035, 0.035, normal=(0, 0, 1), part=ACCENT)
        else:  # daisy (Echinacea, Rudbeckia): one broad head, ray florets
            for k in range(6):
                t = 2 * math.pi * k / 6
                ray = np.array([math.cos(t), math.sin(t), -0.25])
                b.card(top + ray * 0.035, 0.045, 0.022, normal=(0, 0, 1) + ray * 0.3, part=ACCENT)


def _fern(b: _Builder, variant: int) -> None:
    rng = b.rng
    for k in range((12, 15, 10)[variant % 3]):
        a = 2 * math.pi * k / 12 + rng.uniform(-0.25, 0.25)
        out = np.array([math.cos(a), math.sin(a), 0.0])
        side = np.cross(out, [0, 0, 1.0])
        lean = rng.uniform(0.45, 0.95)
        length = rng.uniform(0.8, 1.0)
        droop = rng.uniform(0.25, 0.45)
        t = np.linspace(0, 1, 7)
        horiz = math.sin(lean) * length * t + droop * length * t**2
        vert = math.cos(lean) * length * t - 0.9 * droop * length * t**2
        rib = np.outer(horiz, out) + np.outer(vert, [0, 0, 1.0])
        b.strip(rib, np.full(len(t), 0.012), side)
        for i in range(1, len(t) - 1):
            size = 0.09 * (1 - t[i]) + 0.03
            for s in (-1, 1):
                p = rib[i] + side * s * size * 0.55
                # Leaflets belong to their frond: same element, same rand.
                b.card(p, size, size * 0.35, normal=np.array([0, 0, 1.0]) + out * 0.3, new=False)


BUILDERS = {"tree": _tree, "small_tree": _tree, "conifer": _tree, "mound": _mound, "tuft": _tuft, "mat": _mat, "flower": _flower, "fern": _fern}


def build(form: str, variant: int = 0) -> Form:
    if form not in BUILDERS:
        raise ValueError(f"unknown form {form!r}; one of {sorted(BUILDERS)}")
    rng = np.random.default_rng(zlib.crc32(f"{form}/{variant}".encode()))
    b = _Builder(rng)
    BUILDERS[form](b, variant)
    return b.finish()


def stem_count(f: Form) -> int:
    """Wood elements that start at the ground."""
    out = set()
    for i, face in enumerate(f.faces):
        if f.part[i] == WOOD and f.verts[list(face), 2].min() < 0.03:
            out.add(int(f.element[i]))
    return len(out)


def blade_widths(f: Form) -> np.ndarray:
    """Base width of every leaf strip (the first face of each leaf element)."""
    seen, widths = set(), []
    for i, face in enumerate(f.faces):
        e = int(f.element[i])
        if f.part[i] != LEAF or e in seen or len(face) != 4:
            continue
        seen.add(e)
        widths.append(float(np.linalg.norm(f.verts[face[1]] - f.verts[face[0]])))
    return np.array(widths)
