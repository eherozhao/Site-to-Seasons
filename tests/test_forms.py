"""The procedural plant forms (s2s.forms) and hardscape meshes
(s2s.scene_math.hardscape_meshes), checked without Blender."""

import numpy as np
import pytest

from s2s import forms, plants
from s2s.plan import VARIANTS
from tests.blender_safe import assert_blender_safe


@pytest.fixture(scope="module", params=[(f, v) for f in plants.FORMS for v in range(VARIANTS)], ids=str)
def form(request):
    return request.param, forms.build(*request.param)


def test_every_form_and_variant_is_unit_size(form):
    (name, _), f = form
    v = f.verts
    assert np.isfinite(v).all()
    assert np.abs(v[:, :2]).max() <= 0.5 + 1e-6, name
    assert v[:, 2].min() >= -1e-6 and v[:, 2].max() == pytest.approx(1.0, abs=1e-6), name
    assert len(f.part) == len(f.rand) == len(f.faces)
    assert set(np.unique(f.part)) <= {forms.LEAF, forms.ACCENT, forms.WOOD}
    assert ((0 <= f.rand) & (f.rand < 1)).all()


def test_forms_are_seeded_and_variants_differ():
    a, b = forms.build("tuft", 0), forms.build("tuft", 0)
    assert np.array_equal(a.verts, b.verts)
    c = forms.build("tuft", 1)
    assert len(c.verts) != len(a.verts) or not np.allclose(c.verts, a.verts)


def _coverage(f, axis_drop, cells=40, parts=(forms.LEAF, forms.ACCENT)):
    """Share of a cells x cells grid over the form's silhouette (projected
    along ``axis_drop``) hit by a leaf or accent face centre."""
    keep = [i for i in range(len(f.faces)) if f.part[i] in parts]
    c = np.array([f.verts[list(f.faces[i])].mean(axis=0) for i in keep])
    p = np.delete(c, axis_drop, axis=1)
    lo, hi = p.min(axis=0), p.max(axis=0)
    ij = np.clip(((p - lo) / (hi - lo + 1e-9) * cells).astype(int), 0, cells - 1)
    return len({tuple(x) for x in ij}) / cells**2


def test_trees_have_branching_wood_and_an_airy_irregular_crown():
    for v in range(VARIANTS):
        f = forms.build("tree", v)
        wood = f.part == forms.WOOD
        assert wood.sum() >= 60  # several stems and branch orders, not one trunk
        assert (f.part == forms.LEAF).sum() >= 400  # clustered leaf cards
        # See-through: from the side the crown leaves gaps (a sphere would fill ~0.8).
        assert _coverage(f, axis_drop=1) < 0.6
        # Irregular: the crown's outline is not a circle seen from above.
        leaf = np.array([f.verts[list(f.faces[i])].mean(axis=0) for i in np.nonzero(f.part == forms.LEAF)[0]])
        ang = np.arctan2(leaf[:, 1], leaf[:, 0])
        r = np.hypot(leaf[:, 0], leaf[:, 1])
        reach = [r[(ang >= a) & (ang < a + np.pi / 6)].max(initial=0) for a in np.linspace(-np.pi, np.pi, 12, endpoint=False)]
        assert np.std(reach) / np.mean(reach) > 0.08


def test_trunks_are_multi_stem_at_the_base():
    stems = [forms.stem_count(forms.build("tree", v)) for v in range(VARIANTS)]
    assert max(stems) >= 2


def test_grass_is_a_dense_clump_of_thin_blades():
    for v in range(VARIANTS):
        f = forms.build("tuft", v)
        assert f.elements >= 40
        widths = forms.blade_widths(f)
        assert np.median(widths) < 0.04  # thin, as a share of the clump's spread


def test_flowers_have_stems_and_heads_in_the_accent_colour():
    for v in range(VARIANTS):
        f = forms.build("flower", v)
        heads = f.part == forms.ACCENT
        assert heads.sum() >= 20
        z = np.array([f.verts[list(f.faces[i])].mean(axis=0)[2] for i in range(len(f.faces))])
        assert z[heads].mean() > z[~heads].mean() + 0.25  # heads stand above the leaves


def test_groundcover_is_a_carpet():
    f = forms.build("mat", 0)
    assert _coverage(f, axis_drop=2, cells=12) > 0.6


def test_forms_run_in_blenders_python():
    assert_blender_safe("s2s.forms")


# --- hardscape meshes -----------------------------------------------------------

def test_plank_walk_is_planks_across_the_line():
    from s2s import scene_math as sm
    from s2s.plan import Hardscape

    path = Hardscape("path", "LineString", ((0.0, 0.0), (10.0 * 3.2808, 0.0)), {"width_m": 1.2, "plank_m": 0.16, "gap_m": 0.04})
    flat = lambda x, y: 50.0  # noqa: E731
    meshes = sm.hardscape_meshes([path], ground=flat, to_scene=lambda x, y: (x / 3.2808, y / 3.2808))
    verts, quads, rand = meshes["Walk"]
    n_planks = len(quads) // 6
    assert n_planks == pytest.approx(10 / 0.2, abs=2)
    assert len(rand) == len(quads)
    assert verts[:, 2].min() == pytest.approx(50.0, abs=0.01)
    assert 50.02 < verts[:, 2].max() < 50.1  # boards lie on the ground
    span_y = verts[:, 1].max() - verts[:, 1].min()
    assert span_y == pytest.approx(1.2, abs=0.01)


def test_steps_rise_and_railing_stands_on_the_deck():
    from s2s import scene_math as sm
    from s2s.plan import Hardscape

    f = 3.2808
    steps = Hardscape("steps", "LineString", ((0, 0), (1.5 * f, 0)), {"width_m": 1.5, "height_m": 0.45, "count": 3})
    ring = ((1.5 * f, -1 * f), (4 * f, -1 * f), (4 * f, 1 * f), (1.5 * f, 1 * f), (1.5 * f, -1 * f))
    deck = Hardscape("deck", "Polygon", (ring,), {"height_m": 0.45})
    rail = Hardscape("railing", "LineString", ((2 * f, 0.9 * f), (3.9 * f, 0.9 * f)), {"height_m": 1.0, "post_spacing_m": 1.6})
    bench = Hardscape("bench", "LineString", ((-3 * f, 2 * f), (-1 * f, 2 * f)), {"width_m": 0.5, "height_m": 0.45})
    m = sm.hardscape_meshes([steps, deck, rail, bench], ground=lambda x, y: 0.0, to_scene=lambda x, y: (x / f, y / f))
    v, q, _ = m["Walk"]
    assert v[:, 2].max() == pytest.approx(0.45, abs=0.01)
    rv, rq, _ = m["Railing"]
    assert rv[:, 2].min() == pytest.approx(0.45, abs=0.01)  # on the deck top
    assert rv[:, 2].max() == pytest.approx(1.45, abs=0.01)
    bv, _, _ = m["Benches"]
    assert bv[:, 2].max() == pytest.approx(0.45, abs=0.01)


def test_flagstone_path_is_stones_on_a_gravel_bed_and_boulders_sit_in_the_ground():
    from s2s import scene_math as sm
    from s2s.plan import Hardscape

    f = 3.2808
    path = Hardscape("path", "LineString", ((0.0, 0.0), (10 * f, 0.0)), {"width_m": 1.2}, surface="flagstone")
    rock = Hardscape("boulder", "Point", ((5 * f, 3 * f),), {"size_m": 1.0})
    cedar = Hardscape("bench", "LineString", ((0, 2 * f), (2 * f, 2 * f)), {"width_m": 0.5, "height_m": 0.45}, surface="cedar")
    m = sm.hardscape_meshes([path, rock, cedar], ground=lambda x, y: 10.0, to_scene=lambda x, y: (x / f, y / f))
    assert set(m) == {"Gravel", "Stones", "Cedar"}
    gv, _, _ = m["Gravel"]
    assert gv[:, 2].max() == pytest.approx(10 + sm.GRAVEL_LIFT_M, abs=1e-6)
    flags = sm.hardscape_meshes([path], ground=lambda x, y: 10.0, to_scene=lambda x, y: (x / f, y / f))
    assert set(flags) == {"Gravel", "Stones"}
    assert len(flags["Stones"][1]) // 6 > 10  # flagstones, without the boulder
    sv, sq, _ = m["Stones"]
    top = sv[:, 2].max()
    assert 10.0 < top < 10.0 + 1.0  # the boulder, a third sunk, under 1 m tall
    near = sv[np.hypot(sv[:, 0] - 5, sv[:, 1] - 3) < 0.8]
    assert near[:, 2].min() < 10.0  # sunk into the ground


def test_woodland_habits_have_their_sun_rules():
    from s2s import zones

    assert zones.allowed("large_shrub", "rhododendron") == {"part_sun"}
    assert "shade" not in zones.allowed("large_shrub", "currant")
    assert "shade" in zones.allowed("small_shrub", "salal")
    assert "shade" in zones.allowed("perennial", "sedge")
    assert "full_sun" not in zones.allowed("perennial", "deer_fern")
