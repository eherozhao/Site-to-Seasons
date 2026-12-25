from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures"


@pytest.fixture
def fixtures() -> Path:
    return FIXTURES


@pytest.fixture
def repo() -> Path:
    return REPO


@pytest.fixture(autouse=True, scope="session")
def _no_home_sand3d_cache(tmp_path_factory):
    """Tests never read the Sand3D cache in ~/.cache; a test that
    wants baked models makes its own (see tests/test_scene_sand3d.py)."""
    import os

    old = os.environ.get("S2S_SAND3D_CACHE")
    os.environ["S2S_SAND3D_CACHE"] = str(tmp_path_factory.mktemp("no-sand3d"))
    yield
    if old is None:
        os.environ.pop("S2S_SAND3D_CACHE", None)
    else:
        os.environ["S2S_SAND3D_CACHE"] = old
