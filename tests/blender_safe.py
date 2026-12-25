"""Modules that scene.py and render_task.py import inside Blender.

Blender 4.2 ships Python 3.11 with numpy, and none of PyYAML, rasterio,
shapely or pyproj. A module that runs there may import only the standard
library, numpy, bpy/mathutils and other s2s modules that obey the same rule.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import sys

ALLOWED = set(sys.stdlib_module_names) | {"numpy", "s2s", "bpy", "bmesh", "mathutils"}


def top_level_imports(module_name: str) -> set[str]:
    """Every absolute import in the module, wherever it appears, except those
    inside a ``try`` block that catches ImportError (optional imports)."""
    mod = importlib.import_module(module_name)
    tree = ast.parse(inspect.getsource(mod))
    optional: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and any(
            isinstance(h.type, ast.Name) and h.type.id in ("ImportError", "ModuleNotFoundError")
            for h in node.handlers
        ):
            for inner in node.body:
                for sub in ast.walk(inner):
                    optional.add(id(sub))
    names: set[str] = set()
    for node in ast.walk(tree):
        if id(node) in optional:
            continue
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def assert_blender_safe(module_name: str) -> None:
    extra = top_level_imports(module_name) - ALLOWED
    assert not extra, f"{module_name} imports {sorted(extra)}, which Blender's Python lacks"
