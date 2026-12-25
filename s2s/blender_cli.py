"""Command-line plumbing shared by scene.py and render_task.py, the two
scripts Blender runs with ``blender -b [file.blend] -P script.py -- ARGS``."""

from __future__ import annotations

import os
import sys
import traceback


def script_args(argv: list[str]) -> list[str]:
    """The script's own arguments: those after Blender's ``--``, or after
    argv[0] when run without Blender."""
    return argv[argv.index("--") + 1 :] if "--" in argv else argv[1:]


def run_script(main) -> None:
    """Run ``main()`` and exit non-zero if it fails.

    Blender prints a -P script's traceback and then exits 0, so a failed
    task would look like a success. This exits with main's code instead (1
    on an exception) and does nothing on success, so Blender quits normally.
    """
    try:
        code = main()
    except SystemExit as e:
        code = e.code
    except BaseException:
        traceback.print_exc()
        code = 1
    if code:
        if not isinstance(code, int):
            print(code, file=sys.stderr)
            code = 1
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
