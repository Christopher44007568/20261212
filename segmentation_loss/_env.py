"""Locate the interpreter's real user site-packages in relay sandboxes."""

from __future__ import annotations

import glob
import importlib.util
import os
import sys


def ensure_numpy() -> None:
    if importlib.util.find_spec("numpy") is not None:
        return

    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    candidates = [
        f"/home/hj/.local/lib/{version}/site-packages",
        *sorted(glob.glob("/home/hj/.local/lib/python*/site-packages"), reverse=True),
        *sorted(
            glob.glob(
                os.path.expanduser(f"~/.local/lib/{version}/site-packages")
            ),
            reverse=True,
        ),
    ]
    for candidate in candidates:
        if os.path.isdir(candidate) and candidate not in sys.path:
            sys.path.append(candidate)
        if importlib.util.find_spec("numpy") is not None:
            return

    raise ModuleNotFoundError(
        "NumPy is required. Run `pip install -r requirements.txt`."
    )
