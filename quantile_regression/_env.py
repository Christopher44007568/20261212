"""Environment compatibility for relay-controlled Codex workspaces.

The relay may run with an isolated ``HOME``, so the interpreter user site can
differ from shared packages installed under the real user's
``~/.local/lib/pythonX.Y/site-packages``.  Shell scripts set ``PYTHONPATH``;
this bootstrap also lets direct acceptance and package imports locate NumPy.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def ensure_external_site() -> None:
    """Add the version-matched shared user site when NumPy is unavailable."""
    try:
        import numpy  # noqa: F401
        return
    except ImportError:
        pass

    candidates: list[Path] = []
    version_directory = (
        f"python{sys.version_info.major}.{sys.version_info.minor}"
    )
    candidates.append(
        Path("/home/hj/.local/lib")
        / version_directory
        / "site-packages"
    )
    try:
        import pwd

        home = Path(pwd.getpwuid(os.getuid()).pw_dir)
        candidates.insert(
            0,
            home
            / ".local"
            / "lib"
            / version_directory
            / "site-packages",
        )
    except (ImportError, KeyError, OSError):
        pass
    candidates.append(Path("/home/hj/.local/lib/python3.12/site-packages"))

    for candidate in candidates:
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
