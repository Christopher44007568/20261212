"""Resolve the real user's package directory when HOME is relay-controlled."""

from __future__ import annotations

import os
import pwd
import sys
from pathlib import Path


def real_user_site() -> Path | None:
    try:
        home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    except KeyError:
        return None
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    candidates = [
        home / ".local" / "lib" / version / "site-packages",
        home / ".local" / "venvs" / "otio" / "lib" / "python3.12" / "site-packages",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def add_real_user_site() -> None:
    candidate = real_user_site()
    if candidate is not None and str(candidate) not in sys.path:
        sys.path.append(str(candidate))

