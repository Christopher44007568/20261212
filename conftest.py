"""Make the real user's installed numpy/mpmath visible under relay HOME."""

from __future__ import annotations

import os
import pwd
import sys
from pathlib import Path


def _add_real_user_site() -> None:
    try:
        import numpy  # noqa: F401
    except ImportError:
        pass
    else:
        return
    try:
        home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    except KeyError:
        return
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    candidates = [
        home / ".local" / "lib" / version / "site-packages",
        home / ".local" / "venvs" / "otio" / "lib" / "python3.12" / "site-packages",
    ]
    for candidate in candidates:
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.append(str(candidate))
            return


_add_real_user_site()

