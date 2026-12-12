"""Make the sandbox's NumPy/pytest installation visible to the suite."""

from __future__ import annotations

import glob
import sys

for candidate in sorted(glob.glob("/home/hj/.local/lib/python*/site-packages"), reverse=True):
    if candidate not in sys.path:
        sys.path.append(candidate)
