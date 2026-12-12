#!/usr/bin/env python3
"""Root benchmark entry point."""

from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dcor_audit.benchmark import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
