"""Command-line entry point.

The compiled C11 engine is used when present.  Otherwise the pure Python
reference implementation provides the same JSON contract.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from .reference import main as reference_main

ROOT = Path(__file__).resolve().parents[1]
NATIVE_BINARY = ROOT / "build" / "sample-proportion-audit"


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not NATIVE_BINARY.exists():
        try:
            subprocess.run(["make", "-C", str(ROOT), "build"], check=True,
                            capture_output=True, text=True)
        except (OSError, subprocess.CalledProcessError):
            pass
    if NATIVE_BINARY.exists() and os.access(NATIVE_BINARY, os.X_OK):
        os.execvpe(
            str(NATIVE_BINARY),
            [str(NATIVE_BINARY), *arguments],
            os.environ,
        )
    return reference_main(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
