#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

SITE="$(python3 - <<'PY'
import os, pwd, sys
from pathlib import Path
home = Path(pwd.getpwuid(os.getuid()).pw_dir)
version = f"python{sys.version_info.major}.{sys.version_info.minor}"
for candidate in (home / ".local" / "lib" / version / "site-packages",
                  home / ".local" / "venvs" / "otio" / "lib" / "python3.12" / "site-packages"):
    if candidate.is_dir():
        print(candidate)
        break
PY
)"
if [ -n "$SITE" ]; then
  export PYTHONPATH="$ROOT:$SITE${PYTHONPATH:+:$PYTHONPATH}"
else
  export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
fi
export TMPDIR="$ROOT/.tmpbuild"
mkdir -p "$TMPDIR" artifacts

make native
python3 -m pytest -q tests
python3 acceptance.py

