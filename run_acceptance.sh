#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON:-python3}"
VERSION_SITE="$("$PYTHON_BIN" -c 'import sys; from pathlib import Path; print(Path("/home/hj/.local/lib") / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages")')"
for candidate in "$VERSION_SITE" /home/hj/.local/lib/python3.14/site-packages /home/hj/.local/lib/python3.12/site-packages; do
  if [ -d "$candidate" ]; then
    export PYTHONPATH="$candidate${PYTHONPATH:+:$PYTHONPATH}"
  fi
done

cd "$ROOT"
"$PYTHON_BIN" -m pytest -q tests
exec "$PYTHON_BIN" acceptance.py
