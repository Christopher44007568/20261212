#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON:-python3}"

if ! "$PYTHON_BIN" -c 'import numpy, pytest' >/dev/null 2>&1; then
  VERSION_SITE="$("$PYTHON_BIN" -c 'import sys; from pathlib import Path; print(Path("/home/hj/.local/lib") / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages")')"
  for candidate in "$VERSION_SITE" "/home/hj/.local/lib/python3.12/site-packages"; do
    if [ -d "$candidate" ]; then
      export PYTHONPATH="$candidate${PYTHONPATH:+:$PYTHONPATH}"
    fi
  done
fi

export PYTHON="$PYTHON_BIN"
cd "$ROOT"

bash run_tests.sh
"$PYTHON_BIN" acceptance.py
"$PYTHON_BIN" -m quantile_regression benchmark \
  --samples 200000 \
  --quantiles 8 \
  --rounds 5 \
  --check \
  --json-out artifacts/benchmark-report.json

mkdir -p verification
cp artifacts/acceptance-report.json verification/acceptance-report.json
cp artifacts/benchmark-report.json verification/benchmark-report.json
