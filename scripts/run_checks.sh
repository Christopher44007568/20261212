#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p artifacts
make clean
make build
python3 -m unittest discover -s tests -v 2>&1 | tee artifacts/unittest.log
python3 tools/benchmark.py --rounds "${ROUNDS:-5}" 2>&1 | tee artifacts/benchmark-console.log

echo "All checks passed. Report: artifacts/benchmark-report.json"
