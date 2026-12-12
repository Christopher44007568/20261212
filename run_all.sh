#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

make clean
make all
python3 tests/differential.py --report reports/differential-report.json
python3 scripts/acceptance.py
