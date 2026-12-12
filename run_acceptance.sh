#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

bash scripts/build_native.sh
python3 -m unittest discover -s tests -v
python3 acceptance.py
python3 examples/quickstart.py | tee reports/example-output.json
