#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

for site in /home/hj/.local/lib/python3.12/site-packages /usr/local/lib/python3.12/dist-packages; do
  if [[ -d "$site" ]]; then
    export PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}"
  fi
done

bash scripts/build_native.sh
bash scripts/run_tests.sh
python3 acceptance.py
python3 benchmark.py --check --json-out artifacts/benchmark-report.json
python3 examples/basic_usage.py | tee artifacts/example-output.json
