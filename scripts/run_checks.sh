#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

make native bench
python3 -m unittest discover -s tests -v
python3 acceptance.py
python3 benchmark.py --pairs 200000 --runs 1 --warmup 0 --backend python \
  --output artifacts/python-benchmark.json

echo "All UID5-0064 checks passed."
