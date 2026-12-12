#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "== Unit and contract tests =="
bash run_tests.sh

echo "== Frozen high-precision reference rebuild =="
python3 scripts/verify_frozen_reference.py

echo "== Optional scikit-survival differential =="
PYTHONPATH="/tmp/conc-ref${PYTHONPATH:+:$PYTHONPATH}" python3 scripts/crosscheck_sksurv.py

echo "== Throughput and accounting gate =="
python3 benchmarks/bench_throughput.py \
  --samples 4096 --rounds 3 --stream-samples 2048 \
  --output artifacts/benchmark-report.json | tee artifacts/benchmark-rebuilt.log

echo "ALL CHECKS PASSED"
