#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

./build_native.sh
python3 benchmark.py \
  --records "${PMF_BENCH_RECORDS:-500000}" \
  --entities "${PMF_BENCH_ENTITIES:-100000}" \
  --rank "${PMF_BENCH_RANK:-4}" \
  --trials "${PMF_BENCH_TRIALS:-5}" \
  --warmup "${PMF_BENCH_WARMUP:-100000}" \
  --output "${PMF_BENCH_OUTPUT:-$ROOT/artifacts/benchmark-report.json}"
