#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p artifacts
make -j"${JOBS:-$(nproc)}"
make build/test_core build/acceptance build/benchmark -j"${JOBS:-$(nproc)}"
./build/test_core | tee artifacts/test-report.txt
./build/acceptance | tee artifacts/acceptance-output.txt
./build/benchmark | tee artifacts/benchmark-output.txt

