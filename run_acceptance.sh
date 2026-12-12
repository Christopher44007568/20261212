#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

make clean all
make test
make bench
python3 tests/memory_report.py

echo "Acceptance passed: tests, 8 GB/s max-wire gate, and <5% auxiliary-space gate."
