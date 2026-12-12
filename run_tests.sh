#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
make -j"${JOBS:-$(nproc)}"
make build/test_core -j"${JOBS:-$(nproc)}"
./build/test_core

