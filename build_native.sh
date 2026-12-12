#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$ROOT/.build-tmp"
export TMPDIR="$ROOT/.build-tmp"

gcc -O3 -std=c11 -fPIC -shared -Wall -Wextra \
  "$ROOT/pmf_training/native/pmf_core.c" \
  "$ROOT/pmf_training/native/pmf_fast.c" \
  -o "$ROOT/pmf_training/native/libpmf_core.so" \
  -lm

echo "built $ROOT/pmf_training/native/libpmf_core.so"
