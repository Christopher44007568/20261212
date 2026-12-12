#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPILER="${CXX:-}"
if [[ -z "$COMPILER" ]]; then
  COMPILER="$(command -v g++ || true)"
fi
if [[ -z "$COMPILER" ]]; then
  COMPILER="$(command -v clang++ || true)"
fi
if [[ -z "$COMPILER" ]]; then
  echo "g++ or clang++ is required to build the native distance-correlation kernel" >&2
  exit 1
fi

mkdir -p "$ROOT/dcor_audit/native"
"$COMPILER" -O3 -std=c++17 -shared -fPIC -pthread -Wall -Wextra \
  "$ROOT/cpp/dcor_core.cpp" \
  -o "$ROOT/dcor_audit/native/libdcor_audit.so"
echo "Built $ROOT/dcor_audit/native/libdcor_audit.so"
