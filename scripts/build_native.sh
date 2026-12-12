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
  echo "g++ or clang++ is required to build the cross-lag native kernel" >&2
  exit 1
fi

mkdir -p "$ROOT/cross_lag_audit/native"
"$COMPILER" -O3 -std=c++17 -shared -fPIC -Wall -Wextra \
  "$ROOT/cpp/lag_scan_core.cpp" \
  -o "$ROOT/cross_lag_audit/native/libcross_lag.so"
echo "Built $ROOT/cross_lag_audit/native/libcross_lag.so"
