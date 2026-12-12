#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

CC_BIN="${CC:-gcc}"
"$CC_BIN" -std=c11 -O3 -Wall -Wextra -Wpedantic \
  -shared -fPIC \
  -o tt_reconstruct/native/libttcore.so \
  tt_reconstruct/native/tt_core.c \
  -lm

python3 acceptance.py "$@"
