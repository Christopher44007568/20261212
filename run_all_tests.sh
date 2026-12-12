#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REAL_HOME="$(cd "$ROOT/../.." && pwd)"
TOOLCHAIN_BIN="$REAL_HOME/.rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin"
if [[ -x "$TOOLCHAIN_BIN/cargo" ]]; then
  export PATH="$TOOLCHAIN_BIN:$PATH"
fi

cd "$ROOT"

echo "== rust fmt =="
cargo fmt --all -- --check

echo "== rust clippy =="
cargo clippy --release --all-targets -- -D warnings

echo "== rust tests =="
cargo test --release

echo "== python contract tests =="
python3 -m unittest discover -s tests -v

echo "== end-to-end acceptance and benchmark =="
python3 acceptance.py
