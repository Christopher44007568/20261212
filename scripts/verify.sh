#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

cargo fmt --all -- --check
cargo clippy --all-targets --offline -- -D warnings
cargo test --all-targets --offline
cargo build --release --offline

printf '\nVerification passed: fmt, clippy, tests, release build.\n'
