#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
cargo build --release --example benchmark --offline

frames="${FRAMES:-8101}"
out_dir="artifacts/dns-stream"
mkdir -p "$out_dir"

for chunk_size in 64 1024 4096; do
  target/release/examples/benchmark \
    --frames "$frames" \
    --chunk-size "$chunk_size" \
    --output "$out_dir/bench-rust-chunk-${chunk_size}.json"
done
