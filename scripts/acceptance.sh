#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p build artifacts/fixtures artifacts/reports

echo "== unit and invariant tests =="
go test ./...

echo "== race detector =="
go test -race ./...

echo "== vet and build =="
go vet ./...
go build -o build/kafkabatch ./cmd/kafkabatch

echo "== deterministic mixed fixture =="
./build/kafkabatch -gen artifacts/fixtures/mixed-1m.bin -mb 1 -seed 50031
./build/kafkabatch -chunk 65536 artifacts/fixtures/mixed-1m.bin \
  > artifacts/reports/mixed-1m.jsonl \
  2> artifacts/reports/mixed-1m.stderr
cat artifacts/reports/mixed-1m.stderr

echo "== memory budget test =="
go test -run '^TestStreamParserBufferUnder256KiB$' -v . | tee artifacts/reports/memory.txt

echo "== parser benchmark =="
go test -run '^$' -bench 'BenchmarkParseSynthetic64MiB' -benchtime=1s -benchmem . \
  | tee artifacts/reports/bench-64m.txt
./build/kafkabatch -bench -mb 256 2>&1 | tee artifacts/reports/bench-256.txt

echo "acceptance complete"
