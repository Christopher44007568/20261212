#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$root/.tmp"
export TMPDIR="$root/.tmp"
export GOTMPDIR="$root/.tmp"
cd "$root"

go vet ./...
go test ./... -count=1
go build -o "$root/.tmp/bgpparse" ./cmd/bgpparse
"$root/.tmp/bgpparse" -bench -mb 256

echo "acceptance checks passed"
