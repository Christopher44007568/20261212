#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
make clean
make test
make acceptance
make bench
