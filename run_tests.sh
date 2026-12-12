#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
make build/stable_hac_native
python3 -m unittest discover -s tests -v

