#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

for site in /home/hj/.local/lib/python3.12/site-packages /usr/local/lib/python3.12/dist-packages; do
  if [[ -d "$site" ]]; then
    export PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}"
  fi
done

python3 -m unittest discover -s tests -v
