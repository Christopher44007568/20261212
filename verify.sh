#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

for tool_dir in "$HOME/.local/bin" /home/hj/.local/bin /usr/local/bin /usr/bin /bin; do
  if [ -d "$tool_dir" ] && ! printf '%s' ":$PATH:" | grep -q ":$tool_dir:"; then
    PATH="$tool_dir:$PATH"
  fi
done
export PATH

export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"

echo "==> Build C11 kernel and run C boundary units"
if command -v make >/dev/null 2>&1; then
  make test-c
else
  mkdir -p build
  cc -O3 -std=c11 -Wall -Wextra -Wpedantic tests/c_units.c src/rgb565plane.c -o build/c_units
  ./build/c_units
fi

echo "==> Run end-to-end acceptance (156 checks)"
python3 acceptance.py

echo "==> Run 10x speed gate against naive per-pixel oracle"
python3 benchmark.py --pixels 1048576 --frames 1 --repeats 7 \
  --json-out artifacts/benchmark-report.json --check

echo "==> Run <=5% auxiliary memory gate"
python3 tests/memory_budget.py --width 4096 --height 4096 \
  --json-out artifacts/memory-report.json --check

echo "==> CLI smoke test"
python3 -m rgb565plane selftest --backend native

echo "ALL VERIFICATION GATES PASSED"
