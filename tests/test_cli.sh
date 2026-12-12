#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
out="$root/build/tmp/cli-test"
mkdir -p "$out"

python3 - "$out" <<'PY'
import math
import os
import sys

out = sys.argv[1]
rows = 240
cols = 7
data = []
for r in range(rows):
    t = math.sin(0.03 * r)
    data.append([
        2.0 * t + 0.03 * math.sin(0.7 * r),
        1.4 * t + 0.04 * math.cos(0.5 * r),
        0.8 * t + 0.02 * math.sin(1.1 * r),
        0.05 * math.sin(0.9 * r),
        0.04 * math.cos(0.2 * r),
        5.0,
        0.0,
    ])

def write(path, start, end, header):
    with open(path, "w", encoding="utf-8") as handle:
        if header:
            handle.write("head,tail_a,tail_b,noise_a,noise_b,constant,empty\n")
        for row in data[start:end]:
            handle.write(",".join(f"{value:.17g}" for value in row) + "\n")

write(os.path.join(out, "shard-a.csv"), 0, 91, True)
write(os.path.join(out, "shard-b.csv"), 91, 240, True)
with open(os.path.join(out, "grad-w.csv"), "w", encoding="utf-8") as handle:
    for i in range(rows):
        handle.write(
            f"{math.sin(0.11 * i):.17g},{math.cos(0.13 * i):.17g}\n"
        )
with open(os.path.join(out, "grad-x.csv"), "w", encoding="utf-8") as handle:
    for r in range(rows):
        handle.write(",".join(
            f"{math.cos(0.07 * r + 0.3 * c):.17g}" for c in range(cols)
        ) + "\n")
PY

"$root/build/spca" -k 2 -s 0.5 \
    --gradient "$out/grad-w.csv" \
    --reconstruction-gradient "$out/grad-x.csv" \
    -o "$out/forward.json" \
    "$out/shard-a.csv" "$out/shard-b.csv"

"$root/build/spca" -k 2 -s 0.5 \
    -o "$out/reversed.json" \
    "$out/shard-b.csv" "$out/shard-a.csv"

python3 - "$out" <<'PY'
import json
import math
import sys

out = sys.argv[1]
forward = json.load(open(out + "/forward.json", encoding="utf-8"))
reversed_run = json.load(open(out + "/reversed.json", encoding="utf-8"))

assert forward["rows"] == 240
assert forward["cols"] == 7
assert forward["rank"] == 2
assert forward["total_variance"] == 5.0
assert forward["tail_variance"] > 0.0
assert len(forward["feature_variance"]) == 7
assert forward["active"][5:] == [0, 0]
assert forward["rejected_rows"] == 0
assert len(forward["direction_id"]) == 32
assert len(forward["reconstruction_id"]) == 32
assert len(forward["whitened"]) == 240
assert len(forward["whitened"][0]) == 2
assert len(forward["reconstructed"]) == 240
assert len(forward["reconstructed"][0]) == 7
assert len(forward["whiten_gradient"]) == 240
assert len(forward["whiten_gradient"][0]) == 7
assert len(forward["reconstruction_gradient"]) == 240
assert len(forward["reconstruction_gradient"][0]) == 7
assert abs(sum(forward["explained_ratio"]) - forward["retained_ratio"]) < 1e-12
assert abs(forward["retained_variance"] + forward["tail_variance"] -
           forward["total_variance"]) < 1e-12
for component in forward["support"]:
    assert 5 not in component and 6 not in component
assert forward["direction_id"] == reversed_run["direction_id"]
assert forward["reconstruction_id"] == reversed_run["reconstruction_id"]
for a, b in zip(forward["loadings"], reversed_run["loadings"]):
    assert max(abs(x - y) for x, y in zip(a, b)) < 1e-7
PY

echo "[ok] CLI shards, JSON outputs, gradients, and shard permutation"
