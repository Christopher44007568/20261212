#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
make build/ordinal-train
./build/ordinal-train \
  --levels 0,1,2,3,4 \
  --dim 2 \
  --link logit \
  --beta 0.3,-0.2 \
  --thresholds -1.2,-0.2,0.7,1.5 \
  --input examples/sample.tsv \
  --output artifacts/quickstart.json
python3 - <<'PY'
import json
with open("artifacts/quickstart.json") as f:
    result = json.load(f)
print("loss_sum:", result["loss_sum"])
print("empty levels:", [result["levels"][i] for i, n in enumerate(result["level_counts"]) if n == 0])
print("threshold identities:", result["threshold_ids"])
print("first cumulative row:", result["cumulative"][0])
PY
