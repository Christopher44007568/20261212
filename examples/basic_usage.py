#!/usr/bin/env python3
"""Minimal distance-correlation audit example."""

from __future__ import annotations
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dcor_audit import (
    DistanceCorrelationAuditor,
    compute_distance_correlation,
    reference_distance_correlation,
)
from dcor_audit.invariants import orthogonal_matrix, rotate_rows


def main() -> None:
    n = 32
    t = [-1.0 + 2.0 * i / (n - 1) for i in range(n)]
    x = [[value, value * value] for value in t]
    y = [[value * value + 0.05 * math.sin(10.0 * value)] for value in t]

    result = compute_distance_correlation(x, y, threads=1)
    reference = reference_distance_correlation(x, y)
    rotation = orthogonal_matrix(50070, 2)
    rotated = compute_distance_correlation(rotate_rows(x, rotation), y, threads=1)

    shards = [x[:16], x[16:31], x[31:]]
    y_shards = [y[:16], y[16:31], y[31:]]
    auditor = DistanceCorrelationAuditor(threads=1)
    auditor.add_shards([
        {"shard_id": "head", "x": shards[0], "y": y_shards[0]},
        {"shard_id": "middle", "x": shards[1], "y": y_shards[1]},
        {"shard_id": "tail", "x": shards[2], "y": y_shards[2]},
    ])
    merged = auditor.finish()

    summary = {
        "distance_correlation": result.distance_correlation,
        "high_precision_reference": reference["distance_correlation"],
        "rotated_distance_correlation": rotated.distance_correlation,
        "sharded_distance_correlation": merged.distance_correlation,
        "valid_sample_count": result.valid_sample_count,
        "dimension_identity": result.dimension_identity.identity,
        "zero_dependence": result.zero_dependence,
        "first_inconsistent_sample": result.first_inconsistent_sample,
        "workspace_ratio": result.workspace["kernel_scratch_ratio_to_n_squared"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
