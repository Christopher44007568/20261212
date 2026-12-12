#!/usr/bin/env python3
"""Minimal runnable example for the quantile regression loss component."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantile_regression._env import ensure_external_site

ensure_external_site()

import numpy as np

from quantile_regression import (
    QuantileBatch,
    QuantileLossStream,
    quantile_loss_batch,
)


def main() -> None:
    rng = np.random.default_rng(20261212)
    sample_count = 24
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
    targets = rng.normal(size=sample_count)
    predictions = targets[:, None] + rng.normal(
        scale=0.5, size=(sample_count, len(quantiles))
    )
    sample_ids = [f"example-{i:03d}" for i in range(sample_count)]

    result = quantile_loss_batch(
        predictions,
        targets,
        quantiles,
        sample_ids=sample_ids,
        boundary_policy="zero",
    )
    print("loss:", f"{result.loss:.12f}")
    print("direction counts:", result.direction_counts)
    print("first record:", json.dumps(result.records()[0], ensure_ascii=False))
    print("update ID range:", result.update_ids.min(), result.update_ids.max())

    batch = QuantileBatch(
        batch_id="example-batch",
        predictions=predictions,
        targets=targets,
        quantiles=quantiles,
        sample_ids=sample_ids,
    )
    stream = QuantileLossStream()
    first = stream.process_batch(batch)
    replay = stream.process_batch(batch)
    print("committed cells:", first.new_cell_count)
    print("replayed cells:", replay.duplicate_cell_count)
    print("next update ID:", stream.next_update_id)


if __name__ == "__main__":
    main()
