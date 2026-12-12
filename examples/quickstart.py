"""Small deterministic calibration recovery example."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from monotonic_calibration import MonotonicCalibrationSession  # noqa: E402


def main() -> None:
    scores = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    labels = [0.9, 0.1, 0.2, 0.8, 0.7, 0.7]
    weights = [1.0, 2.0, 1.0, 3.0, 1.0, 100.0]

    session = MonotonicCalibrationSession(job_id="quickstart")
    session.add_batch(scores[:3], labels[:3], weights[:3], source_id="shard-a")
    checkpoint = session.suspend("example interruption")

    restored = MonotonicCalibrationSession.from_checkpoint(checkpoint)
    restored.add_batch(scores[3:], labels[3:], weights[3:], source_id="shard-b")
    fit = restored.finish(queries=[0.15, 0.35, 0.55])

    summary = {
        "fitted": fit.fitted_values,
        "query_predictions": fit.predictions,
        "segments": [segment.to_dict() for segment in fit.segments],
        "violation_positions": [violation.position for violation in fit.violations],
        "interruption": fit.interruption,
        "monotonicity": fit.monotonicity,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
