#!/usr/bin/env python3
"""Small deterministic timestamp-scale example."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cross_lag_audit import LagScanSession, scan_lags


def main() -> None:
    log_times = list(range(40))
    log_values = [
        math.sin(index * 0.37) + 0.5 * math.sin(index * 0.11 + 0.4)
        for index in log_times
    ]

    # The metric stream is sampled every four seconds.  Its observations start
    # twelve seconds after the log origin and copy the earlier log signal, so
    # the identity-aligned optimum is lag 12 common one-second ticks.
    metric_times = [12 + 4 * index for index in range(8)]
    metric_values = [log_values[time - 12] for time in metric_times]

    report = scan_lags(
        {"times": log_times, "values": log_values},
        {"times": metric_times, "values": metric_values},
        lag_min=-8,
        lag_max=24,
        tick_seconds=1,
        backend="native",
    )
    if report.best_lag != 12:
        raise SystemExit(f"unexpected example best lag: {report.best_lag}")

    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))

    session = LagScanSession(
        lag_min=-8,
        lag_max=24,
        tick_seconds=1,
        backend="native",
    )
    session.add_shard(
        {"times": log_times[:20], "values": log_values[:20]},
        {"times": metric_times[:4], "values": metric_values[:4]},
        shard_id="head",
    )
    session.add_shard(
        {"times": log_times[20:], "values": log_values[20:]},
        {"times": metric_times[4:], "values": metric_values[4:]},
        shard_id="tail",
    )
    merged = session.finish()
    if merged.best_lag != report.best_lag:
        raise SystemExit("shard merge changed best lag")
    print(
        f"best_lag={report.best_lag} coefficient={report.best_coefficient} "
        f"merged_best_lag={merged.best_lag}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
