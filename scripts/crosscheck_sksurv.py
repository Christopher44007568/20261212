#!/usr/bin/env python3
"""Optional differential check against scikit-survival when it is installed."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    try:
        from sksurv.metrics import concordance_index_censored
    except ImportError:
        print("SKIP scikit-survival is not installed")
        return 0

    from concordance_audit import Record, ScoreDirection, count_pair_tally

    rng = random.Random(50063)
    checked = 0
    skipped = 0
    for case in range(498):
        n = rng.randint(2, 180)
        time_pool = [1, 2, 3, 4, 5, 7, 10, 13]
        times = [float(rng.choice(time_pool)) for _ in range(n)]
        events = [rng.random() > rng.choice([0.05, 0.25, 0.55, 0.85]) for _ in range(n)]
        score_mode = case % 4
        if score_mode == 0:
            scores = [float(rng.choice([0, 1, 2, 3, 4])) for _ in range(n)]
        elif score_mode == 1:
            scores = [round(rng.uniform(-2, 2), 2) for _ in range(n)]
        elif score_mode == 2:
            scores = [
                float(rng.choice([0.0, 0.5, 1.0]) + rng.uniform(-1e-12, 1e-12))
                for _ in range(n)
            ]
        else:
            scores = [rng.gauss(0, 1) for _ in range(n)]

        records = [Record(f"x{case}-{i}", times[i], events[i], scores[i]) for i in range(n)]
        fast = count_pair_tally(
            records,
            score_direction=ScoreDirection.RISK,
            score_tie_tolerance=0.0,
        )
        if not any(events):
            assert fast.comparable_pairs == 0
            skipped += 1
            continue
        try:
            reference = concordance_index_censored(events, times, scores, tied_tol=0.0)
        except Exception:
            assert fast.comparable_pairs == 0
            skipped += 1
            continue
        ref_index, ref_con, ref_disc, ref_tie, ref_time = reference
        assert fast.concordant_pairs == ref_con
        assert fast.discordant_pairs == ref_disc
        assert fast.tied_score_pairs == ref_tie
        assert fast.tied_time_pairs == ref_time
        assert fast.comparable_pairs == ref_con + ref_disc + ref_tie
        if fast.comparable_pairs:
            assert math.isclose(fast.index(), ref_index, rel_tol=1e-14, abs_tol=1e-14)
        checked += 1

    print(f"SK_SURV_CROSSCHECK_OK checked={checked} skipped={skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
