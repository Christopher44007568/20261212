"""Throughput benchmark: ingestion plus exact result must exceed
1.5 million records per second."""

import random
import time

from gini_concentration import GiniConcentration

RECORDS = 5_000_000
DISTINCT = 100_000
SHARD = 50_000
TARGET_RATE = 1_500_000


def main() -> None:
    rng = random.Random(20261212)
    pool = [rng.expovariate(1.0) for _ in range(DISTINCT)]
    records = [rng.choice(pool) for _ in range(RECORDS)]
    tracker = GiniConcentration()
    start = time.perf_counter()
    for i in range(0, RECORDS, SHARD):
        tracker.add_shard(records[i:i + SHARD])
    result = tracker.result()
    elapsed = time.perf_counter() - start

    rate = RECORDS / elapsed
    print("records      : %d" % RECORDS)
    print("elapsed      : %.3f s" % elapsed)
    print("throughput   : %.0f records/s" % rate)
    print("coefficient  : %.12f" % result["coefficient"])
    print("n            : %d" % result["n"])
    print("boundary     : %s" % result["sort_boundary"])
    print("status       : %s" % result["status"])
    print("state (distinct values): %d" % tracker.distinct_values)
    if rate < TARGET_RATE:
        raise SystemExit(
            "throughput %.0f/s below target %d/s" % (rate, TARGET_RATE))
    print("OK: throughput target met")


if __name__ == "__main__":
    main()
