#!/usr/bin/env python3
"""Rebuild the UID 5-0063 frozen-reference checks from the delivered package."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from concordance_audit import audit_records, normalize_identities  # noqa: E402
from tests.frozen_cases import frozen_case_records  # noqa: E402
from tests.reference import archived_frozen_cases, brute_force_tally  # noqa: E402


def main() -> int:
    archived = archived_frozen_cases()
    cases = frozen_case_records()
    rebuilt: dict[str, object] = {}
    failures: list[str] = []

    for case_name, records in cases.items():
        direction = "survival" if case_name == "direction_reversed_cohort" else "risk"
        report = audit_records(
            records,
            score_direction=direction,
            compute_interval=False,
            include_pair_checksum=True,
        )
        expected = archived[case_name]
        checks: dict[str, bool] = {}

        checks["comparable_pairs"] = report["comparable_pairs"] == expected["comparable_pairs"]
        if "participating_sample_count" in expected:
            checks["participating_sample_count"] = (
                report["participating_sample_count"] == expected["participating_sample_count"]
            )
        if expected.get("index_high_precision") is not None:
            checks["index_high_precision"] = (
                report["index_high_precision"] == expected["index_high_precision"]
            )
            expected_index = expected.get("index")
            if expected_index is not None and report["index"] is not None:
                checks["index_float"] = math.isclose(
                    report["index"], expected_index, rel_tol=1e-15, abs_tol=1e-15
                )
        elif expected.get("index") is None and "index" in expected:
            checks["index_null"] = report["index"] is None
        # The triplicated archive case records only identity/count fields and
        # intentionally does not assert an index value.

        if case_name == "triplicated_reordered_identities":
            ledger = normalize_identities(records)
            checks["raw_record_count"] = report["input_record_count"] == expected["raw_record_count"]
            checks["effective_sample_count"] = (
                report["effective_sample_count"] == expected["effective_sample_count"]
            )
            brute = brute_force_tally(ledger.unique_records)
            checks["brute_counts"] = brute.comparable_pairs == report["comparable_pairs"]
        else:
            brute = brute_force_tally(records, score_direction=direction)
            checks["brute_counts"] = brute.to_dict() == count_subset(report)

        if case_name == "all_censored":
            checks["empty_pair_checksum_seed"] = (
                report["pair_identity_checksum"] == expected["pair_identity_checksum"]
            )

        if case_name == "random_tied_shard_cohort":
            shuffled_records = records[:]
            random.Random(630063).shuffle(shuffled_records)
            shuffled_report = audit_records(
                shuffled_records,
                score_direction=direction,
                compute_interval=False,
                include_pair_checksum=True,
            )
            checks["shard_reorder_invariant"] = all(
                shuffled_report[key] == report[key]
                for key in (
                    "comparable_pairs",
                    "participating_sample_count",
                    "index_high_precision",
                    "pair_identity_checksum",
                )
            )

        passed = all(checks.values())
        rebuilt[case_name] = {
            "passed": passed,
            "checks": checks,
            "report": report,
        }
        print(f"[{'PASS' if passed else 'FAIL'}] {case_name}: "
              f"C={report['comparable_pairs']} index={report['index']} "
              f"effective={report['effective_sample_count']} "
              f"participating={report['participating_sample_count']}")
        if not passed:
            failures.append(case_name)
            for check_name, ok in checks.items():
                if not ok:
                    print(f"  failed check: {check_name}")

    output_path = ROOT / "artifacts" / "frozen-reference-rebuilt.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "schema": "frozen-reference-rebuild/1",
                "archived_report": str(ROOT / "artifacts" / "frozen-reference-report.json"),
                "passed": not failures,
                "failures": failures,
                "cases": rebuilt,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"WROTE {output_path}")
    if failures:
        print(f"FROZEN_CHECK_FAILED: {failures}")
        return 1
    print("FROZEN_REFERENCE_ALL_MATCH")
    return 0


def count_subset(report: dict) -> dict:
    keys = (
        "total_pairs", "comparable_pairs", "concordant_pairs", "discordant_pairs",
        "tied_score_pairs", "tied_time_pairs", "censored_earlier_pairs",
        "simultaneous_event_event_pairs", "simultaneous_censored_censored_pairs",
        "participating_sample_count", "distinct_time_points", "active_risk_time_points",
    )
    return {key: report[key] for key in keys}


if __name__ == "__main__":
    raise SystemExit(main())
