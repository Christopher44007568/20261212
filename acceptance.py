#!/usr/bin/env python3
"""End-to-end acceptance gates for the UID 5-0003 PMF delivery."""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from pmf_training import FastPMFTrainer, HighPrecisionPMFReference, PMFTrainer, PMFConfig
from pmf_training.errors import CheckpointFormatError

TOLERANCE = 1e-6
ARTIFACTS = ROOT / "artifacts"
WORK_ROOT = ROOT / ".build-tmp" / "pmf-acceptance"
WORK_ROOT.mkdir(parents=True, exist_ok=True)


class AcceptanceReport:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.started = time.perf_counter()

    def check(self, check_id: str, name: str, passed: bool, **details: Any) -> bool:
        record = {
            "id": check_id,
            "name": name,
            "passed": bool(passed),
            **details,
        }
        self.checks.append(record)
        status = "PASS" if passed else "FAIL"
        print(f"{status} - {check_id}: {name}", flush=True)
        if not passed:
            print(f"  details: {json.dumps(details, ensure_ascii=False)[:2000]}", flush=True)
        return bool(passed)

    def write(self, path: Path, extra: dict[str, Any]) -> bool:
        elapsed = time.perf_counter() - self.started
        overall = all(check["passed"] for check in self.checks)
        payload = {
            "schema": "pmf-acceptance/1",
            "uid": "5-0003",
            "generated_at_unix": time.time(),
            "elapsed_seconds": elapsed,
            "python": sys.version.split()[0],
            "platform": sys.platform,
            "tolerance": TOLERANCE,
            "overall_passed": overall,
            "checks": self.checks,
            **extra,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"\nReport: {path}", flush=True)
        print(f"Overall: {'PASS' if overall else 'FAIL'} ({len(self.checks)} checks, {elapsed:.1f}s)", flush=True)
        return overall


def max_pair_diff(actual: Sequence[float], expected: Sequence[float]) -> tuple[float, float]:
    max_abs = 0.0
    max_rel = 0.0
    for left, right in zip(actual, expected):
        abs_diff = abs(float(left) - float(right))
        scale = max(abs(float(right)), 1e-12)
        max_abs = max(max_abs, abs_diff)
        max_rel = max(max_rel, abs_diff / scale)
    return max_abs, max_rel


def generate_trajectory_records() -> list[tuple[Any, ...]]:
    rng = random.Random(20261212)
    records: list[tuple[Any, ...]] = []
    for index in range(2200):
        user = f"u{rng.randrange(120):04d}"
        item = f"i{rng.randrange(100):04d}"
        rating = round(rng.uniform(0.5, 5.0), 6)
        records.append((user, item, rating))
    for index in range(36):
        records.append((f"u_sparse_{index:03d}", f"i_sparse_{index:03d}", round(0.7 + index * 0.07, 6)))
    for index in range(80):
        source = records[rng.randrange(2200)]
        records.append(source)
    records.extend([
        ("", "i_empty_user", 3.0),
        ("u_empty_item", "", 3.0),
        (None, "i_none_user", 2.5),
        ("u_none_item", None, 2.5),
    ])
    return records


def check_numerical_trajectory(report: AcceptanceReport) -> dict[str, Any]:
    config = PMFConfig(
        rank=4,
        learning_rate=0.025,
        factor_regularization=0.02,
        bias_regularization=0.02,
        init_scale=0.12,
        seed=20261212,
        emit_regularization=True,
    )
    records = generate_trajectory_records()
    trainer = PMFTrainer(config)
    reference = HighPrecisionPMFReference(config)
    max_factor_abs = 0.0
    max_factor_rel = 0.0
    max_score_abs = 0.0
    max_score_rel = 0.0
    max_version_mismatch = 0
    objective_diffs: list[float] = []
    accepted = duplicates = invalid = 0

    for position, record in enumerate(records):
        actual = trainer.apply_rating(record, include_factors=True)
        expected = reference.apply(record)
        if actual.invalid:
            invalid += 1
            continue
        if actual.duplicate:
            duplicates += 1
            continue
        accepted += 1
        if not expected.get("accepted"):
            raise AssertionError(f"reference rejected accepted record {position}: {record}")
        max_version_mismatch += int(actual.user_version != expected["user_version"])
        max_version_mismatch += int(actual.item_version != expected["item_version"])
        factor_abs, factor_rel = max_pair_diff(actual.user_factor, expected["user_factor"])
        item_abs, item_rel = max_pair_diff(actual.item_factor, expected["item_factor"])
        max_factor_abs = max(max_factor_abs, factor_abs, item_abs)
        max_factor_rel = max(max_factor_rel, factor_rel, item_rel)
        score_abs = abs(actual.score_after - expected["score_after"])
        score_rel = score_abs / max(abs(expected["score_after"]), 1e-12)
        max_score_abs = max(max_score_abs, score_abs)
        max_score_rel = max(max_score_rel, score_rel)
        if accepted % 250 == 0:
            actual_objective = trainer.current_objective().to_dict()
            expected_objective = reference.objective()
            objective_diffs.append(
                abs(actual_objective["total_objective"] - expected_objective["total_objective"])
                / max(abs(expected_objective["total_objective"]), 1.0)
            )

    actual_snapshot = trainer.snapshot()
    reference_snapshot = reference.snapshot()
    final_factor_abs = 0.0
    final_factor_rel = 0.0
    for user_id, expected_user in reference_snapshot["users"].items():
        actual_user = next(user for user in actual_snapshot.users if user.entity_id == user_id)
        abs_diff, rel_diff = max_pair_diff(actual_user.factor, expected_user["factor"])
        final_factor_abs = max(final_factor_abs, abs_diff)
        final_factor_rel = max(final_factor_rel, rel_diff)
    for item_id, expected_item in reference_snapshot["items"].items():
        actual_item = next(item for item in actual_snapshot.items if item.entity_id == item_id)
        abs_diff, rel_diff = max_pair_diff(actual_item.factor, expected_item["factor"])
        final_factor_abs = max(final_factor_abs, abs_diff)
        final_factor_rel = max(final_factor_rel, rel_diff)

    python_trainer = PMFTrainer(PMFConfig(
        rank=config.rank, learning_rate=config.learning_rate,
        factor_regularization=config.factor_regularization,
        bias_regularization=config.bias_regularization,
        init_scale=config.init_scale, seed=config.seed,
        emit_regularization=False, use_native=False,
    ))
    for record in records:
        python_trainer.apply_rating(record)
    python_snapshot = python_trainer.snapshot()
    backend_diff = 0.0
    for native_user, python_user in zip(actual_snapshot.users, python_snapshot.users):
        backend_diff = max(backend_diff, max(abs(a - b) for a, b in zip(native_user.factor, python_user.factor)))
    for native_item, python_item in zip(actual_snapshot.items, python_snapshot.items):
        backend_diff = max(backend_diff, max(abs(a - b) for a, b in zip(native_item.factor, python_item.factor)))

    metrics = {
        "records": len(records),
        "accepted": accepted,
        "duplicates": duplicates,
        "invalid": invalid,
        "users": len(actual_snapshot.users),
        "items": len(actual_snapshot.items),
        "max_event_factor_abs_diff": max_factor_abs,
        "max_event_factor_rel_diff": max_factor_rel,
        "max_event_score_abs_diff": max_score_abs,
        "max_event_score_rel_diff": max_score_rel,
        "max_final_factor_abs_diff": final_factor_abs,
        "max_final_factor_rel_diff": final_factor_rel,
        "max_objective_relative_diff": max(objective_diffs, default=0.0),
        "version_mismatches": max_version_mismatch,
        "native_vs_python_factor_abs_diff": backend_diff,
        "tolerance": TOLERANCE,
    }
    passed = (
        max_factor_abs < TOLERANCE
        and max_score_abs < TOLERANCE
        and final_factor_abs < TOLERANCE
        and max(objective_diffs, default=0.0) < TOLERANCE
        and max_version_mismatch == 0
        and backend_diff < 1e-10
    )
    report.check("accuracy-trajectory", "Native/sharded trajectory matches Decimal high precision", passed, **metrics)
    trainer.close()
    python_trainer.close()
    return metrics


def replay_shard_order(records: list[tuple[Any, ...]], order: list[int], config: PMFConfig) -> dict[str, float | int]:
    trainer = PMFTrainer(config)
    reference = HighPrecisionPMFReference(config)
    shards = [records[index::len(order)] for index in range(len(order))]
    max_factor = 0.0
    max_score = 0.0
    accepted = 0
    duplicates = 0
    for shard_index in order:
        for record in shards[shard_index]:
            actual = trainer.apply_rating(record, include_factors=True)
            expected = reference.apply(record)
            if not actual.accepted:
                duplicates += int(actual.duplicate)
                continue
            accepted += 1
            factor_abs, _ = max_pair_diff(actual.user_factor, expected["user_factor"])
            item_abs, _ = max_pair_diff(actual.item_factor, expected["item_factor"])
            max_factor = max(max_factor, factor_abs, item_abs)
            max_score = max(max_score, abs(actual.score_after - expected["score_after"]))
    actual_snapshot = trainer.snapshot()
    reference_snapshot = reference.snapshot()
    final_diff = 0.0
    for user_id, expected_user in reference_snapshot["users"].items():
        actual_user = next(user for user in actual_snapshot.users if user.entity_id == user_id)
        final_diff = max(final_diff, max(abs(a - b) for a, b in zip(actual_user.factor, expected_user["factor"])))
    for item_id, expected_item in reference_snapshot["items"].items():
        actual_item = next(item for item in actual_snapshot.items if item.entity_id == item_id)
        final_diff = max(final_diff, max(abs(a - b) for a, b in zip(actual_item.factor, expected_item["factor"])))
    result = {
        "accepted": accepted,
        "duplicates": duplicates,
        "max_event_factor_abs_diff": max_factor,
        "max_event_score_abs_diff": max_score,
        "max_final_factor_abs_diff": final_diff,
        "users": len(actual_snapshot.users),
        "items": len(actual_snapshot.items),
    }
    trainer.close()
    return result


def check_shard_reorder(report: AcceptanceReport) -> dict[str, Any]:
    records = generate_trajectory_records()[:1400]
    config = PMFConfig(rank=4, learning_rate=0.022, seed=77123, emit_regularization=False)
    orders = [
        list(range(8)),
        [7, 0, 6, 1, 5, 2, 4, 3],
        [3, 1, 6, 0, 4, 7, 2, 5],
    ]
    results = []
    passed = True
    for order in orders:
        metrics = replay_shard_order(records, order, config)
        order_passed = (
            metrics["max_event_factor_abs_diff"] < TOLERANCE
            and metrics["max_event_score_abs_diff"] < TOLERANCE
            and metrics["max_final_factor_abs_diff"] < TOLERANCE
        )
        passed = passed and order_passed
        results.append({"order": order, "passed": order_passed, **metrics})
    empty_trainer = PMFTrainer(PMFConfig(rank=2, emit_regularization=False))
    empty_report = empty_trainer.apply_records([], shard_id="empty")
    empty_passed = (
        empty_report.empty
        and empty_report.received == 0
        and empty_report.version_after == 0
        and empty_trainer.counts["users"] == 0
        and empty_trainer.counts["items"] == 0
        and empty_trainer.predict("any-user", "any-item") == 0.0
    )
    empty_trainer.close()
    passed = passed and empty_passed
    report.check(
        "shard-reorder-empty",
        "Shard permutations and empty shards match the corresponding high-precision replay",
        passed,
        tolerance=TOLERANCE,
        orders=results,
        empty_shard_passed=empty_passed,
    )
    return {"orders": results, "empty_shard_passed": empty_passed}


def check_state_growth_and_dedup(report: AcceptanceReport) -> dict[str, Any]:
    trainer = PMFTrainer(PMFConfig(rank=8, seed=31337, emit_regularization=False))
    sparse_records = [
        (f"u_100000000{i}", f"i_200000000{i}", 1.0 + 0.1 * i)
        for i in range(24)
    ]
    for record in sparse_records:
        trainer.apply_rating(record)
    before_unknown = trainer.counts
    predictions = [
        trainer.predict("u_missing", "i_missing"),
        trainer.predict(sparse_records[0][0], "i_missing"),
        trainer.predict("u_missing", sparse_records[0][1]),
    ]
    after_unknown = trainer.counts
    duplicate_result = trainer.apply_rating(sparse_records[0])
    duplicate_again = trainer.apply_rating(sparse_records[0])
    integrity = trainer.verify_integrity()
    with tempfile.TemporaryDirectory(dir=WORK_ROOT) as directory:
        checkpoint = Path(directory) / "sparse.json"
        trainer.save_checkpoint(checkpoint)
        restored = PMFTrainer.load_checkpoint(checkpoint)
        restored_replay = restored.apply_rating(sparse_records[0])
        restored_integrity = restored.verify_integrity()
        restored.close()
    metrics = {
        "active_users": trainer.counts["users"],
        "active_items": trainer.counts["items"],
        "kernel_user_slots": trainer._kernel.user_count,
        "kernel_item_slots": trainer._kernel.item_count,
        "unknown_prediction_counts_unchanged": before_unknown == after_unknown,
        "predictions": predictions,
        "first_duplicate": {"accepted": duplicate_result.accepted, "duplicate": duplicate_result.duplicate},
        "second_duplicate": {"accepted": duplicate_again.accepted, "duplicate": duplicate_again.duplicate},
        "integrity_ok": integrity["ok"],
        "restored_replay_duplicate": restored_replay.duplicate,
        "restored_integrity_ok": restored_integrity["ok"],
    }
    passed = (
        trainer.counts["users"] == 24
        and trainer.counts["items"] == 24
        and trainer._kernel.user_count == 24
        and trainer._kernel.item_count == 24
        and before_unknown["users"] == after_unknown["users"]
        and before_unknown["items"] == after_unknown["items"]
        and duplicate_result.duplicate
        and duplicate_again.duplicate
        and integrity["ok"]
        and restored_replay.duplicate
        and restored_integrity["ok"]
    )
    report.check("state-growth-dedup", "Residency grows only with active entities and pair replay is idempotent", passed, **metrics)
    trainer.close()
    return metrics


def write_jsonl_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows) + "\n",
        encoding="utf-8",
    )


def recovery_fixture(root: Path) -> dict[str, Path]:
    fixture = root / "recovery-fixture"
    fixture.mkdir(parents=True, exist_ok=True)
    part00 = [
        {"user_id": f"u{u:02d}", "item_id": f"i{i:02d}", "rating": round(3.0 + 0.01 * (u * 15 + i), 6)}
        for u in range(20) for i in range(15)
    ]
    part01 = [
        {"user_id": f"u{u:02d}", "item_id": f"i{i:02d}", "rating": round(3.2 + 0.01 * ((u - 20) * 15 + i), 6)}
        for u in range(20, 40) for i in range(15)
    ]
    tail = [
        {"user_id": f"u{u:02d}", "item_id": f"i{i:02d}", "rating": round(2.8 + 0.01 * (u * 10 + i), 6)}
        for u in range(20) for i in range(15, 25)
    ]
    paths = {
        "part00": fixture / "part-00.jsonl",
        "part01": fixture / "part-01.jsonl",
        "tail": fixture / "tail-02.jsonl",
        "replay": fixture / "replay-part-00.jsonl",
        "empty": fixture / "00-empty.jsonl",
    }
    write_jsonl_rows(paths["part00"], part00)
    write_jsonl_rows(paths["part01"], part01)
    write_jsonl_rows(paths["tail"], tail)
    write_jsonl_rows(paths["replay"], part00)
    paths["empty"].write_text("# empty shard\n\n", encoding="utf-8")
    return paths


def run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "pmf_training.cli", *args],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        timeout=180,
        check=False,
    )


def compare_factor_states(left_path: Path, right_path: Path) -> dict[str, float | int]:
    left = json.loads(left_path.read_text(encoding="utf-8"))
    right = json.loads(right_path.read_text(encoding="utf-8"))
    if len(left["users"]) != len(right["users"]) or len(left["items"]) != len(right["items"]):
        raise AssertionError("factor entity count mismatch")
    max_diff = 0.0
    for left_user, right_user in zip(left["users"], right["users"]):
        if left_user["id"] != right_user["id"] or left_user["version"] != right_user["version"]:
            raise AssertionError("user identity/version order mismatch")
        max_diff = max(max_diff, max(abs(a - b) for a, b in zip(left_user["factor"], right_user["factor"])))
        max_diff = max(max_diff, abs(left_user["bias"] - right_user["bias"]))
    for left_item, right_item in zip(left["items"], right["items"]):
        if left_item["id"] != right_item["id"] or left_item["version"] != right_item["version"]:
            raise AssertionError("item identity/version order mismatch")
        max_diff = max(max_diff, max(abs(a - b) for a, b in zip(left_item["factor"], right_item["factor"])))
        max_diff = max(max_diff, abs(left_item["bias"] - right_item["bias"]))
    return {
        "max_factor_abs_diff": max_diff,
        "model_version_left": left["model_version"],
        "model_version_right": right["model_version"],
        "users": len(left["users"]),
        "items": len(left["items"]),
        "unique_pairs_left": left["objective"]["unique_pair_count"],
        "unique_pairs_right": right["objective"]["unique_pair_count"],
        "digest_equal": left["digest"] == right["digest"],
    }


def check_cli_recovery(report: AcceptanceReport) -> dict[str, Any]:
    run_dir = WORK_ROOT / f"cli-recovery-{int(time.time())}"
    run_dir.mkdir(parents=True, exist_ok=True)
    paths = recovery_fixture(run_dir)
    common = ["--rank", "4", "--learning-rate", "0.025", "--factor-reg", "0.02", "--bias-reg", "0.02", "--no-events"]
    stage1_dir = run_dir / "stage1"
    stage2_dir = run_dir / "stage2"
    continuous_dir = run_dir / "continuous"
    commands = {
        "stage1": run_cli([str(paths["part00"]), str(paths["part01"]), *common, "--output-dir", str(stage1_dir), "--no-sort-shards"]),
        "stage2": run_cli([
            "--resume", str(stage1_dir / "checkpoint.json"),
            str(paths["tail"]), str(paths["replay"]),
            *common, "--output-dir", str(stage2_dir), "--no-sort-shards",
        ]),
        "continuous": run_cli([
            str(paths["part00"]), str(paths["part01"]), str(paths["tail"]), str(paths["replay"]),
            *common, "--output-dir", str(continuous_dir), "--no-sort-shards",
        ]),
    }
    failures = {name: {"code": result.returncode, "stderr": result.stderr[-2000:], "stdout": result.stdout[-1000:]}
                for name, result in commands.items() if result.returncode != 0}
    if failures:
        report.check("cli-recovery", "CLI checkpoint recovery counts each pair once", False, failures=failures, run_dir=str(run_dir))
        return {"passed": False, "failures": failures, "run_dir": str(run_dir)}

    state_comparison = compare_factor_states(stage2_dir / "factors.json", continuous_dir / "factors.json")
    stage2_reports = json.loads((stage2_dir / "shard-reports.json").read_text(encoding="utf-8"))
    continuous_reports = json.loads((continuous_dir / "shard-reports.json").read_text(encoding="utf-8"))
    stage2_by_shard = {Path(item["path"]).name: item for item in stage2_reports if item.get("path")}
    continuous_by_shard = {Path(item["path"]).name: item for item in continuous_reports if item.get("path")}
    tail_report = stage2_by_shard["tail-02.jsonl"]
    replay_report = stage2_by_shard["replay-part-00.jsonl"]
    continuous_replay = continuous_by_shard["replay-part-00.jsonl"]
    restored = PMFTrainer.load_checkpoint(stage2_dir / "checkpoint.json")
    integrity = restored.verify_integrity()
    restored.close()
    duplicate_user_ids = len({user["id"] for user in json.loads((stage2_dir / "factors.json").read_text())["users"]}) != state_comparison["users"]
    metrics = {
        "run_dir": str(run_dir),
        "state_comparison": state_comparison,
        "stage2_tail": {"received": tail_report["received"], "accepted": tail_report["accepted"], "duplicates": tail_report["duplicates"]},
        "stage2_replay": {"received": replay_report["received"], "accepted": replay_report["accepted"], "duplicates": replay_report["duplicates"]},
        "continuous_replay": {"received": continuous_replay["received"], "accepted": continuous_replay["accepted"], "duplicates": continuous_replay["duplicates"]},
        "checkpoint_integrity": integrity,
        "duplicate_user_factor_rows": duplicate_user_ids,
    }
    passed = (
        state_comparison["max_factor_abs_diff"] < TOLERANCE
        and state_comparison["model_version_left"] == state_comparison["model_version_right"] == 800
        and state_comparison["unique_pairs_left"] == state_comparison["unique_pairs_right"] == 800
        and tail_report["accepted"] == 200 and tail_report["duplicates"] == 0
        and replay_report["accepted"] == 0 and replay_report["duplicates"] == 300
        and continuous_replay["duplicates"] == 300
        and integrity["ok"] and not duplicate_user_ids
    )
    report.check("cli-recovery", "CLI checkpoint recovery counts each pair once", passed, **metrics)
    return metrics


def check_performance(report: AcceptanceReport) -> dict[str, Any]:
    import benchmark

    metrics = benchmark.benchmark_fast(
        records=500_000,
        entities=100_000,
        rank=4,
        trials=3,
        warmup=100_000,
        seed=20261212,
    )
    passed = bool(metrics["stable_gate_passed"]) and metrics["median_rate"] >= 500_000
    summary = {
        "rates": [round(rate, 1) for rate in metrics["rates_updates_per_second"]],
        "median_rate": round(metrics["median_rate"], 1),
        "minimum_rate": round(metrics["minimum_rate"], 1),
        "maximum_rate": round(metrics["maximum_rate"], 1),
        "threshold": 500_000,
        "stable_gate_passed": metrics["stable_gate_passed"],
        "path": metrics["path"],
    }
    report.check("throughput-500k", "Native batch rating updates sustain 500,000/s with dedup and versions", passed, **summary)
    return summary


def main() -> int:
    report = AcceptanceReport()
    accuracy = check_numerical_trajectory(report)
    reorder = check_shard_reorder(report)
    state = check_state_growth_and_dedup(report)
    recovery = check_cli_recovery(report)
    performance = check_performance(report)
    overall = report.write(
        ARTIFACTS / "pmf-acceptance-report.json",
        extra={
            "accuracy": accuracy,
            "shard_reorder": reorder,
            "state_growth": state,
            "cli_recovery": recovery,
            "performance": performance,
        },
    )
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
