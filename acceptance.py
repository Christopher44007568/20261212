#!/usr/bin/env python3
"""End-to-end frozen-reference, differential, invariant, and performance acceptance."""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from tests.frozen_cases import FROZEN_CASES  # noqa: E402
from tests.reference import reference_report  # noqa: E402
from tests.test_contract import assert_report_matches_reference, run_cli, write_shards  # noqa: E402
import benchmark as benchmark_module  # noqa: E402


class CheckRecorder:
    def __init__(self) -> None:
        self.checks: list[dict] = []
        self.failures: list[dict] = []

    def check(self, name: str, passed: bool, detail: object = "") -> bool:
        item = {"name": name, "passed": bool(passed), "detail": detail}
        self.checks.append(item)
        if not passed:
            self.failures.append(item)
        return bool(passed)


def cargo_command() -> list[str]:
    cargo = os.environ.get("CARGO") or shutil.which("cargo")
    real_home = ROOT.parents[1]
    toolchain_cargo = real_home / ".rustup" / "toolchains" / "stable-x86_64-unknown-linux-gnu" / "bin" / "cargo"
    if not toolchain_cargo.is_file():
        candidates = sorted((real_home / ".rustup" / "toolchains").glob("*/bin/cargo"))
        if candidates:
            toolchain_cargo = candidates[-1]
    if toolchain_cargo.is_file():
        cargo = str(toolchain_cargo)
    if not cargo:
        raise RuntimeError("cargo not found")
    return [cargo]


def build_release(recorder: CheckRecorder) -> None:
    cargo = cargo_command()[0]
    toolchain_bin = str(Path(cargo).parent)
    env = os.environ.copy()
    env["PATH"] = toolchain_bin + os.pathsep + env.get("PATH", "")
    started = time.perf_counter()
    completed = subprocess.run(
        [cargo, "build", "--release"], cwd=ROOT, env=env, text=True,
        capture_output=True, check=False,
    )
    elapsed = time.perf_counter() - started
    detail = (completed.stderr or completed.stdout).strip().splitlines()[-1:] or ["build finished"]
    recorder.check("cargo-build-release", completed.returncode == 0, {"elapsed_seconds": round(elapsed, 2), "detail": detail[-1]})
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr)


def run_python_unittests(recorder: CheckRecorder) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )
    log_path = ROOT / "artifacts" / "unittest.log"
    log_path.parent.mkdir(exist_ok=True)
    log_path.write_text(completed.stdout + "\n" + completed.stderr, encoding="utf-8")
    last_lines = (completed.stdout + completed.stderr).strip().splitlines()[-4:]
    recorder.check("python-unittest", completed.returncode == 0, "\n".join(last_lines))


def compare_with_reference(actual: dict, expected: dict) -> str | None:
    case = unittest.TestCase()
    try:
        assert_report_matches_reference(case, actual, expected)
    except AssertionError as error:
        return str(error)
    return None


def check_frozen_cases(recorder: CheckRecorder) -> None:
    with tempfile.TemporaryDirectory(prefix="af-accept-frozen-") as temporary:
        directory = Path(temporary)
        for index, (name, case) in enumerate(FROZEN_CASES.items()):
            case_dir = directory / name
            case_dir.mkdir()
            seed = 500_760 + index
            shard_paths = write_shards(case_dir, case["records"], shard_count=3, seed=seed)
            output = case_dir / "report.json"
            actual = run_cli(shard_paths, output)

            shard_records: list[dict] = []
            for path in shard_paths:
                shard_records.extend(
                    json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
                )
            expected = reference_report(shard_records)
            mismatch = compare_with_reference(actual, expected)
            recorder.check(
                f"frozen/{name}/decimal-reference-parity",
                mismatch is None,
                mismatch or f"records={len(case['records'])} valid={actual['valid_population']}",
            )

            wanted = case["expected"]
            hard_failures = []
            if actual["status"] != wanted["status"]:
                hard_failures.append(f"status {actual['status']} != {wanted['status']}")
            if actual["valid_population"] != wanted["valid_population"]:
                hard_failures.append(f"valid_population {actual['valid_population']} != {wanted['valid_population']}")
            for key in (
                "unique_persons", "exposed_population", "unexposed_population",
                "exposed_event_count", "unexposed_event_count",
                "duplicate_identity_count", "group_count", "missing_group_count",
                "duplicate_record_count",
            ):
                if key in wanted:
                    actual_value = actual["counts"].get(key) if key in actual["counts"] else actual.get(key)
                    if actual_value != wanted[key]:
                        hard_failures.append(f"{key} {actual_value!r} != {wanted[key]!r}")
            if wanted.get("attributable_fraction") is None:
                if actual["attributable_fraction"] is not None:
                    hard_failures.append("attributable_fraction should be null")
            elif abs(actual["attributable_fraction"] - wanted["attributable_fraction"]) > 1e-12:
                hard_failures.append(
                    f"AF {actual['attributable_fraction']!r} != {wanted['attributable_fraction']!r}"
                )
            if actual["interval"]["status"] != wanted["interval_status"]:
                hard_failures.append(
                    f"interval status {actual['interval']['status']} != {wanted['interval_status']}"
                )
            recorder.check(f"frozen/{name}/hard-contract", not hard_failures, "; ".join(hard_failures) or "ok")


def check_random_shards(recorder: CheckRecorder, scenarios: int = 40) -> None:
    rng = random.Random(500_761)
    with tempfile.TemporaryDirectory(prefix="af-accept-random-") as temporary:
        directory = Path(temporary)
        failures = []
        for scenario in range(scenarios):
            records = []
            people = [f"person-{scenario}-{index}" for index in range(rng.randint(15, 120))]
            group_choices = [None, "A", "B", "C", "missing-bucket"]
            for person in people:
                version = rng.randint(1, 6)
                records.append({
                    "person_id": person,
                    "group": rng.choice(group_choices),
                    "group_version": version,
                    "exposed": rng.random() < 0.58,
                    "event": rng.random() < 0.38,
                    "version": version,
                })
                if rng.random() < 0.25:
                    records.append(dict(records[-1]))
                if rng.random() < 0.15:
                    records.append({
                        "person_id": person,
                        "event": rng.choice([True, False]),
                        "event_version": version + 1,
                        "version": version + 1,
                    })

            case_dir = directory / f"scenario-{scenario:03d}"
            case_dir.mkdir()
            shard_count = rng.randint(1, 8)
            shard_paths = write_shards(case_dir, records, shard_count=shard_count, seed=9000 + scenario)
            output = case_dir / "report.json"
            actual = run_cli(shard_paths, output)
            shard_records = []
            for path in shard_paths:
                shard_records.extend(
                    json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
                )
            expected = reference_report(shard_records)
            mismatch = compare_with_reference(actual, expected)
            if mismatch:
                failures.append({"scenario": scenario, "shards": shard_count, "error": mismatch[:1000]})

        recorder.check(
            f"random-shard-differential-{scenarios}-scenarios",
            not failures,
            {"failed": len(failures), "failures": failures[:5]},
        )


def check_invariants(recorder: CheckRecorder) -> None:
    case = FROZEN_CASES["missing_group_and_duplicates"]
    with tempfile.TemporaryDirectory(prefix="af-invariants-") as temporary:
        directory = Path(temporary)
        paths = write_shards(directory, case["records"], shard_count=2, seed=7601)
        report_path = directory / "report.json"
        report = run_cli(paths, report_path)

        group_valid_sum = sum(group["table"]["valid_population"] for group in report["groups"])
        group_event_sum = sum(
            group["table"]["exposed_event_count"] + group["table"]["unexposed_event_count"]
            for group in report["groups"]
        )
        invariant_failures = []
        if group_valid_sum != report["valid_population"]:
            invariant_failures.append("group valid populations do not sum to overall valid population")
        if group_event_sum != report["exposed_event_count"] + report["unexposed_event_count"]:
            invariant_failures.append("group event counts do not sum to overall event counts")
        if not any(group["missing_group"] for group in report["groups"]):
            invariant_failures.append("missing group layer was deleted")
        missing_group = next(group for group in report["groups"] if group["missing_group"])
        if missing_group["table"]["valid_population"] != 2:
            invariant_failures.append("missing group should retain two complete individuals")
        duplicate_ids = {item["person_id"] for item in report["duplicate_identities"]}
        if "m1" not in duplicate_ids:
            invariant_failures.append("duplicate identity m1 is absent")
        if report["counts"]["duplicate_identity_count"] != len(report["duplicate_identities"]):
            invariant_failures.append("duplicate count does not match identity list length")
        recorder.check("group-and-identity-invariants", not invariant_failures, "; ".join(invariant_failures) or "ok")

    zero_case = FROZEN_CASES["zero_events"]
    with tempfile.TemporaryDirectory(prefix="af-zero-") as temporary:
        directory = Path(temporary)
        input_path = directory / "zero.jsonl"
        write_shards(directory, zero_case["records"], shard_count=1, seed=7602)
        # write_shards names the file shard-000.jsonl; use the generated path.
        input_path = directory / "shard-000.jsonl"
        report_path = directory / "zero-report.json"
        report = run_cli([input_path], report_path)
        zero_failures = []
        if report["exposed_event_count"] != 0 or report["unexposed_event_count"] != 0:
            zero_failures.append("zero event layer was filled with default events")
        if report["valid_population"] != 8:
            zero_failures.append("zero event layer changed valid population")
        if report["attributable_fraction"] is not None:
            zero_failures.append("non-estimable zero-event AF was fabricated")
        if report["interval"]["lower"] is not None or report["interval"]["upper"] is not None:
            zero_failures.append("zero-event interval was fabricated")
        recorder.check("zero-event-no-defaults", not zero_failures, "; ".join(zero_failures) or "ok")


def run_performance(recorder: CheckRecorder) -> dict:
    report_path = ROOT / "artifacts" / "benchmark-report.json"
    summary = benchmark_module.run_benchmark(records=1_200_000, rounds=5, output=report_path)
    recorder.check(
        "throughput-1200000-records-per-second",
        summary["threshold_passed"],
        {
            "median_rps": summary["median_records_per_second"],
            "minimum_rps": summary["minimum_records_per_second"],
            "rounds": [round_item["records_per_second"] for round_item in summary["rounds"]],
            "profile": summary["profile"],
        },
    )
    return summary


def main() -> int:
    started = time.time()
    recorder = CheckRecorder()
    ROOT.joinpath("artifacts").mkdir(exist_ok=True)

    try:
        build_release(recorder)
        run_python_unittests(recorder)
        check_frozen_cases(recorder)
        check_random_shards(recorder)
        check_invariants(recorder)
        benchmark_summary = run_performance(recorder)
    except Exception as error:  # noqa: BLE001 - acceptance report must capture infrastructure failures
        recorder.check("acceptance-execution", False, repr(error))
        benchmark_summary = None

    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - started, 2),
        "passed": not recorder.failures,
        "check_count": len(recorder.checks),
        "failure_count": len(recorder.failures),
        "checks": recorder.checks,
        "failures": recorder.failures,
        "benchmark": benchmark_summary,
    }
    report_path = ROOT / "artifacts" / "acceptance-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "passed": report["passed"],
        "check_count": report["check_count"],
        "failure_count": report["failure_count"],
        "report": str(report_path),
        "benchmark_median_rps": benchmark_summary.get("median_records_per_second") if benchmark_summary else None,
    }, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
