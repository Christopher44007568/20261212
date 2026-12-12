#!/usr/bin/env python3
"""Differential tests for the C++ CIDR engine against the exact Python oracle."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from cidr_reference import ReferenceStore, reference_batch  # noqa: E402

CLI = ROOT / "build" / "cidr-query"


class DifferentialFailure(AssertionError):
    pass


def run_cli_batch(payload: dict) -> dict:
    result = subprocess.run(
        [str(CLI), "batch"],
        input=json.dumps(payload, ensure_ascii=False),
        text=True,
        capture_output=True,
        check=True,
        cwd=ROOT,
    )
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise DifferentialFailure(f"CLI did not return JSON: {exc}\nstdout={result.stdout}\nstderr={result.stderr}")


def run_cli_stream(commands: list[dict]) -> list[dict]:
    input_text = "\n".join(json.dumps(command, ensure_ascii=False) for command in commands) + "\n"
    result = subprocess.run(
        [str(CLI), "stream"],
        input=input_text,
        text=True,
        capture_output=True,
        check=True,
        cwd=ROOT,
    )
    responses = []
    for line_number, line in enumerate(result.stdout.splitlines(), 1):
        if not line.strip():
            continue
        try:
            responses.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise DifferentialFailure(f"stream line {line_number} is not JSON: {exc}\n{line}")
    if len(responses) != len(commands):
        raise DifferentialFailure(
            f"stream response count {len(responses)} != command count {len(commands)}"
        )
    return responses


def rule_error_key(error: dict) -> tuple:
    return (
        error.get("index"),
        error.get("code"),
        str(error.get("rule_id", "")),
        error.get("kind"),
    )


def assert_response_matches(actual: dict, expected: dict, context: str) -> None:
    for field in ("store_version", "valid_rule_count", "query_count", "matched_count"):
        if actual.get(field) != expected.get(field):
            raise DifferentialFailure(
                f"{context}: field {field} actual={actual.get(field)!r} expected={expected.get(field)!r}"
            )

    actual_errors = [rule_error_key(item) for item in actual.get("rule_errors", [])]
    expected_errors = [rule_error_key(item) for item in expected.get("rule_errors", [])]
    if actual_errors != expected_errors:
        raise DifferentialFailure(
            f"{context}: rule errors differ\nactual={actual_errors}\nexpected={expected_errors}"
        )

    actual_results = actual.get("results", [])
    expected_results = expected.get("results", [])
    if len(actual_results) != len(expected_results):
        raise DifferentialFailure(
            f"{context}: result count {len(actual_results)} != {len(expected_results)}"
        )

    for position, (actual_result, expected_result) in enumerate(zip(actual_results, expected_results)):
        label = f"{context}: result {position} input={expected_result.get('input')!r}"
        if actual_result.get("index") != expected_result.get("index"):
            raise DifferentialFailure(f"{label}: index {actual_result.get('index')} != {expected_result.get('index')}")
        if actual_result.get("status") != expected_result.get("status"):
            raise DifferentialFailure(
                f"{label}: status {actual_result.get('status')!r} != {expected_result.get('status')!r}"
            )
        if expected_result.get("status") == "matched":
            if str(actual_result.get("rule_id")) != str(expected_result.get("rule_id")):
                raise DifferentialFailure(
                    f"{label}: rule_id {actual_result.get('rule_id')!r} != {expected_result.get('rule_id')!r}"
                )
            for field in ("prefix_length", "rule_version"):
                if actual_result.get(field) != expected_result.get(field):
                    raise DifferentialFailure(
                        f"{label}: {field} {actual_result.get(field)!r} != {expected_result.get(field)!r}"
                    )
        elif expected_result.get("status") == "error":
            actual_error = actual_result.get("error") or {}
            expected_error = expected_result.get("error") or {}
            if actual_error.get("code") != expected_error.get("code"):
                raise DifferentialFailure(
                    f"{label}: error code {actual_error.get('code')!r} != {expected_error.get('code')!r}"
                )


def check_batch(payload: dict, context: str) -> dict:
    actual = run_cli_batch(payload)
    expected = reference_batch(payload)
    assert_response_matches(actual, expected, context)
    return actual


def edge_case_scenario() -> dict:
    return {
        "rules": [
            {"id": "r0", "prefix": "0.0.0.0/0", "version": 1},
            {"id": "r8", "prefix": "10.0.0.0/8", "version": 2},
            {"id": "r16", "prefix": "10.1.0.0/16", "version": 3},
            {"id": "r24", "prefix": "192.168.1.0/24", "version": 4},
            {"id": "r32", "prefix": "192.168.1.7/32", "version": 5},
            {"id": "host-bits-zero", "prefix": "1.2.3.4/0", "version": 6},
            {"id": "empty-prefix", "prefix": "", "version": 1},
            {"id": "missing-address", "prefix": "/0", "version": 1},
            {"id": "bad-length", "prefix": "10.0.0.0/33", "version": 1},
            {"id": "bad-octet", "prefix": "10.0.0.256/24", "version": 1},
            {"prefix": "10.2.0.0/16", "version": 1},
        ],
        "queries": [
            "0.0.0.0",
            "255.255.255.255",
            "1.2.3.4",
            "10.0.0.1",
            "10.1.2.3",
            "10.1.0.1",
            "192.168.1.1",
            "192.168.1.7",
            "192.168.1.8",
            "172.16.0.1",
            "",
            "256.1.1.1",
            "1.2.3",
            "1.2.3.4.5",
            "10.0.0.0/8",
            "not-an-ip",
        ],
    }


def overlap_and_duplicate_scenario() -> dict:
    return {
        "rules": [
            # Deliberately longest-first and then broadest-last.  Correct
            # selection must depend on prefix length, not insertion order.
            {"id": "specific-32", "prefix": "203.0.113.9/32", "version": 1},
            {"id": "specific-24", "prefix": "203.0.113.0/24", "version": 1},
            {"id": "specific-16", "prefix": "203.0.0.0/16", "version": 1},
            {"id": "specific-8", "prefix": "203.0.0.0/8", "version": 1},
            {"id": "default", "prefix": "0.0.0.0/0", "version": 1},
            # Exact duplicate CIDR with distinct identities and versions.
            {"id": "dup-old", "prefix": "10.0.0.0/8", "version": 1},
            {"id": "dup-new", "prefix": "10.0.0.0/8", "version": 9},
            # Same prefix, same version, later input order wins.
            {"id": "tie-first", "prefix": "172.16.0.0/12", "version": 3},
            {"id": "tie-second", "prefix": "172.16.0.0/12", "version": 3},
        ],
        "updates": [
            {"op": "upsert", "rule": {"id": "dup-new", "prefix": "10.0.0.0/8", "version": 10}},
            {"op": "delete", "id": "specific-32"},
            {"op": "upsert", "rule": {"id": "tail-last", "prefix": "198.51.100.77/32", "version": 2}},
        ],
        "queries": [
            "203.0.113.9",
            "203.0.113.10",
            "203.1.2.3",
            "10.255.255.255",
            "172.31.255.255",
            "172.32.0.1",
            "198.51.100.77",
            "8.8.8.8",
        ],
    }


def tail_rule_scenario(rule_count: int = 5000, query_count: int = 2000) -> dict:
    rng = random.Random(50059)
    rules = []
    for i in range(rule_count - 1):
        length = rng.choice([0, 8, 16, 24, 32])
        address = rng.getrandbits(32) & ((0xFFFFFFFF << (32 - length)) & 0xFFFFFFFF if length else 0)
        rules.append({"id": f"tail-fill-{i:05d}", "prefix": f"{ip_text(address)}/{length}", "version": rng.randint(1, 9)})
    rules.append({"id": "last-rule-must-win", "prefix": "198.51.100.250/32", "version": 7})
    queries = [f"198.51.100.250"]
    for _ in range(query_count - 1):
        queries.append(ip_text(rng.getrandbits(32)))
    return {"rules": rules, "queries": queries}


def ip_text(value: int) -> str:
    return f"{(value >> 24) & 255}.{(value >> 16) & 255}.{(value >> 8) & 255}.{value & 255}"


def large_batch_scenario(rule_count: int = 240, query_count: int = 100000) -> dict:
    rng = random.Random(41750059)
    rules = []
    for i in range(rule_count):
        length = rng.choice([0, 1, 8, 12, 16, 20, 24, 28, 32])
        mask = 0 if length == 0 else (0xFFFFFFFF << (32 - length)) & 0xFFFFFFFF
        network = rng.getrandbits(32) & mask
        rules.append({"id": i + 1, "prefix": f"{ip_text(network)}/{length}", "version": rng.randint(1, 20)})
    queries = [ip_text(rng.getrandbits(32)) for _ in range(query_count)]
    # Put many queries inside known prefixes to exercise matched paths.
    for i in range(0, query_count, 997):
        rule = rules[i % len(rules)]
        prefix = rule["prefix"]
        network_text, length_text = prefix.split("/")
        length = int(length_text)
        base = int.from_bytes(bytes(int(part) for part in network_text.split(".")), "big")
        if length < 32:
            base |= rng.getrandbits(32 - length)
        queries[i] = ip_text(base)
    return {"rules": rules, "queries": queries}


def stream_scenario() -> list[dict]:
    return [
        {"request_id": "replace-1", "op": "replace", "rules": [
            {"id": 1, "prefix": "0.0.0.0/0", "version": 1},
            {"id": 2, "prefix": "10.0.0.0/8", "version": 1},
            {"id": 3, "prefix": "10.1.0.0/16", "version": 1},
        ]},
        {"request_id": "query-1", "op": "query", "queries": ["8.8.8.8", "10.2.2.2", "10.1.9.9"]},
        {"request_id": "empty-query-state", "op": "query", "queries": []},
        {"request_id": "query-after-empty", "op": "query", "queries": ["10.1.9.9"]},
        {"request_id": "update-longer", "op": "upsert", "rule": {"id": 4, "prefix": "10.1.2.0/24", "version": 2}},
        {"request_id": "query-longer", "op": "query", "queries": ["10.1.2.9", "10.1.3.9"]},
        {"request_id": "update-old-version", "op": "upsert", "rule": {"id": 3, "prefix": "10.1.0.0/16", "version": 9}},
        {"request_id": "query-version", "op": "query", "queries": ["10.1.9.9"]},
        {"request_id": "delete-longer", "op": "delete", "id": 4},
        {"request_id": "query-after-delete", "op": "query", "queries": ["10.1.2.9"]},
        {"request_id": "delete-broad", "op": "delete", "id": 2},
        {"request_id": "query-broad-deleted", "op": "query", "queries": ["10.2.2.2", "10.1.9.9"]},
        {"request_id": "delete-missing", "op": "delete", "id": "does-not-exist"},
        {"request_id": "stats", "op": "stats"},
        {"request_id": "invalid-command-json-line-checked-separately", "op": "query", "queries": ["bad"]},
    ]


def expected_stream_responses(commands: list[dict]) -> list[dict]:
    store = ReferenceStore()
    expected = []
    for command in commands:
        operation = str(command.get("op", command.get("type", "query"))).lower()
        request_id = command.get("request_id")
        if operation == "replace":
            errors = store.replace_rules(command.get("rules", []))
            response = store.response([], errors)
        elif operation == "upsert":
            errors = store.apply_updates([command])
            response = store.response([], errors)
        elif operation == "update":
            errors = store.apply_updates(command.get("updates", []))
            response = store.response([], errors)
        elif operation == "delete":
            errors = store.apply_updates([command])
            response = store.response([], errors)
        elif operation == "query":
            response = store.response(command.get("queries", []), [])
        elif operation == "stats":
            response = {"store_version": store.version, "valid_rule_count": len(store.rules)}
        elif operation == "reset":
            store = ReferenceStore()
            response = store.response([], [])
        else:
            response = {"ok": False}
        if request_id is not None:
            response["request_id"] = request_id
        expected.append(response)
    return expected


def random_stream_fuzz(seed: int, command_count: int = 120) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    commands: list[dict] = []
    for command_index in range(command_count):
        kind = rng.choices(
            ["replace", "upsert", "delete", "query", "empty_query"],
            weights=[1, 4, 2, 5, 1],
            k=1,
        )[0]
        if kind == "replace":
            rules = []
            for rule_index in range(rng.randint(1, 25)):
                length = rng.choice([0, 1, 8, 16, 24, 32])
                mask = 0 if length == 0 else (0xFFFFFFFF << (32 - length)) & 0xFFFFFFFF
                network = rng.getrandbits(32) & mask
                rules.append({
                    "id": f"f{seed}-{rule_index % 12}",
                    "prefix": f"{ip_text(network)}/{length}",
                    "version": rng.randint(1, 5),
                })
            if rng.random() < 0.15:
                rules.append({"id": "bad", "prefix": rng.choice(["", "bad", "1.2.3.4/33", "10.0.0.256/24"])})
            commands.append({"op": "replace", "rules": rules})
        elif kind == "upsert":
            length = rng.choice([0, 8, 16, 24, 32])
            mask = 0 if length == 0 else (0xFFFFFFFF << (32 - length)) & 0xFFFFFFFF
            network = rng.getrandbits(32) & mask
            command = {"op": "upsert", "rule": {
                "id": f"f{seed}-{rng.randrange(12)}",
                "prefix": f"{ip_text(network)}/{length}",
                "version": rng.randint(1, 8),
            }}
            if rng.random() < 0.1:
                command["rule"]["prefix"] = ""
            commands.append(command)
        elif kind == "delete":
            commands.append({"op": "delete", "id": f"f{seed}-{rng.randrange(14)}"})
        elif kind == "empty_query":
            commands.append({"op": "query", "queries": []})
        else:
            queries = []
            for _ in range(rng.randint(1, 40)):
                if rng.random() < 0.12:
                    queries.append(rng.choice(["", "bad", "256.1.1.1", "1.2.3"]))
                else:
                    queries.append(ip_text(rng.getrandbits(32)))
            commands.append({"op": "query", "queries": queries})
    return commands, expected_stream_responses(commands)


def check_text_protocol() -> int:
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        rules_path = directory / "rules.txt"
        queries_path = directory / "queries.txt"
        rules_path.write_text(
            "# rule_id prefix version\n"
            "R0 0.0.0.0/0 1\n"
            "R32 192.0.2.5/32 4\n"
            "REMPTY,,2\n"
            "RBAD 10.0.0.0/33 1\n",
            encoding="utf-8",
        )
        queries_path.write_text("8.8.8.8\n192.0.2.5\n\nnot-ip\n", encoding="utf-8")
        result = subprocess.run(
            [str(CLI), "text", "--rules", str(rules_path), "--queries", str(queries_path)],
            text=True,
            capture_output=True,
            check=True,
            cwd=ROOT,
        )
        response = json.loads(result.stdout)
        assert response["valid_rule_count"] == 2
        errors = {(item["rule_id"], item["code"]) for item in response["rule_errors"]}
        assert ("REMPTY", "empty_prefix") in errors
        assert ("RBAD", "prefix_length_out_of_range") in errors
        assert response["results"][0]["rule_id"] == "R0"
        assert response["results"][1]["rule_id"] == "R32"
        assert response["results"][1]["prefix_length"] == 32
        assert response["results"][2]["error"]["code"] == "empty_address"
        assert response["results"][3]["error"]["code"] == "invalid_address"
        return 8


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default=str(ROOT / "reports" / "differential-report.json"))
    args = parser.parse_args()

    if not CLI.exists():
        print(f"missing {CLI}; run make first", file=sys.stderr)
        return 2

    checks = []

    def record(name: str, count: int) -> None:
        checks.append({"name": name, "comparisons": count, "ok": True})
        print(f"PASS {name} ({count} comparisons)")

    try:
        payload = edge_case_scenario()
        actual = check_batch(payload, "edge-cases")
        record("edge-cases", len(payload["queries"]) + len(actual["rule_errors"]))

        payload = overlap_and_duplicate_scenario()
        actual = check_batch(payload, "overlap-duplicates-updates")
        # Explicit priority assertions from the prompt's failure mode.
        by_input = {item["input"]: item for item in actual["results"]}
        assert by_input["203.0.113.9"]["rule_id"] == "specific-24", by_input["203.0.113.9"]
        assert by_input["203.0.113.10"]["rule_id"] == "specific-24"
        assert by_input["10.255.255.255"]["rule_id"] == "dup-new"
        assert by_input["172.31.255.255"]["rule_id"] == "tie-second"
        assert by_input["198.51.100.77"]["rule_id"] == "tail-last"
        record("overlap-duplicates-updates", len(payload["queries"]))

        payload = tail_rule_scenario()
        actual = check_batch(payload, "tail-rule")
        tail_result = actual["results"][0]
        assert tail_result["rule_id"] == "last-rule-must-win", tail_result
        record("tail-rule", len(payload["queries"]))

        payload = large_batch_scenario()
        actual = check_batch(payload, "large-batch")
        assert actual["matched_count"] > 1000
        record("large-batch", len(payload["queries"]))

        commands = stream_scenario()
        expected = expected_stream_responses(commands)
        actual_responses = run_cli_stream(commands)
        for index, (actual_response, expected_response) in enumerate(zip(actual_responses, expected)):
            context = f"stream command {index} {commands[index].get('request_id')}"
            if "results" in expected_response:
                assert_response_matches(actual_response, expected_response, context)
            else:
                for field in ("store_version", "valid_rule_count"):
                    assert actual_response.get(field) == expected_response.get(field), (
                        context, field, actual_response, expected_response
                    )
        empty_index = 2
        before = actual_responses[1]
        empty = actual_responses[empty_index]
        after = actual_responses[3]
        assert empty["query_count"] == 0 and empty["results"] == []
        assert empty["store_version"] == before["store_version"]
        assert after["store_version"] == before["store_version"]
        assert after["results"][0]["rule_id"] == before["results"][2]["rule_id"]
        record("jsonl-consecutive-updates-and-empty-query", len(commands))

        for seed in range(12):
            commands, expected = random_stream_fuzz(1000 + seed)
            actual_responses = run_cli_stream(commands)
            comparison_count = 0
            for index, (actual_response, expected_response) in enumerate(zip(actual_responses, expected)):
                if "results" in expected_response:
                    assert_response_matches(
                        actual_response, expected_response, f"fuzz seed {seed} command {index}"
                    )
                    comparison_count += len(expected_response.get("results", []))
                else:
                    assert actual_response.get("store_version") == expected_response["store_version"]
                    assert actual_response.get("valid_rule_count") == expected_response["valid_rule_count"]
                    comparison_count += 2
            record(f"random-stream-fuzz-{seed}", comparison_count)

        # Empty request and empty query list must not create state or output.
        empty_payload = {"rules": [], "queries": []}
        actual = check_batch(empty_payload, "empty-batch")
        assert actual["valid_rule_count"] == 0 and actual["store_version"] == 1
        assert actual["results"] == [] and actual["matched_count"] == 0
        record("empty-batch", 1)

        text_checks = check_text_protocol()
        record("text-protocol-boundaries", text_checks)

    except Exception as exc:  # noqa: BLE001 - report and exit nonzero
        report = {
            "ok": False,
            "failure": str(exc),
            "checks": checks,
        }
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"DIFFERENTIAL FAILURE: {exc}", file=sys.stderr)
        print(f"report: {report_path}", file=sys.stderr)
        return 1

    report = {"ok": True, "checks": checks, "total_checks": sum(item["comparisons"] for item in checks)}
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nAll differential checks passed: {report['total_checks']} comparisons across {len(checks)} groups")
    print(f"report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
