#!/usr/bin/env python3
"""Exact naive reference for the CIDR rule batch engine.

The production engine uses a compact compressed trie.  This reference keeps
the semantics deliberately simple: every query scans every active rule and
selects the winner by prefix length, rule version, and update sequence.
It is the oracle used by tests/differential.py.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import Any


def _trim(text: str) -> str:
    return text.strip()


def _decimal_token(text: str) -> bool:
    return bool(text) and all("0" <= ch <= "9" for ch in text)


def parse_ipv4(text: Any) -> tuple[int | None, str, str]:
    if not isinstance(text, str):
        return None, "invalid_address", "IPv4 address must be a string"
    value = _trim(text)
    if not value:
        return None, "empty_address", "IPv4 address is empty"
    if "/" in value:
        return None, "invalid_address", "A query must be a plain IPv4 address without a prefix length"

    parts = value.split(".")
    if len(parts) != 4:
        return None, "invalid_address", "IPv4 address must contain four dotted octets"
    octets: list[int] = []
    for token in parts:
        if not _decimal_token(token) or len(token) > 3:
            return None, "invalid_address", "IPv4 octet is not a decimal integer in 0..255"
        if len(token) > 1 and token[0] == "0":
            return None, "invalid_address", "IPv4 octet must not have leading zeroes"
        octet = int(token)
        if octet > 255:
            return None, "invalid_address", "IPv4 octet is not a decimal integer in 0..255"
        octets.append(octet)
    return (
        (octets[0] << 24) | (octets[1] << 16) | (octets[2] << 8) | octets[3],
        "",
        "",
    )


def parse_cidr4(text: Any) -> tuple[tuple[int, int] | None, str, str]:
    if not isinstance(text, str):
        return None, "invalid_cidr", "CIDR prefix must be a string"
    value = _trim(text)
    if not value:
        return None, "empty_prefix", "CIDR prefix is empty"
    if value.count("/") != 1:
        return None, "invalid_cidr", "CIDR must contain exactly one '/'"

    address_text, length_text = value.split("/", 1)
    address, code, message = parse_ipv4(address_text)
    if address is None:
        if code == "empty_address":
            code = "empty_prefix_address"
        return None, code, message

    length_text = _trim(length_text)
    if not _decimal_token(length_text) or len(length_text) > 2:
        return None, "invalid_prefix_length", "Prefix length must be a decimal integer from 0 to 32"
    length = int(length_text)
    if length > 32:
        return None, "prefix_length_out_of_range", "IPv4 prefix length must be in 0..32"

    mask = 0 if length == 0 else (0xFFFFFFFF << (32 - length)) & 0xFFFFFFFF
    return (address & mask, length), "", ""


def _version(value: Any, default: int = 1) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = _trim(value)
        if text[:1].lower() == "v":
            text = text[1:]
        if _decimal_token(text):
            return int(text)
    return default


def _rule_fields(value: dict[str, Any]) -> tuple[Any, str, Any, int]:
    rule_id = value.get("id", value.get("rule_id"))
    prefix = value.get("prefix", value.get("cidr", value.get("prefix_text", value.get("network"))))
    version = _version(value.get("version", value.get("rule_version")), 1)
    return rule_id, prefix if isinstance(prefix, str) else "", version


@dataclass
class ReferenceStore:
    version: int = 0
    sequence: int = 0
    rules: dict[str, dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        if self.rules is None:
            self.rules = {}

    def _next_sequence(self) -> int:
        self.sequence += 1
        return self.sequence

    def replace_rules(self, raw_rules: Any) -> list[dict[str, Any]]:
        self.rules.clear()
        self.sequence = 0
        diagnostics: list[dict[str, Any]] = []
        for index, raw in enumerate(raw_rules if isinstance(raw_rules, list) else []):
            if not isinstance(raw, dict):
                diagnostics.append(self._diagnostic(index, "", raw, "invalid_rule", "Rule must be an object"))
                continue
            rule_id, prefix, version = _rule_fields(raw)
            if rule_id is None or _trim(str(rule_id)) == "":
                diagnostics.append(self._diagnostic(index, "", prefix, "empty_rule_id", "Rule identity must not be empty"))
                continue
            parsed, code, message = parse_cidr4(prefix)
            if parsed is None:
                diagnostics.append(self._diagnostic(index, str(rule_id), prefix, code, message))
                continue
            network, length = parsed
            key = str(rule_id)
            self.rules[key] = {
                "id_value": rule_id,
                "network": network,
                "length": length,
                "version": version,
                "sequence": self._next_sequence(),
            }
        self.version += 1
        return diagnostics

    def apply_updates(self, raw_updates: Any) -> list[dict[str, Any]]:
        diagnostics: list[dict[str, Any]] = []
        changed = False
        for index, raw in enumerate(raw_updates if isinstance(raw_updates, list) else []):
            if not isinstance(raw, dict):
                diagnostics.append(self._diagnostic(index, "", raw, "invalid_update", "Update must be an object"))
                continue
            operation = str(raw.get("op", raw.get("operation", raw.get("type", "upsert")))).lower()
            rule_id = raw.get("id", raw.get("rule_id"))
            if operation in {"delete", "remove", "delete_rule"}:
                key = "" if rule_id is None else str(rule_id).strip()
                if not key:
                    diagnostics.append(self._diagnostic(index, "", raw.get("id", ""),
                                                         "empty_rule_id", "Delete operation needs a rule id"))
                elif key in self.rules:
                    del self.rules[key]
                    changed = True
                continue

            rule_value = raw.get("rule")
            source = rule_value if isinstance(rule_value, dict) else raw
            rule_id, prefix, version = _rule_fields(source)
            if (rule_id is None or _trim(str(rule_id)) == "") and rule_id is None:
                rule_id = raw.get("id", raw.get("rule_id"))
            key = "" if rule_id is None else str(rule_id).strip()
            if not key:
                diagnostics.append(self._diagnostic(index, "", prefix, "empty_rule_id", "Rule identity must not be empty"))
                continue
            parsed, code, message = parse_cidr4(prefix)
            if parsed is None:
                diagnostics.append(self._diagnostic(index, key, prefix, code, message))
                continue
            network, length = parsed
            self.rules[key] = {
                "id_value": rule_id,
                "network": network,
                "length": length,
                "version": version,
                "sequence": self._next_sequence(),
            }
            changed = True
        if changed:
            self.version += 1
        return diagnostics

    def query(self, raw_query: Any, index: int) -> dict[str, Any]:
        if isinstance(raw_query, dict):
            raw_query = raw_query.get("address", raw_query.get("ip", raw_query.get("query", raw_query.get("target", ""))))
        address, code, message = parse_ipv4(raw_query)
        if address is None:
            return {
                "index": index,
                "input": raw_query if isinstance(raw_query, str) else "",
                "status": "error",
                "error": self._diagnostic(index, "", raw_query, code, message, kind="query"),
            }

        best_key: str | None = None
        best: dict[str, Any] | None = None
        for key, rule in self.rules.items():
            mask = 0 if rule["length"] == 0 else (0xFFFFFFFF << (32 - rule["length"])) & 0xFFFFFFFF
            if (address & mask) != rule["network"]:
                continue
            if best is None or self._better(rule, best):
                best = rule
                best_key = key
        if best is None:
            return {"index": index, "input": raw_query, "status": "no_match", "match": None}
        return {
            "index": index,
            "input": raw_query,
            "status": "matched",
            "rule_id": best["id_value"],
            "prefix_length": best["length"],
            "rule_version": best["version"],
        }

    def query_batch(self, raw_queries: Any) -> list[dict[str, Any]]:
        if not isinstance(raw_queries, list):
            raw_queries = []
        return [self.query(item, index) for index, item in enumerate(raw_queries)]

    def response(self, raw_queries: Any, rule_errors: list[dict[str, Any]]) -> dict[str, Any]:
        results = self.query_batch(raw_queries)
        matched = sum(1 for result in results if result.get("status") == "matched")
        errors = list(rule_errors)
        for result in results:
            if result.get("status") == "error":
                errors.append(result["error"])
        return {
            "ok": True,
            "schema": "cidr-batch/v1",
            "store_version": self.version,
            "valid_rule_count": len(self.rules),
            "query_count": len(results),
            "matched_count": matched,
            "rule_errors": rule_errors,
            "errors": errors,
            "results": results,
        }

    @staticmethod
    def _better(left: dict[str, Any], right: dict[str, Any]) -> bool:
        if left["length"] != right["length"]:
            return left["length"] > right["length"]
        if left["version"] != right["version"]:
            return left["version"] > right["version"]
        return left["sequence"] > right["sequence"]

    @staticmethod
    def _diagnostic(index: int, rule_id: str, input_value: Any, code: str,
                    message: str, kind: str = "rule") -> dict[str, Any]:
        result: dict[str, Any] = {"kind": kind, "index": index}
        if rule_id:
            result["rule_id"] = rule_id
        if isinstance(input_value, str) and input_value:
            result["input"] = input_value
        result["code"] = code
        result["message"] = message
        return result


def reference_batch(payload: dict[str, Any]) -> dict[str, Any]:
    store = ReferenceStore()
    errors: list[dict[str, Any]] = []
    if "rules" in payload or "rule_set" in payload:
        raw_rules = payload.get("rules", payload.get("rule_set", []))
        errors.extend(store.replace_rules(raw_rules))
    if "updates" in payload or "operations" in payload:
        raw_updates = payload.get("updates", payload.get("operations", []))
        errors.extend(store.apply_updates(raw_updates))
    return store.response(payload.get("queries", payload.get("query", [])), errors)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: cidr_reference.py request.json", file=sys.stderr)
        return 64
    with open(argv[1], "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    print(json.dumps(reference_batch(payload), ensure_ascii=False, indent=2, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
