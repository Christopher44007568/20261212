"""Frozen Decimal oracle for the C++ streaming audit.

The production scanner uses lexical decimal inspection and fixed integer
counter arrays.  This module independently implements the same contract with
80-digit Decimal arithmetic for expected Benford shares and chi-square tails.
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Any, Iterable, Mapping, Sequence

DEFAULT_POLICY: dict[str, Any] = {
    "mad_limit": 0.015,
    "digit_share_limit": 0.10,
    "chi_square_alpha": 0.05,
    "chi_square_test": True,
    "tiny_sample_limit": 30,
}

_DIGITS = range(1, 10)


def leading_digit_text(value: Any) -> tuple[bool, int, str]:
    """Return ``(valid, digit, error)`` using lexical decimal scanning."""
    if value is None:
        return False, 0, "missing_amount"
    if isinstance(value, bool):
        return False, 0, "invalid_decimal_syntax"
    if isinstance(value, int):
        text = str(value)
    elif isinstance(value, float):
        text = repr(value)
    elif isinstance(value, Decimal):
        text = format(value, "f")
    else:
        text = str(value).strip()

    if not text:
        return False, 0, "missing_amount"

    i = 0
    end = len(text)
    if text[i] in "+-":
        i += 1

    mantissa_digit = False
    first_significant = 0
    while i < end and "0" <= text[i] <= "9":
        mantissa_digit = True
        if first_significant == 0 and text[i] != "0":
            first_significant = ord(text[i]) - ord("0")
        i += 1

    if i < end and text[i] == ".":
        i += 1
        while i < end and "0" <= text[i] <= "9":
            mantissa_digit = True
            if first_significant == 0 and text[i] != "0":
                first_significant = ord(text[i]) - ord("0")
            i += 1

    if not mantissa_digit:
        return False, 0, "invalid_decimal_syntax"

    if i < end and text[i] in "eE":
        i += 1
        if i < end and text[i] in "+-":
            i += 1
        exponent_begin = i
        while i < end and "0" <= text[i] <= "9":
            i += 1
        if i == exponent_begin:
            return False, 0, "invalid_exponent"

    if i != end:
        return False, 0, "invalid_decimal_syntax"
    if first_significant == 0:
        return False, 0, "zero_amount_without_leading_digit"
    return True, first_significant, ""


def benford_share(digit: int) -> Decimal:
    with localcontext() as context:
        context.prec = 80
        return ((Decimal(digit + 1) / Decimal(digit)).ln() /
                Decimal(10).ln())


def chi_square_survival_df8(statistic: Decimal | float) -> Decimal:
    """Upper tail for chi-square with eight degrees of freedom."""
    x = Decimal(statistic)
    if x <= 0:
        return Decimal(1)
    with localcontext() as context:
        context.prec = 80
        y = x / Decimal(2)
        term = (-y).exp()
        total = term
        for j in range(1, 4):
            term *= y / Decimal(j)
            total += term
        return max(Decimal(0), min(Decimal(1), total))


def _format_threshold(value: float) -> str:
    return format(value, ".12g")


def _mark(position: int, line: int, source: str,
          record_id: str, segment_id: str = "") -> dict[str, Any]:
    return {
        "position": position,
        "line": line,
        "source": source,
        "record_id": record_id,
        "segment_id": segment_id,
    }


def _earlier(candidate: Mapping[str, Any], current: Mapping[str, Any] | None) -> bool:
    if current is None:
        return True
    key = lambda mark: (  # noqa: E731 - local comparison key
        mark["position"], mark["line"], mark["source"], mark["record_id"]
    )
    return key(candidate) < key(current)


def _update_mark(target: dict[str, Any] | None, candidate: dict[str, Any]) -> dict[str, Any]:
    if target is None or _earlier(candidate, target):
        return dict(candidate)
    return target


class AuditReferenceAccumulator:
    """Streaming oracle with the same merge semantics as the C++ accumulator."""

    def __init__(self, policy: Mapping[str, Any] | None = None,
                 default_segment: str = "__UNSEGMENTED__") -> None:
        self.policy = dict(DEFAULT_POLICY)
        if policy:
            self.policy.update(policy)
        self.default_segment = default_segment
        self.record_count = 0
        self.valid_sample_count = 0
        self.invalid_record_count = 0
        self.totals = [0] * 10
        self.global_first_digit: list[dict[str, Any] | None] = [None] * 10
        self.global_first_invalid: dict[str, Any] | None = None
        self.segments: dict[str, dict[str, Any]] = {}

    def add_record(self, record: Mapping[str, Any] | Sequence[Any],
                   ordinal: int | None = None) -> None:
        if isinstance(record, Mapping):
            segment = str(record.get("segment_id") or
                          record.get("segment") or
                          record.get("group_id") or self.default_segment)
            amount = record.get("amount", record.get("value", record.get("total")))
            record_id = str(record.get("record_id") or record.get("id") or "")
            source = str(record.get("source") or "reference")
            line = int(record.get("line") or (ordinal + 1 if ordinal is not None else 1))
            explicit_position = record.get("position", record.get("seq"))
            position = int(explicit_position) if explicit_position is not None else (
                ordinal if ordinal is not None else self.record_count
            )
        else:
            if len(record) == 2:
                segment_value, amount = record
                record_id, source, line = "", "reference", self.record_count + 1
            else:
                record_id, segment_value, amount = record[:3]
                source, line = "reference", self.record_count + 1
            segment = str(segment_value or self.default_segment)
            position = ordinal if ordinal is not None else self.record_count

        self.record_count += 1
        state = self.segments.setdefault(segment, {
            "id": segment,
            "record_count": 0,
            "valid_count": 0,
            "invalid_count": 0,
            "counts": [0] * 10,
            "first_digit": [None] * 10,
            "first_invalid": None,
            "first_record": None,
        })
        state["record_count"] += 1
        candidate = _mark(position, line, source, record_id, segment)
        state["first_record"] = _update_mark(state["first_record"], candidate)

        valid, digit, error = leading_digit_text(amount)
        if not valid:
            self.invalid_record_count += 1
            state["invalid_count"] += 1
            invalid_mark = dict(candidate)
            invalid_mark["reason"] = error
            state["first_invalid"] = _update_mark(state["first_invalid"], invalid_mark)
            self.global_first_invalid = _update_mark(
                self.global_first_invalid, invalid_mark
            )
            return

        self.valid_sample_count += 1
        state["valid_count"] += 1
        self.totals[digit] += 1
        state["counts"][digit] += 1
        digit_mark = dict(candidate)
        self.global_first_digit[digit] = _update_mark(
            self.global_first_digit[digit], digit_mark
        )
        state["first_digit"][digit] = _update_mark(
            state["first_digit"][digit], digit_mark
        )

    def merge_from(self, other: "AuditReferenceAccumulator") -> None:
        self.policy = dict(other.policy)
        self.record_count += other.record_count
        self.valid_sample_count += other.valid_sample_count
        self.invalid_record_count += other.invalid_record_count
        for digit in range(1, 10):
            self.totals[digit] += other.totals[digit]
            self.global_first_digit[digit] = _update_mark(
                self.global_first_digit[digit], other.global_first_digit[digit]
            ) if other.global_first_digit[digit] else self.global_first_digit[digit]
        self.global_first_invalid = _update_mark(
            self.global_first_invalid, other.global_first_invalid
        ) if other.global_first_invalid else self.global_first_invalid

        for segment_id, other_state in other.segments.items():
            target = self.segments.setdefault(segment_id, {
                "id": segment_id,
                "record_count": 0,
                "valid_count": 0,
                "invalid_count": 0,
                "counts": [0] * 10,
                "first_digit": [None] * 10,
                "first_invalid": None,
                "first_record": None,
            })
            target["record_count"] += other_state["record_count"]
            target["valid_count"] += other_state["valid_count"]
            target["invalid_count"] += other_state["invalid_count"]
            for digit in range(1, 10):
                target["counts"][digit] += other_state["counts"][digit]
                if other_state["first_digit"][digit]:
                    target["first_digit"][digit] = _update_mark(
                        target["first_digit"][digit],
                        other_state["first_digit"][digit],
                    )
            if other_state["first_invalid"]:
                target["first_invalid"] = _update_mark(
                    target["first_invalid"], other_state["first_invalid"]
                )
            if other_state["first_record"]:
                target["first_record"] = _update_mark(
                    target["first_record"], other_state["first_record"]
                )

    def finish(self) -> dict[str, Any]:
        overall_state = {
            "id": "__OVERALL__",
            "record_count": self.record_count,
            "valid_count": self.valid_sample_count,
            "invalid_count": self.invalid_record_count,
            "counts": self.totals,
            "first_digit": self.global_first_digit,
            "first_invalid": self.global_first_invalid,
            "first_record": next(
                (mark for mark in self.global_first_digit if mark is not None),
                None,
            ),
        }
        overall = self._evaluate(overall_state, overall=True)
        segments = [
            self._evaluate(state, overall=False)
            for state in sorted(self.segments.values(), key=lambda s: s["id"])
        ]
        suspicious = [s for s in segments if s["suspicious"]]
        suspicious.sort(key=lambda s: (
            -s["severity_score"], -s["chi_square"], s["segment_id"]
        ))

        first_distribution = None
        for segment in suspicious:
            candidate = segment["first_anomaly"]
            if candidate is not None and _earlier(candidate, first_distribution):
                first_distribution = candidate

        first_invalid = self._location_from_mark(
            self.global_first_invalid,
            self.global_first_invalid["segment_id"] if self.global_first_invalid else self.default_segment,
            0,
            "invalid_record",
            "invalid_or_unparseable_amount",
        )
        first_anomaly = first_invalid
        if first_distribution is not None and _earlier(first_distribution, first_anomaly):
            first_anomaly = first_distribution

        return {
            "schema": "leading-digit-audit/1.0",
            "policy": dict(self.policy),
            "record_count": self.record_count,
            "valid_sample_count": self.valid_sample_count,
            "invalid_record_count": self.invalid_record_count,
            "segment_count": len(self.segments),
            "retained_record_count": 0,
            "digit_counts": {str(d): self.totals[d] for d in _DIGITS},
            "overall": overall,
            "digits": overall["digits"],
            "segments": segments,
            "suspicious_segments": suspicious,
            "first_anomaly": first_anomaly,
            "first_distribution_anomaly": first_distribution,
            "first_invalid": first_invalid,
        }

    def _evaluate(self, state: Mapping[str, Any], *, overall: bool) -> dict[str, Any]:
        policy = self.policy
        n = state["valid_count"]
        digits: list[dict[str, Any]] = []
        mad_sum = Decimal(0)
        chi = Decimal(0)
        max_abs = Decimal(0)
        max_digit = 1

        for digit in _DIGITS:
            count = state["counts"][digit]
            expected_share = benford_share(digit)
            expected_count = Decimal(n) * expected_share
            count_deviation = Decimal(count) - expected_count
            observed_share = Decimal(count) / Decimal(n) if n else Decimal(0)
            share_deviation = observed_share - expected_share
            abs_share = abs(share_deviation)
            variance = expected_count * (Decimal(1) - expected_share)
            z = count_deviation / variance.sqrt() if variance > 0 else Decimal(0)
            mad_sum += abs_share
            if expected_count > 0:
                chi += count_deviation * count_deviation / expected_count
            if abs_share > max_abs:
                max_abs = abs_share
                max_digit = digit
            digits.append({
                "digit": digit,
                "count": count,
                "expected_count": float(expected_count),
                "count_deviation": float(count_deviation),
                "observed_share": float(observed_share),
                "expected_share": float(expected_share),
                "share_deviation": float(share_deviation),
                "absolute_share_deviation": float(abs_share),
                "standardized_residual": float(z),
            })

        mad = float(mad_sum / Decimal(9)) if n else 0.0
        p_value = float(chi_square_survival_df8(chi))
        if n == 0:
            sample_status = "empty"
        elif n < int(policy["tiny_sample_limit"]):
            sample_status = "tiny"
        else:
            sample_status = "adequate"

        rules: list[str] = []
        mad_limit = Decimal(policy["mad_limit"])
        digit_limit = Decimal(policy["digit_share_limit"])
        alpha = Decimal(policy["chi_square_alpha"])
        if n:
            if Decimal(mad) > mad_limit:
                rules.append("mad_gt_" + _format_threshold(float(policy["mad_limit"])))
            if max_abs >= digit_limit:
                rules.append(
                    "max_digit_share_deviation_ge_" +
                    _format_threshold(float(policy["digit_share_limit"]))
                )
            if policy["chi_square_test"] and Decimal(p_value) < alpha:
                rules.append(
                    "chi_square_p_lt_" +
                    _format_threshold(float(policy["chi_square_alpha"]))
                )

        suspicious = bool(rules) and not overall
        first_anomaly = None
        if suspicious:
            anomaly_digits = [
                item["digit"] for item in digits
                if Decimal(item["absolute_share_deviation"]) >= digit_limit
            ]
            if not anomaly_digits:
                anomaly_digits = [max_digit]
            earliest = None
            earliest_digit = max_digit
            for digit in anomaly_digits:
                mark = state["first_digit"][digit]
                if mark is not None and _earlier(mark, earliest):
                    earliest = mark
                    earliest_digit = digit
            if earliest is not None:
                first_anomaly = self._location_from_mark(
                    earliest, state["id"], earliest_digit,
                    "leading_digit_deviation", "|".join(rules)
                )
            elif state["first_record"] is not None:
                first_anomaly = self._location_from_mark(
                    state["first_record"], state["id"], max_digit,
                    "leading_digit_deviation", "|".join(rules)
                )

        return {
            "segment_id": state["id"],
            "record_count": state["record_count"],
            "valid_sample_count": n,
            "invalid_record_count": state["invalid_count"],
            "digit_counts": list(state["counts"][1:]),
            "digits": digits,
            "mad": mad,
            "max_abs_share_deviation": float(max_abs),
            "max_share_deviation_digit": max_digit,
            "chi_square": float(chi),
            "chi_square_p_value": p_value,
            "sample_status": sample_status,
            "suspicious": suspicious,
            "severity_score": float(max_abs),
            "triggered_rules": rules,
            "first_anomaly": first_anomaly,
            "first_invalid": self._location_from_mark(
                state["first_invalid"], state["id"], 0,
                "invalid_record", "invalid_or_unparseable_amount"
            ),
            "first_record": self._location_from_mark(
                state["first_record"], state["id"], 0, "record", ""
            ),
        }

    @staticmethod
    def _location_from_mark(mark: Mapping[str, Any] | None, segment_id: str,
                            digit: int, kind: str, reason: str) -> dict[str, Any] | None:
        if mark is None:
            return None
        return {
            "kind": kind,
            "position": mark["position"],
            "line": mark["line"],
            "source": mark["source"],
            "record_id": mark["record_id"],
            "segment_id": segment_id,
            "digit": digit,
            "reason": reason,
        }


def audit_records(records: Iterable[Mapping[str, Any] | Sequence[Any]],
                  policy: Mapping[str, Any] | None = None,
                  default_segment: str = "__UNSEGMENTED__") -> dict[str, Any]:
    """Audit an in-memory iterable of record dictionaries or tuples."""
    accumulator = AuditReferenceAccumulator(policy, default_segment)
    for ordinal, record in enumerate(records):
        accumulator.add_record(record, ordinal=ordinal)
    return accumulator.finish()
