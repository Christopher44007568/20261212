"""Core reconciliation and paired binary statistics.

The input is a stream of side observations.  Each observation identifies a
stable user and one of the two measurement sides (``A``/before or
``B``/after), together with a binary result.  Shard order and arrival order
do not affect the report because every state entry is keyed by the stable
identity and merged by side.

Exact duplicate observations for the same identity and side are idempotent.
Different binary values for the same identity and side are a conflict and
exclude that identity from the valid denominator.  A missing side is never
filled and a discordant complete pair is retained.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Hashable, Iterable, Mapping, Optional, Sequence

from .interval import interval_for_report

SCHEMA_VERSION = "paired-binary-audit/1"

SIDE_A = 0
SIDE_B = 1

IDENTITY_KEYS = (
    "identity",
    "id",
    "uid",
    "user_id",
    "userid",
    "user",
    "pair_id",
    "sample_id",
    "subject_id",
    "key",
)

SIDE_KEYS = (
    "side",
    "phase",
    "wave",
    "round",
    "occasion",
    "timepoint",
    "measurement_side",
    "pair_side",
)

VALUE_KEYS = (
    "value",
    "result",
    "binary_value",
    "outcome",
    "response",
    "score",
    "label",
    "answer",
    "status",
    "y",
    "v",
)

A_VALUE_KEYS = (
    "a",
    "x",
    "before",
    "pre",
    "pre_value",
    "first",
    "first_value",
    "first_result",
    "left",
    "left_value",
    "baseline",
    "baseline_value",
    "t0",
    "old",
    "old_value",
    "reference",
    "reference_value",
    "method_a",
    "method_a_value",
    "result_a",
    "value_a",
    "outcome_a",
    "response_a",
    "score_a",
)

B_VALUE_KEYS = (
    "b",
    "y",
    "after",
    "post",
    "post_value",
    "second",
    "second_value",
    "second_result",
    "right",
    "right_value",
    "followup",
    "followup_value",
    "t1",
    "new",
    "new_value",
    "test",
    "test_value",
    "method_b",
    "method_b_value",
    "result_b",
    "value_b",
    "outcome_b",
    "response_b",
    "score_b",
)

SIDE_A_ALIASES = {
    "a", "0", "before", "pre", "pretest", "first", "first_result", "left",
    "baseline", "t0", "old", "reference", "ref", "method_a", "side_a",
    "initial", "earlier",
}

SIDE_B_ALIASES = {
    "b", "1", "after", "post", "posttest", "second", "second_result",
    "right", "followup", "follow_up", "t1", "new", "test", "method_b",
    "side_b", "later", "final",
}

TRUE_TOKENS = {
    "1", "true", "t", "yes", "y", "pass", "passed", "passing", "positive",
    "pos", "hit", "hits", "success", "succeeded", "successful", "ok",
    "correct", "checked", "present",
}

FALSE_TOKENS = {
    "0", "false", "f", "no", "n", "fail", "failed", "failing", "failure",
    "negative", "neg", "miss", "missed", "incorrect", "absent", "rejected",
}


class RecordNormalizationError(ValueError):
    """Raised when a record cannot be interpreted as a binary side event."""

    def __init__(self, message: str, *, identity: Any = None, record: Any = None):
        super().__init__(message)
        self.identity = identity
        self.record = record


def normalize_identity(value: Any) -> Hashable:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        raise RecordNormalizationError("identity is empty")
    if isinstance(value, str):
        return value.strip()
    return value


def normalize_side(value: Any) -> int:
    if isinstance(value, bool):
        # Boolean is not a conventional side encoding in this contract.
        raise RecordNormalizationError(f"unsupported side: {value!r}")
    if isinstance(value, int):
        if value == SIDE_A:
            return SIDE_A
        if value == SIDE_B:
            return SIDE_B
        raise RecordNormalizationError(f"side code must be 0 or 1: {value!r}")
    if isinstance(value, float) and value.is_integer():
        return normalize_side(int(value))
    if isinstance(value, str):
        token = value.strip().lower().replace("-", "_").replace(" ", "_")
        if token in SIDE_A_ALIASES:
            return SIDE_A
        if token in SIDE_B_ALIASES:
            return SIDE_B
    raise RecordNormalizationError(f"unknown side: {value!r}")


def normalize_binary_value(value: Any) -> Optional[int]:
    """Return 0/1 for canonical binary values, or None for an empty value."""
    if value is None:
        return None
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, int):
        if value in (0, 1):
            return value
        raise RecordNormalizationError(f"binary value must be 0 or 1: {value!r}")
    if isinstance(value, float):
        if math_is_integer(value) and int(value) in (0, 1):
            return int(value)
        raise RecordNormalizationError(f"binary value must be 0 or 1: {value!r}")
    if isinstance(value, str):
        token = value.strip().lower()
        if token in TRUE_TOKENS:
            return 1
        if token in FALSE_TOKENS:
            return 0
        try:
            number = float(token)
        except ValueError as exc:
            raise RecordNormalizationError(f"unknown binary value: {value!r}") from exc
        if number.is_integer() and int(number) in (0, 1):
            return int(number)
        raise RecordNormalizationError(f"binary value must be 0 or 1: {value!r}")
    raise RecordNormalizationError(f"unsupported binary value type: {type(value)!r}")


def math_is_integer(value: float) -> bool:
    return value == int(value) and abs(value) < 2**53


def _first_mapping_key(record: Mapping[str, Any], keys: Sequence[str]) -> Optional[str]:
    for key in keys:
        if key in record:
            return key
    lowered = {str(key).strip().lower(): key for key in record.keys()}
    for key in keys:
        actual = lowered.get(key.lower())
        if actual is not None:
            return actual
    return None


def extract_long_event(record: Any) -> tuple[Hashable, int, Optional[int]]:
    """Extract a canonical long-form event from a mapping or 3-tuple."""
    if isinstance(record, Mapping):
        identity_key = _first_mapping_key(record, IDENTITY_KEYS)
        if identity_key is None:
            raise RecordNormalizationError("record has no identity field", record=record)
        identity = normalize_identity(record[identity_key])

        side_key = _first_mapping_key(record, SIDE_KEYS)
        value_key = _first_mapping_key(record, VALUE_KEYS)
        if side_key is not None and value_key is not None:
            side = normalize_side(record[side_key])
            value = normalize_binary_value(record[value_key])
            return identity, side, value

        a_key = _first_mapping_key(record, A_VALUE_KEYS)
        b_key = _first_mapping_key(record, B_VALUE_KEYS)
        if a_key is not None and b_key is not None:
            # A wide record is expanded into two canonical side events by
            # the caller through extract_wide_pair.
            raise _WideRecord(identity, record[a_key], record[b_key])

        if side_key is not None:
            raise RecordNormalizationError("side record has no value field", identity=identity, record=record)
        raise RecordNormalizationError("record has no side/value or A/B pair fields", identity=identity, record=record)

    if isinstance(record, tuple) and len(record) == 3:
        identity, side, value = record
        # Canonical event tuples use (id, side_code, binary_value).  Wide
        # pair tuples are handled by analyze_pairs and are not passed here.
        return normalize_identity(identity), normalize_side(side), normalize_binary_value(value)

    raise RecordNormalizationError(f"unsupported record type: {type(record)!r}", record=record)


class _WideRecord(Exception):
    def __init__(self, identity: Hashable, a_value: Any, b_value: Any) -> None:
        super().__init__("wide record")
        self.identity = identity
        self.a_value = a_value
        self.b_value = b_value


def extract_wide_pair(record: Any) -> tuple[Hashable, Optional[int], Optional[int]]:
    if isinstance(record, Mapping):
        identity_key = _first_mapping_key(record, IDENTITY_KEYS)
        if identity_key is None:
            raise RecordNormalizationError("wide record has no identity field", record=record)
        identity = normalize_identity(record[identity_key])
        a_key = _first_mapping_key(record, A_VALUE_KEYS)
        b_key = _first_mapping_key(record, B_VALUE_KEYS)
        if a_key is None or b_key is None:
            raise RecordNormalizationError("wide record requires A and B values", identity=identity, record=record)
        return identity, normalize_binary_value(record[a_key]), normalize_binary_value(record[b_key])
    if isinstance(record, tuple) and len(record) == 3:
        identity, a_value, b_value = record
        return normalize_identity(identity), normalize_binary_value(a_value), normalize_binary_value(b_value)
    raise RecordNormalizationError(f"unsupported wide record: {type(record)!r}", record=record)


def identity_sort_key(identity: Hashable) -> tuple[int, str]:
    # Stable across shard order.  Strings use Unicode code-point order;
    # mixed numeric/string identities place numbers first deterministically.
    return (0 if isinstance(identity, (int, float)) and not isinstance(identity, bool) else 1, str(identity))


class PairBinaryAuditor:
    """Order-independent identity/side reconciliation state."""

    def __init__(self, confidence: float = 0.95) -> None:
        self.confidence = confidence
        # state: [mask_A, count_A, mask_B, count_B, empty_value_records]
        self._states: dict[Hashable, list[int]] = {}
        self.input_event_count = 0
        self.invalid_event_count = 0

    def add_long_event(
        self,
        identity: Hashable,
        side: int,
        value: Optional[int],
        *,
        raw_input: bool = False,
    ) -> None:
        """Add one canonical side observation.

        ``raw_input`` is used by record ingestion when the event was parsed
        from an input row.  The count itself is always one event.
        """
        identity = normalize_identity(identity)
        side = normalize_side(side)
        if value is not None:
            value = normalize_binary_value(value)

        state = self._states.get(identity)
        if state is None:
            state = [0, 0, 0, 0, 0]
            self._states[identity] = state

        self.input_event_count += 1
        if value is None:
            state[4] += 1
            return

        mask_index = side * 2
        count_index = mask_index + 1
        state[mask_index] |= 1 << value
        state[count_index] += 1

    def add_pair(self, identity: Hashable, a_value: Any, b_value: Any) -> None:
        """Add one complete ``(A, B)`` pair submission."""
        a = normalize_binary_value(a_value)
        b = normalize_binary_value(b_value)
        self.add_long_event(identity, SIDE_A, a)
        self.add_long_event(identity, SIDE_B, b)

    def add_record(self, record: Any) -> None:
        """Add a mapping, long tuple, or wide pair record."""
        try:
            identity, side, value = extract_long_event(record)
        except _WideRecord as wide:
            self.add_pair(wide.identity, wide.a_value, wide.b_value)
            return
        self.add_long_event(identity, side, value)

    def add_shard(self, records: Iterable[Any]) -> None:
        for record in records:
            self.add_record(record)

    def merge(self, other: "PairBinaryAuditor") -> None:
        """Merge another shard auditor's identity state."""
        self.input_event_count += other.input_event_count
        self.invalid_event_count += other.invalid_event_count
        for identity, other_state in other._states.items():
            state = self._states.get(identity)
            if state is None:
                self._states[identity] = list(other_state)
                continue
            # Counters are additive; side-value masks are bit sets and must
            # be combined with OR so repeated/cross-shard values do not turn
            # bit 0 into the encoding for value 1.
            state[1] += other_state[1]
            state[3] += other_state[3]
            state[4] += other_state[4]
            # Masks are bit sets, so OR is the correct cross-shard merge.
            state[0] |= other_state[0]
            state[2] |= other_state[2]

    def tally(self) -> dict[str, Any]:
        valid = 0
        concordant = 0
        both_zero = 0
        both_one = 0
        up = 0
        down = 0
        one_sided_missing = 0
        conflicting_identities = 0
        anomalous_identities = 0
        duplicate_side_records = 0
        duplicate_identities = 0
        anomalies: list[dict[str, Any]] = []
        first_anomaly: Optional[dict[str, Any]] = None

        for identity in sorted(self._states, key=identity_sort_key):
            mask_a, count_a, mask_b, count_b, empty_count = self._states[identity]
            has_a = mask_a != 0
            has_b = mask_b != 0
            unique_a = mask_a in (1, 2)
            unique_b = mask_b in (1, 2)
            conflict_a = mask_a == 3
            conflict_b = mask_b == 3

            redundant_a = max(0, count_a - mask_a.bit_count()) if has_a else 0
            redundant_b = max(0, count_b - mask_b.bit_count()) if has_b else 0
            redundant = redundant_a + redundant_b
            duplicate_side_records += redundant
            if redundant > 0:
                duplicate_identities += 1

            is_valid = has_a and has_b and unique_a and unique_b
            if is_valid:
                a_value = 0 if mask_a == 1 else 1
                b_value = 0 if mask_b == 1 else 1
                valid += 1
                if a_value == b_value:
                    concordant += 1
                    if a_value == 0:
                        both_zero += 1
                    else:
                        both_one += 1
                elif a_value == 0 and b_value == 1:
                    up += 1
                else:
                    down += 1
                continue

            anomalous_identities += 1
            reasons: list[str] = []
            if conflict_a:
                reasons.append("conflicting_duplicate_A")
            if conflict_b:
                reasons.append("conflicting_duplicate_B")
            if conflict_a or conflict_b:
                conflicting_identities += 1
            if not has_a:
                reasons.append("missing_side_A")
            if not has_b:
                reasons.append("missing_side_B")
            if empty_count:
                reasons.append("empty_value")
            if not conflict_a and not conflict_b and ((has_a and not has_b) or (has_b and not has_a)):
                one_sided_missing += 1

            anomaly = {
                "identity": identity,
                "reasons": reasons,
                "observed": {
                    "A_mask": mask_a,
                    "A_record_count": count_a,
                    "B_mask": mask_b,
                    "B_record_count": count_b,
                    "empty_value_records": empty_count,
                },
            }
            anomalies.append(anomaly)
            if first_anomaly is None:
                first_anomaly = anomaly

        if valid == 0:
            if not self._states:
                status = "empty"
                direction = "empty"
                direction_sign = None
                direction_label = "空配对"
            else:
                status = "no_valid_pairs_with_anomalies"
                direction = "empty"
                direction_sign = None
                direction_label = "没有有效配对"
        elif up > down:
            status = "complete_with_anomalies" if anomalous_identities else "complete"
            direction = "positive"
            direction_sign = 1
            direction_label = "B 侧阳性结果多于 A 侧"
        elif down > up:
            status = "complete_with_anomalies" if anomalous_identities else "complete"
            direction = "negative"
            direction_sign = -1
            direction_label = "B 侧阳性结果少于 A 侧"
        elif up > 0:
            status = "complete_with_anomalies" if anomalous_identities else "complete"
            direction = "balanced"
            direction_sign = 0
            direction_label = "两个不一致方向数量相等"
        else:
            status = "complete_with_anomalies" if anomalous_identities else "complete"
            direction = "stable"
            direction_sign = 0
            direction_label = "全部有效配对两侧一致"

        counts = {
            "input_records": self.input_event_count,
            "identity_count": len(self._states),
            "valid_pairs": valid,
            "concordant_pairs": concordant,
            "discordant_pairs": up + down,
            "both_zero_pairs": both_zero,
            "both_one_pairs": both_one,
            "a0_b1_increase": up,
            "a1_b0_decrease": down,
            "one_sided_missing_identities": one_sided_missing,
            "conflicting_identities": conflicting_identities,
            "anomalous_identities": anomalous_identities,
            "duplicate_side_records": duplicate_side_records,
            "duplicate_identities": duplicate_identities,
        }
        return {
            "status": status,
            "direction": direction,
            "direction_sign": direction_sign,
            "direction_label": direction_label,
            "counts": counts,
            "first_anomaly": first_anomaly,
            "anomalies": anomalies,
            "state": {
                "identity_entries": len(self._states),
                "max_state_growth": "one entry per observed stable identity",
                "retained_raw_records": 0,
            },
        }

    def result(self, confidence: Optional[float] = None) -> dict[str, Any]:
        tally = self.tally()
        return build_report(tally, confidence or self.confidence)


def build_report(tally: Mapping[str, Any], confidence: float = 0.95) -> dict[str, Any]:
    counts = dict(tally["counts"])
    interval = interval_for_report(counts, confidence=confidence)
    first_anomaly = tally.get("first_anomaly")
    return {
        "schema_version": SCHEMA_VERSION,
        "status": tally["status"],
        "concordant_pairs": counts["concordant_pairs"],
        "discordant_pairs": counts["discordant_pairs"],
        "direction": tally["direction"],
        "direction_sign": tally["direction_sign"],
        "direction_label": tally["direction_label"],
        "interval": interval,
        "valid_pairs": counts["valid_pairs"],
        "first_anomaly_identity": first_anomaly["identity"] if first_anomaly else None,
        "first_anomaly": first_anomaly,
        "counts": counts,
        "anomalies": tally.get("anomalies", []),
        "state": tally.get("state", {}),
        "contract": {
            "pair_orientation": "A=before/first, B=after/second; delta=B-A",
            "binary_values": [0, 1],
            "missing_side_fill": False,
            "discordant_pair_handling": "retained",
            "duplicate_handling": "exact same identity/side/value is idempotent",
            "order_invariance": True,
            "confidence": confidence,
        },
    }


def analyze_long_events(
    events: Iterable[tuple[Hashable, int, Optional[int]]],
    confidence: float = 0.95,
    backend: str = "auto",
) -> dict[str, Any]:
    event_list = list(events)
    if backend in ("auto", "native"):
        try:
            from .native import native_tally_events

            tally = native_tally_events(event_list)
            return build_report(tally, confidence=confidence)
        except Exception:
            if backend == "native":
                raise
    auditor = PairBinaryAuditor(confidence=confidence)
    for event in event_list:
        identity, side, value = event
        auditor.add_long_event(identity, side, value)
    return auditor.result()


def analyze_pairs(
    pairs: Iterable[tuple[Hashable, Any, Any]],
    confidence: float = 0.95,
) -> dict[str, Any]:
    auditor = PairBinaryAuditor(confidence=confidence)
    for pair in pairs:
        auditor.add_pair(pair[0], pair[1], pair[2])
    return auditor.result()


def analyze_records(records: Iterable[Any], confidence: float = 0.95) -> dict[str, Any]:
    """Analyze mixed JSON-like records or canonical tuple streams."""
    auditor = PairBinaryAuditor(confidence=confidence)
    auditor.add_shard(records)
    return auditor.result()


def analyze_shards(shards: Iterable[Iterable[Any]], confidence: float = 0.95) -> dict[str, Any]:
    """Merge independently processed shards in any shard arrival order."""
    merged = PairBinaryAuditor(confidence=confidence)
    for shard in shards:
        shard_auditor = PairBinaryAuditor(confidence=confidence)
        shard_auditor.add_shard(shard)
        merged.merge(shard_auditor)
    return merged.result()
