"""ctypes binding for the optional C++ identity kernel."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any, Iterable, Optional

LIBRARY_PATH = Path(__file__).resolve().parent / "native" / "libpb_core.so"


class _PbRecord(ctypes.Structure):
    _fields_ = [
        ("identity", ctypes.c_char_p),
        ("side", ctypes.c_int32),
        ("value", ctypes.c_int32),
    ]


class _PbTally(ctypes.Structure):
    _fields_ = [
        ("input_records", ctypes.c_int64),
        ("identity_count", ctypes.c_int64),
        ("valid_pairs", ctypes.c_int64),
        ("concordant_pairs", ctypes.c_int64),
        ("both_zero_pairs", ctypes.c_int64),
        ("both_one_pairs", ctypes.c_int64),
        ("a0_b1_increase", ctypes.c_int64),
        ("a1_b0_decrease", ctypes.c_int64),
        ("one_sided_missing_identities", ctypes.c_int64),
        ("conflicting_identities", ctypes.c_int64),
        ("anomalous_identities", ctypes.c_int64),
        ("duplicate_side_records", ctypes.c_int64),
        ("duplicate_identities", ctypes.c_int64),
        ("direction", ctypes.c_int),
        ("direction_kind", ctypes.c_int),
        ("first_anomaly_identity", ctypes.c_char_p),
        ("first_anomaly_reason", ctypes.c_char_p),
    ]


_library: Optional[ctypes.CDLL] = None


def native_available() -> bool:
    return LIBRARY_PATH.exists()


def _load_library() -> ctypes.CDLL:
    global _library
    if _library is None:
        library = ctypes.CDLL(str(LIBRARY_PATH))
        library.pb_tally_records.argtypes = [
            ctypes.POINTER(_PbRecord),
            ctypes.c_size_t,
            ctypes.POINTER(_PbTally),
        ]
        library.pb_tally_records.restype = ctypes.c_int
        library.pb_free_tally.argtypes = [ctypes.POINTER(_PbTally)]
        library.pb_free_tally.restype = None
        _library = library
    return _library


def _direction_from_native(tally: _PbTally) -> tuple[str, Optional[int], str, str]:
    if tally.valid_pairs == 0:
        if tally.identity_count == 0:
            return "empty", None, "empty", "空配对"
        return "empty", None, "no_valid_pairs_with_anomalies", "没有有效配对"
    if tally.direction == 1:
        return "positive", 1, "complete", "B 侧阳性结果多于 A 侧"
    if tally.direction == -1:
        return "negative", -1, "complete", "B 侧阳性结果少于 A 侧"
    if tally.direction_kind == 2:
        return "balanced", 0, "complete", "两个不一致方向数量相等"
    return "stable", 0, "complete", "全部有效配对两侧一致"


def native_tally_events(events: Iterable[tuple[Any, int, int]]) -> dict[str, Any]:
    """Tally canonical long events with the C++ kernel.

    The input is materialized so ctypes can own the record array for the
    duration of the call.  Identity byte strings are retained until the
    native call returns.
    """
    library = _load_library()
    event_list = list(events)
    count = len(event_list)
    identity_bytes: list[bytes] = []
    records = (_PbRecord * count)()

    for index, (identity, side, value) in enumerate(event_list):
        identity_bytes.append(str(identity).encode("utf-8"))
        records[index].identity = identity_bytes[-1]
        records[index].side = int(side)
        records[index].value = int(value)

    native_tally = _PbTally()
    result = library.pb_tally_records(records, count, ctypes.byref(native_tally))
    if result != 0:
        raise RuntimeError(f"pb_tally_records failed with code {result}")

    try:
        first_identity = None
        first_reasons: list[str] = []
        if native_tally.first_anomaly_identity:
            first_identity = native_tally.first_anomaly_identity.decode("utf-8")
        if native_tally.first_anomaly_reason:
            reason_text = native_tally.first_anomaly_reason.decode("utf-8")
            first_reasons = [part for part in reason_text.split(";") if part]

        direction, sign, status_base, label = _direction_from_native(native_tally)
        has_anomalies = native_tally.anomalous_identities > 0
        status = f"{status_base}_with_anomalies" if has_anomalies and status_base == "complete" else status_base
        if native_tally.valid_pairs == 0 and has_anomalies:
            status = "no_valid_pairs_with_anomalies"

        counts = {
            "input_records": int(native_tally.input_records),
            "identity_count": int(native_tally.identity_count),
            "valid_pairs": int(native_tally.valid_pairs),
            "concordant_pairs": int(native_tally.concordant_pairs),
            "discordant_pairs": int(native_tally.a0_b1_increase + native_tally.a1_b0_decrease),
            "both_zero_pairs": int(native_tally.both_zero_pairs),
            "both_one_pairs": int(native_tally.both_one_pairs),
            "a0_b1_increase": int(native_tally.a0_b1_increase),
            "a1_b0_decrease": int(native_tally.a1_b0_decrease),
            "one_sided_missing_identities": int(native_tally.one_sided_missing_identities),
            "conflicting_identities": int(native_tally.conflicting_identities),
            "anomalous_identities": int(native_tally.anomalous_identities),
            "duplicate_side_records": int(native_tally.duplicate_side_records),
            "duplicate_identities": int(native_tally.duplicate_identities),
        }
        first_anomaly = (
            {"identity": first_identity, "reasons": first_reasons}
            if first_identity is not None
            else None
        )
        return {
            "status": status,
            "direction": direction,
            "direction_sign": sign,
            "direction_label": label,
            "counts": counts,
            "first_anomaly": first_anomaly,
            "anomalies": [first_anomaly] if first_anomaly else [],
            "state": {
                "identity_entries": counts["identity_count"],
                "max_state_growth": "one entry per observed stable identity",
                "retained_raw_records": 0,
                "backend": "cpp",
            },
        }
    finally:
        library.pb_free_tally(ctypes.byref(native_tally))
