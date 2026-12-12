"""Identity normalization and deterministic pair-identity checksums."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from .errors import IdentityConflictError
from .model import ComparablePair, Record


UINT64_MASK = (1 << 64) - 1
# The same golden-ratio seed used by splitmix-style 64-bit accumulators.
CHECKSUM_SEED = 0x9E3779B97F4A7C15
FNV_PRIME_64 = 1099511628211


def identity_sort_key(identity: Any) -> tuple[str, Any]:
    """Return a total, JSON-like ordering key for record identities."""

    if identity is None:
        return ("0-none", 0)
    if isinstance(identity, bool):
        return ("1-bool", int(identity))
    if isinstance(identity, int):
        return ("2-int", identity)
    if isinstance(identity, float):
        return ("3-float", identity)
    if isinstance(identity, str):
        return ("4-str", identity)
    try:
        return ("5-json", json.dumps(identity, sort_keys=True, ensure_ascii=False, default=str))
    except (TypeError, ValueError):
        return ("6-repr", repr(identity))


def canonical_identity_text(identity: Any) -> str:
    """Serialize an identity for stable hashing and JSON output."""

    if isinstance(identity, str):
        return identity
    if identity is None:
        return ""
    if isinstance(identity, (int, float, bool)):
        return str(identity)
    return json.dumps(identity, sort_keys=True, ensure_ascii=False, default=str)


@dataclass
class IdentityLedger:
    """Canonical unique samples after duplicate and conflict handling."""

    unique_records: list[Record]
    raw_record_count: int
    exact_duplicate_record_count: int = 0
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    quarantined_identities: list[Any] = field(default_factory=list)
    policy: str = "error"

    @property
    def effective_sample_count(self) -> int:
        return len(self.unique_records)


def _outcome_signature(record: Record) -> tuple[float, bool, float]:
    return (float(record.time), bool(record.event), float(record.score))


def normalize_identities(
    records: Iterable[Record],
    on_conflict: str = "error",
) -> IdentityLedger:
    """Collapse exact repeated identities and apply conflict policy.

    Exact duplicates are one effective sample. Conflicting records for the same
    identity are never silently averaged or counted twice.
    """

    if on_conflict not in {"error", "first", "last", "quarantine"}:
        raise ValueError(f"Unsupported identity conflict policy: {on_conflict}")

    raw_records = list(records)
    groups: dict[tuple[str, Any], list[Record]] = {}
    missing_counter = 0

    for record in raw_records:
        if record.identity is None:
            key = ("__missing_identity__", missing_counter)
            missing_counter += 1
        else:
            key = identity_sort_key(record.identity)
        groups.setdefault(key, []).append(record)

    unique_records: list[Record] = []
    conflicts: list[dict[str, Any]] = []
    quarantined: list[Any] = []
    exact_duplicates = 0

    for key in sorted(groups, key=lambda item: item):
        group = groups[key]
        signatures = {_outcome_signature(record) for record in group}

        if len(signatures) == 1:
            unique_records.append(group[0])
            exact_duplicates += len(group) - 1
            continue

        identity = group[0].identity
        conflict_info = {
            "identity": identity,
            "raw_record_count": len(group),
            "variants": [
                {
                    "time": record.time,
                    "event": record.event,
                    "score": record.score,
                    "source": record.source,
                    "row_index": record.row_index,
                }
                for record in group
            ],
        }
        conflicts.append(conflict_info)

        if on_conflict == "error":
            details = "; ".join(
                f"time={item['time']}, event={item['event']}, score={item['score']}"
                for item in conflict_info["variants"]
            )
            raise IdentityConflictError(
                f"Conflicting records for identity {identity!r}: {details}"
            )
        if on_conflict == "first":
            unique_records.append(group[0])
        elif on_conflict == "last":
            unique_records.append(group[-1])
        else:  # quarantine
            quarantined.append(identity)

    unique_records.sort(
        key=lambda record: (float(record.time), identity_sort_key(record.identity))
    )

    return IdentityLedger(
        unique_records=unique_records,
        raw_record_count=len(raw_records),
        exact_duplicate_record_count=exact_duplicates,
        conflicts=conflicts,
        quarantined_identities=quarantined,
        policy=on_conflict,
    )


def _fnv1a64_update(checksum: int, data: bytes) -> int:
    for byte in data:
        checksum ^= byte
        checksum = (checksum * FNV_PRIME_64) & UINT64_MASK
    return checksum


def pair_identity_checksum(pairs: Iterable[ComparablePair]) -> int:
    """Hash canonical event-first pair identities into a deterministic uint64.

    The checksum covers identities and their canonical orientation only. It
    does not include score values, so score-tie handling cannot change the
    identity ledger. The empty-pair digest is the fixed 64-bit seed.
    """

    checksum = CHECKSUM_SEED
    for pair in pairs:
        material = "\x1f".join(
            (
                canonical_identity_text(pair.event_id),
                canonical_identity_text(pair.other_id),
                pair.time_relation.value,
            )
        )
        checksum = _fnv1a64_update(checksum, material.encode("utf-8"))
        checksum = _fnv1a64_update(checksum, b"\x1e")
    return checksum


def checksum_pair_material(pairs: Sequence[ComparablePair]) -> int:
    """Compatibility helper for callers that already materialized pairs."""

    return pair_identity_checksum(pairs)
