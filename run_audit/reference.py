"""Independent exact whole-sequence reference used by differential tests."""

from __future__ import annotations

from typing import Any

from .core import (
    AuditResult,
    ChunkStatus,
    RunTestResult,
    AnomalyPosition,
    RunIdentity,
    build_run_test,
    classify_run,
    coerce_event_bytes,
)


def reference_runs(sequence: Any) -> list[RunIdentity]:
    """Return every maximal run with global zero-based positions."""
    raw = coerce_event_bytes(sequence)
    runs: list[RunIdentity] = []
    if not raw:
        return runs

    current_bit: int | None = None
    start = 0

    for position, value in enumerate(raw):
        if value != 0 and value != 1 and value != 48 and value != 49:
            from .core import InvalidBitError

            raise InvalidBitError(position, value)

        bit = value & 1
        if current_bit is None:
            current_bit = bit
            start = position
        elif bit != current_bit:
            runs.append(
                RunIdentity(
                    index=len(runs) + 1,
                    bit=current_bit,
                    start=start,
                    end=position - 1,
                    length=position - start,
                )
            )
            current_bit = bit
            start = position

    runs.append(
        RunIdentity(
            index=len(runs) + 1,
            bit=current_bit if current_bit is not None else -1,
            start=start,
            end=len(raw) - 1,
            length=len(raw) - start,
        )
    )
    return runs


def reference_audit(
    sequence: Any,
    *,
    long_run_alpha: float | None = 0.01,
    long_run_limit: int | None = None,
    significance_level: float = 0.05,
) -> AuditResult:
    """Materialize the exact run list once and derive the full report."""
    raw = coerce_event_bytes(sequence)
    runs = reference_runs(raw)

    valid_bit_count = len(raw)
    zero_count = sum(1 for value in raw if (value & 1) == 0)
    one_count = valid_bit_count - zero_count

    first_run = runs[0] if runs else None
    last_run = runs[-1] if runs else None

    longest_run: RunIdentity | None = None
    longest_tie_count = 0
    for run in runs:
        if longest_run is None or run.length > longest_run.length:
            longest_run = run
            longest_tie_count = 1
        elif run.length == longest_run.length:
            longest_tie_count += 1

    anomalies: list[AnomalyPosition] = []
    for run in runs:
        anomaly = classify_run(
            run,
            long_run_alpha=long_run_alpha,
            long_run_limit=long_run_limit,
        )
        if anomaly is not None:
            anomalies.append(anomaly)

    randomness: RunTestResult = build_run_test(
        valid_bit_count,
        zero_count,
        one_count,
        len(runs),
        significance_level,
    )

    chunk_status = ChunkStatus(
        strategy="exact_whole_sequence_reference",
        requested_chunk_size=None,
        chunk_calls=1 if valid_bit_count else 0,
        nonempty_chunk_calls=1 if valid_bit_count else 0,
        empty_chunk_calls=0,
        last_chunk_size=valid_bit_count,
        processed_bits=valid_bit_count,
        boundary_checks=0,
        boundary_same_bit=0,
        boundary_changed_bit=0,
        tail_flushes=1 if valid_bit_count else 0,
        state_resets=0,
        finalized=True,
        scanner_state="exact_materialized_reference",
    )

    if valid_bit_count == 0:
        verdict = "empty"
    elif anomalies or randomness.verdict == "non_random":
        verdict = "anomalous"
    elif randomness.verdict == "indeterminate":
        verdict = "inconclusive"
    else:
        verdict = "normal"

    return AuditResult(
        valid_bit_count=valid_bit_count,
        run_count=len(runs),
        zero_count=zero_count,
        one_count=one_count,
        first_run=first_run,
        last_run=last_run,
        longest_run=longest_run,
        longest_run_tie_count=longest_tie_count,
        anomaly_positions=tuple(anomalies),
        randomness=randomness,
        chunk_status=chunk_status,
        audit_verdict=verdict,
    )
