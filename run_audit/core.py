"""Chunk-safe maximal-run auditing.

A run is a maximal consecutive group of equal binary events. Positions are
zero-based global offsets in the logical sequence. The streaming auditor keeps
only the current run, aggregate counters, the first run, the earliest longest
run, tie count, and reported anomalies. It never stores previous chunks or
all run identities.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

DEFAULT_LONG_RUN_ALPHA = 0.01
DEFAULT_SIGNIFICANCE_LEVEL = 0.05
EXACT_RUN_TEST_LIMIT = 200


class RunAuditError(ValueError):
    """Base class for invalid audit input or lifecycle use."""


class InvalidBitError(RunAuditError):
    """A batch contains a value that is not a binary event."""

    def __init__(self, position: int, value: Any) -> None:
        self.position = position
        self.value = value
        super().__init__(
            f"invalid binary event {value!r} at zero-based position {position}"
        )


def coerce_event_bytes(batch: Any) -> bytes:
    """Normalize one event batch to bytes with one event per byte.

    Accepted representations are ASCII bit strings such as ``"0101"``,
    bytes-like values containing ``0/1`` or ASCII ``"0"/"1"``, and iterables of
    integer events. The scanner validates the actual event values.
    """
    if isinstance(batch, str):
        try:
            return batch.encode("ascii")
        except UnicodeEncodeError as exc:
            raise RunAuditError("bit strings must contain ASCII 0 and 1") from exc

    if isinstance(batch, (bytes, bytearray, memoryview)):
        return bytes(batch)

    if isinstance(batch, int):
        if batch not in (0, 1):
            raise RunAuditError("a scalar binary event must be 0 or 1")
        return bytes((batch,))

    if isinstance(batch, Iterable):
        try:
            return bytes(batch)
        except (TypeError, ValueError) as exc:
            raise RunAuditError(
                "a bit batch must be a bit string, bytes-like object, "
                "or iterable of 0/1 events"
            ) from exc

    raise RunAuditError(
        "a bit batch must be a bit string, bytes-like object, or iterable of 0/1 events"
    )


def long_run_threshold(length: int, alpha: float) -> int | None:
    """Return the smallest run length whose union-bound tail probability is <= alpha.

    For a prefix of ``length`` events, a window of size ``k`` is constant with
    probability ``2 / 2**k``. There are ``length - k + 1`` windows, so the
    conservative family-wise bound is
    ``2 * (length - k + 1) / 2**k``.
    """
    if length <= 0 or not 0.0 < alpha <= 1.0:
        return None

    low, high = 1, length
    while low < high:
        candidate = (low + high) // 2
        try:
            bound = math.ldexp(alpha, candidate)
        except OverflowError:
            bound = math.inf
        if 2 * (length - candidate + 1) <= bound:
            high = candidate
        else:
            low = candidate + 1

    candidate = low
    try:
        bound = math.ldexp(alpha, candidate)
    except OverflowError:
        bound = math.inf
    if 2 * (length - candidate + 1) <= bound:
        return candidate
    return None


def long_run_exceeds_union_bound(
    run_length: int, prefix_bits: int, alpha: float
) -> bool:
    """O(1) test for one observed run against the union-bound rule."""
    if run_length <= 0 or prefix_bits < run_length or not 0.0 < alpha <= 1.0:
        return False

    window_count = prefix_bits - run_length + 1
    left = 2 * window_count
    try:
        right = math.ldexp(alpha, run_length)
    except OverflowError:
        return True
    return left <= right


@dataclass(frozen=True)
class RunIdentity:
    """Identity of one maximal run in the logical sequence."""

    index: int
    bit: int
    start: int
    end: int
    length: int

    @property
    def start_position(self) -> int:
        """One-based position of the first event."""
        return self.start + 1

    @property
    def end_position(self) -> int:
        """One-based position of the last event."""
        return self.end + 1

    def to_dict(self) -> dict[str, int]:
        return {
            "index": self.index,
            "bit": self.bit,
            "start": self.start,
            "end": self.end,
            "length": self.length,
            "start_position": self.start_position,
            "end_position": self.end_position,
        }


@dataclass(frozen=True)
class AnomalyPosition:
    """A run selected by the explicit long-run audit rule."""

    run: RunIdentity
    reason: str
    threshold: int | None
    rule: str

    def to_dict(self) -> dict[str, Any]:
        result = self.run.to_dict()
        result.update(
            {
                "kind": "excessive_run",
                "reason": self.reason,
                "threshold": self.threshold,
                "rule": self.rule,
            }
        )
        return result


@dataclass(frozen=True)
class RunTestResult:
    """Wald-Wolfowitz runs-test result and the sequence shape."""

    test: str
    valid_bit_count: int
    zero_count: int
    one_count: int
    run_count: int
    expected_run_count: float | None
    variance: float | None
    z_score: float | None
    p_value: float | None
    significance_level: float
    verdict: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "test": self.test,
            "valid_bit_count": self.valid_bit_count,
            "zero_count": self.zero_count,
            "one_count": self.one_count,
            "run_count": self.run_count,
            "expected_run_count": self.expected_run_count,
            "variance": self.variance,
            "z_score": self.z_score,
            "p_value": self.p_value,
            "significance_level": self.significance_level,
            "verdict": self.verdict,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class ChunkStatus:
    """Metadata proving that chunk boundaries did not reset run state."""

    strategy: str
    requested_chunk_size: int | None
    chunk_calls: int
    nonempty_chunk_calls: int
    empty_chunk_calls: int
    last_chunk_size: int
    processed_bits: int
    boundary_checks: int
    boundary_same_bit: int
    boundary_changed_bit: int
    tail_flushes: int
    state_resets: int
    finalized: bool
    scanner_state: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "requested_chunk_size": self.requested_chunk_size,
            "chunk_calls": self.chunk_calls,
            "nonempty_chunk_calls": self.nonempty_chunk_calls,
            "empty_chunk_calls": self.empty_chunk_calls,
            "last_chunk_size": self.last_chunk_size,
            "processed_bits": self.processed_bits,
            "boundary_checks": self.boundary_checks,
            "boundary_same_bit": self.boundary_same_bit,
            "boundary_changed_bit": self.boundary_changed_bit,
            "tail_flushes": self.tail_flushes,
            "state_resets": self.state_resets,
            "finalized": self.finalized,
            "scanner_state": self.scanner_state,
        }


@dataclass(frozen=True)
class AuditResult:
    """Complete audit output for one logical binary sequence."""

    valid_bit_count: int
    run_count: int
    zero_count: int
    one_count: int
    first_run: RunIdentity | None
    last_run: RunIdentity | None
    longest_run: RunIdentity | None
    longest_run_tie_count: int
    anomaly_positions: tuple[AnomalyPosition, ...]
    randomness: RunTestResult
    chunk_status: ChunkStatus
    audit_verdict: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid_bit_count": self.valid_bit_count,
            "run_count": self.run_count,
            "zero_count": self.zero_count,
            "one_count": self.one_count,
            "first_run": self.first_run.to_dict() if self.first_run else None,
            "last_run": self.last_run.to_dict() if self.last_run else None,
            "longest_run": self.longest_run.to_dict() if self.longest_run else None,
            "longest_run_tie_count": self.longest_run_tie_count,
            "anomaly_positions": [item.to_dict() for item in self.anomaly_positions],
            "randomness": self.randomness.to_dict(),
            "chunk_status": self.chunk_status.to_dict(),
            "audit_verdict": self.audit_verdict,
        }

    def to_json(self, indent: int | None = 2) -> str:
        import json

        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def _count_run_arrangements(
    zero_count: int, one_count: int, run_count: int
) -> int:
    """Count binary strings with the given symbol counts and run count."""
    if run_count <= 0 or run_count > zero_count + one_count:
        return 0

    def compositions(total: int, parts: int) -> int:
        if parts <= 0 or total < parts:
            return 0
        return math.comb(total - 1, parts - 1)

    if run_count % 2 == 0:
        pairs = run_count // 2
        return 2 * compositions(zero_count, pairs) * compositions(one_count, pairs)

    pairs = run_count // 2
    start_and_end_zero = (
        compositions(zero_count, pairs + 1) * compositions(one_count, pairs)
    )
    start_and_end_one = (
        compositions(one_count, pairs + 1) * compositions(zero_count, pairs)
    )
    return start_and_end_zero + start_and_end_one


def _exact_run_p_value(
    zero_count: int, one_count: int, observed_runs: int
) -> float:
    """Two-sided exact runs p-value using probability ordering."""
    total_arrangements = math.comb(zero_count + one_count, zero_count)
    observed_count = _count_run_arrangements(
        zero_count, one_count, observed_runs
    )
    observed_probability = observed_count / total_arrangements

    p_value = 0.0
    for run_count in range(1, zero_count + one_count + 1):
        count = _count_run_arrangements(zero_count, one_count, run_count)
        probability = count / total_arrangements
        if probability <= observed_probability + 1e-15:
            p_value += probability
    return min(1.0, p_value)


def build_run_test(
    valid_bit_count: int,
    zero_count: int,
    one_count: int,
    run_count: int,
    significance_level: float,
) -> RunTestResult:
    """Build the runs test and the sequence-level randomness verdict."""
    reasons: list[str] = []

    if valid_bit_count == 0:
        return RunTestResult(
            test="wald_wolfowitz_runs",
            valid_bit_count=0,
            zero_count=0,
            one_count=0,
            run_count=0,
            expected_run_count=None,
            variance=None,
            z_score=None,
            p_value=None,
            significance_level=significance_level,
            verdict="indeterminate",
            reasons=("empty sequence has no binary events",),
        )

    if zero_count == 0 or one_count == 0:
        p_value = math.ldexp(1.0, 1 - valid_bit_count)
        verdict = (
            "non_random" if p_value < significance_level else "indeterminate"
        )
        reasons.append("all events have the same binary value")
        return RunTestResult(
            test="constant_sequence_tail",
            valid_bit_count=valid_bit_count,
            zero_count=zero_count,
            one_count=one_count,
            run_count=run_count,
            expected_run_count=1.0,
            variance=0.0,
            z_score=None,
            p_value=p_value,
            significance_level=significance_level,
            verdict=verdict,
            reasons=tuple(reasons),
        )

    expected = 2.0 * zero_count * one_count / valid_bit_count + 1.0
    variance = (
        2.0
        * zero_count
        * one_count
        * (2.0 * zero_count * one_count - valid_bit_count)
        / (valid_bit_count * valid_bit_count * (valid_bit_count - 1))
    )

    z_score: float | None = None
    if valid_bit_count <= EXACT_RUN_TEST_LIMIT:
        p_value = _exact_run_p_value(zero_count, one_count, run_count)
        test_name = "exact_runs_distribution"
        if variance > 0.0:
            z_score = (run_count - expected) / math.sqrt(variance)
    elif variance > 0.0:
        z_score = (run_count - expected) / math.sqrt(variance)
        p_value = math.erfc(abs(z_score) / math.sqrt(2.0))
        test_name = "wald_wolfowitz_runs_normal_approximation"
    else:
        p_value = 1.0
        test_name = "wald_wolfowitz_runs"

    verdict = "non_random" if p_value < significance_level else "random"
    if verdict == "non_random":
        reasons.append("run count is inconsistent with random ordering")
    return RunTestResult(
        test=test_name,
        valid_bit_count=valid_bit_count,
        zero_count=zero_count,
        one_count=one_count,
        run_count=run_count,
        expected_run_count=expected,
        variance=variance,
        z_score=z_score,
        p_value=p_value,
        significance_level=significance_level,
        verdict=verdict,
        reasons=tuple(reasons),
    )


def classify_run(
    run: RunIdentity,
    *,
    long_run_alpha: float | None,
    long_run_limit: int | None,
) -> AnomalyPosition | None:
    """Classify one closed run using the configured long-run rule."""
    if long_run_limit is not None:
        threshold = long_run_limit
        rule = "fixed_run_length_limit"
    elif long_run_alpha is not None:
        if not long_run_exceeds_union_bound(
            run.length, run.end + 1, long_run_alpha
        ):
            return None
        threshold = long_run_threshold(run.end + 1, long_run_alpha)
        rule = "union_bound_family_wise"
    else:
        return None

    if threshold is None:
        return None
    if long_run_limit is not None and run.length < threshold:
        return None

    return AnomalyPosition(
        run=run,
        reason=f"run length {run.length} reaches audit threshold {threshold}",
        threshold=threshold,
        rule=rule,
    )


class RunAuditor:
    """Stateful chunk scanner with O(1) scanner working state.

    Feed batches in their logical order and call :meth:`finish` once. The
    auditor carries the unfinished tail run across every batch boundary.
    """

    def __init__(
        self,
        *,
        long_run_alpha: float | None = DEFAULT_LONG_RUN_ALPHA,
        long_run_limit: int | None = None,
        significance_level: float = DEFAULT_SIGNIFICANCE_LEVEL,
        strategy: str = "streaming_batches",
        requested_chunk_size: int | None = None,
    ) -> None:
        if long_run_alpha is not None and not 0.0 < long_run_alpha <= 1.0:
            raise RunAuditError("long_run_alpha must be in (0, 1]")
        if long_run_limit is not None and long_run_limit < 1:
            raise RunAuditError("long_run_limit must be at least 1")
        if not 0.0 < significance_level < 1.0:
            raise RunAuditError("significance_level must be in (0, 1)")

        self._long_run_alpha = long_run_alpha
        self._long_run_limit = long_run_limit
        self._significance_level = significance_level
        self._strategy = strategy
        self._requested_chunk_size = requested_chunk_size
        self._result: AuditResult | None = None
        self.reset()

    def reset(self) -> RunAuditor:
        """Clear all sequence state so the auditor can process another stream."""
        self._closed = False
        self._result = None

        self.valid_bit_count = 0
        self.zero_count = 0
        self.one_count = 0
        self.run_count = 0

        self._current_bit: int | None = None
        self._current_index = 0
        self._current_start = 0
        self._current_length = 0

        self.first_run: RunIdentity | None = None
        self.longest_run: RunIdentity | None = None
        self._longest_length = 0
        self.longest_run_tie_count = 0

        self.anomaly_positions: list[AnomalyPosition] = []

        self.chunk_calls = 0
        self.nonempty_chunk_calls = 0
        self.empty_chunk_calls = 0
        self.last_chunk_size = 0
        self.boundary_checks = 0
        self.boundary_same_bit = 0
        self.boundary_changed_bit = 0
        self.tail_flushes = 0
        self.state_resets = 0
        self._chunk_first = False
        return self

    def feed(self, batch: Any) -> RunAuditor:
        """Consume one batch in logical sequence order."""
        if self._closed:
            raise RunAuditError("auditor is finished; call reset before feeding again")

        raw = coerce_event_bytes(batch)
        self.chunk_calls += 1

        if not raw:
            self.empty_chunk_calls += 1
            return self

        self.nonempty_chunk_calls += 1
        self.last_chunk_size = len(raw)

        # Keep the hot loop on local scalars. The auditor's public state is
        # written back once per batch; no chunk or run history is retained.
        bit_count = self.valid_bit_count
        zero_count = self.zero_count
        one_count = self.one_count
        run_count = self.run_count
        current_bit = self._current_bit
        current_index = self._current_index
        current_start = self._current_start
        current_length = self._current_length
        first_run = self.first_run
        longest_run = self.longest_run
        longest_length = self._longest_length
        longest_tie_count = self.longest_run_tie_count
        boundary_checks = self.boundary_checks
        boundary_same_bit = self.boundary_same_bit
        boundary_changed_bit = self.boundary_changed_bit
        anomaly_positions = self.anomaly_positions
        long_run_alpha = self._long_run_alpha
        long_run_limit = self._long_run_limit
        chunk_first_event = True

        for value in raw:
            if value != 0 and value != 1 and value != 48 and value != 49:
                raise InvalidBitError(bit_count, value)

            bit = value & 1
            global_position = bit_count
            bit_count += 1
            if bit == 0:
                zero_count += 1
            else:
                one_count += 1

            if chunk_first_event:
                if current_bit is not None:
                    boundary_checks += 1
                    if bit == current_bit:
                        boundary_same_bit += 1
                    else:
                        boundary_changed_bit += 1
                chunk_first_event = False

            if current_bit is None:
                run_count += 1
                current_index = run_count
                current_bit = bit
                current_start = global_position
                current_length = 1
                continue

            if bit != current_bit:
                end = global_position - 1
                if first_run is None:
                    first_run = RunIdentity(
                        current_index, current_bit, current_start, end, current_length
                    )

                if current_length > longest_length:
                    longest_length = current_length
                    longest_run = RunIdentity(
                        current_index,
                        current_bit,
                        current_start,
                        end,
                        current_length,
                    )
                    longest_tie_count = 1
                elif current_length == longest_length:
                    longest_tie_count += 1

                threshold: int | None = None
                rule = "disabled"
                is_anomaly = False
                if long_run_limit is not None:
                    threshold = long_run_limit
                    rule = "fixed_run_length_limit"
                    is_anomaly = current_length >= threshold
                elif long_run_alpha is not None:
                    # The closed run contains current_length windows? Its prefix
                    # ends at `end`; its first possible window starts at
                    # current_start, hence window_count = current_start + 1.
                    left_bound = 2 * (current_start + 1)
                    try:
                        right_bound = math.ldexp(long_run_alpha, current_length)
                    except OverflowError:
                        is_anomaly = True
                    else:
                        is_anomaly = left_bound <= right_bound
                    if is_anomaly:
                        threshold = long_run_threshold(end + 1, long_run_alpha)
                        rule = "union_bound_family_wise"
                    else:
                        rule = "union_bound_family_wise"

                if is_anomaly:
                    closed_run = RunIdentity(
                        current_index,
                        current_bit,
                        current_start,
                        end,
                        current_length,
                    )
                    anomaly_positions.append(
                        AnomalyPosition(
                            run=closed_run,
                            reason=(
                                "run length "
                                f"{current_length} reaches audit threshold {threshold}"
                            ),
                            threshold=threshold,
                            rule=rule,
                        )
                    )

                run_count += 1
                current_index = run_count
                current_bit = bit
                current_start = global_position
                current_length = 1
            else:
                current_length += 1

        self.valid_bit_count = bit_count
        self.zero_count = zero_count
        self.one_count = one_count
        self.run_count = run_count
        self._current_bit = current_bit
        self._current_index = current_index
        self._current_start = current_start
        self._current_length = current_length
        self.first_run = first_run
        self.longest_run = longest_run
        self._longest_length = longest_length
        self.longest_run_tie_count = longest_tie_count
        self.boundary_checks = boundary_checks
        self.boundary_same_bit = boundary_same_bit
        self.boundary_changed_bit = boundary_changed_bit
        self._chunk_first = False

        return self

    def _close_current_run(self, end: int) -> None:
        index = self._current_index
        bit = self._current_bit if self._current_bit is not None else -1
        start = self._current_start
        length = self._current_length

        if self.first_run is None:
            self.first_run = RunIdentity(index, bit, start, end, length)

        if length > self._longest_length:
            self._longest_length = length
            self.longest_run = RunIdentity(index, bit, start, end, length)
            self.longest_run_tie_count = 1
        elif length == self._longest_length:
            self.longest_run_tie_count += 1

        threshold: int | None = None
        rule = "disabled"
        is_anomaly = False

        if self._long_run_limit is not None:
            threshold = self._long_run_limit
            rule = "fixed_run_length_limit"
            is_anomaly = length >= threshold
        elif self._long_run_alpha is not None:
            is_anomaly = long_run_exceeds_union_bound(
                length, end + 1, self._long_run_alpha
            )
            if is_anomaly:
                threshold = long_run_threshold(end + 1, self._long_run_alpha)
                rule = "union_bound_family_wise"
            else:
                rule = "union_bound_family_wise"

        if is_anomaly:
            run = RunIdentity(index, bit, start, end, length)
            self.anomaly_positions.append(
                AnomalyPosition(
                    run=run,
                    reason=(
                        f"run length {length} reaches audit threshold {threshold}"
                    ),
                    threshold=threshold,
                    rule=rule,
                )
            )

    def _current_identity(self) -> RunIdentity:
        return RunIdentity(
            index=self._current_index,
            bit=self._current_bit if self._current_bit is not None else -1,
            start=self._current_start,
            end=self.valid_bit_count - 1,
            length=self._current_length,
        )

    def chunk_status(self, *, finalized: bool) -> ChunkStatus:
        return ChunkStatus(
            strategy=self._strategy,
            requested_chunk_size=self._requested_chunk_size,
            chunk_calls=self.chunk_calls,
            nonempty_chunk_calls=self.nonempty_chunk_calls,
            empty_chunk_calls=self.empty_chunk_calls,
            last_chunk_size=self.last_chunk_size,
            processed_bits=self.valid_bit_count,
            boundary_checks=self.boundary_checks,
            boundary_same_bit=self.boundary_same_bit,
            boundary_changed_bit=self.boundary_changed_bit,
            tail_flushes=self.tail_flushes,
            state_resets=self.state_resets,
            finalized=finalized,
            scanner_state="fixed_scalar_run_state",
        )

    def finish(self) -> AuditResult:
        """Flush the tail run, compute aggregate tests, and freeze the result."""
        if self._result is not None:
            return self._result

        last_run: RunIdentity | None = None
        if self._current_bit is not None:
            self.tail_flushes += 1
            self._close_current_run(end=self.valid_bit_count - 1)
            last_run = self._current_identity()

        self._closed = True
        randomness = build_run_test(
            self.valid_bit_count,
            self.zero_count,
            self.one_count,
            self.run_count,
            self._significance_level,
        )
        chunk_status = self.chunk_status(finalized=True)

        if self.valid_bit_count == 0:
            audit_verdict = "empty"
        elif self.anomaly_positions or randomness.verdict == "non_random":
            audit_verdict = "anomalous"
        elif randomness.verdict == "indeterminate":
            audit_verdict = "inconclusive"
        else:
            audit_verdict = "normal"

        self._result = AuditResult(
            valid_bit_count=self.valid_bit_count,
            run_count=self.run_count,
            zero_count=self.zero_count,
            one_count=self.one_count,
            first_run=self.first_run,
            last_run=last_run,
            longest_run=self.longest_run,
            longest_run_tie_count=self.longest_run_tie_count,
            anomaly_positions=tuple(self.anomaly_positions),
            randomness=randomness,
            chunk_status=chunk_status,
            audit_verdict=audit_verdict,
        )
        return self._result


def audit_sequence(sequence: Any, **options: Any) -> AuditResult:
    """Audit one complete sequence using the same chunk-safe scanner."""
    return RunAuditor(strategy="whole_sequence", **options).feed(sequence).finish()


def audit_chunked(batches: Iterable[Any], **options: Any) -> AuditResult:
    """Audit an iterable of batches in arrival/logical order."""
    auditor = RunAuditor(strategy="streaming_batches", **options)
    for batch in batches:
        auditor.feed(batch)
    return auditor.finish()


def audit_split(sequence: Any, chunk_size: int, **options: Any) -> AuditResult:
    """Split one sequence into fixed-size batches and audit the concatenation."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise RunAuditError("chunk_size must be an integer")
    if chunk_size <= 0:
        raise RunAuditError("chunk_size must be positive")

    raw = coerce_event_bytes(sequence)
    auditor = RunAuditor(
        strategy="fixed_chunk_split",
        requested_chunk_size=chunk_size,
        **options,
    )
    for start in range(0, len(raw), chunk_size):
        auditor.feed(raw[start : start + chunk_size])
    return auditor.finish()


audit = audit_sequence
