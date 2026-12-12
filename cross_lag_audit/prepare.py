"""Input extraction and deterministic canonical stream preparation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from collections.abc import Mapping, Sequence
from typing import Any

from .errors import InputValidationError
from .times import TimeGrid, build_stream_keys, parse_decimal_time, resolve_time_grid


TIME_ALIASES = (
    "times",
    "timestamps",
    "time",
    "timestamp",
    "ts",
    "t",
    "time_seconds",
    "timestamp_seconds",
    "time_ms",
    "timestamp_ms",
    "timestamp_millis",
    "time_ns",
    "timestamp_ns",
    "datetime",
)

VALUE_ALIASES = (
    "values",
    "value",
    "samples_values",
    "metric_values",
    "metrics",
    "counts",
    "amounts",
    "y",
    "x",
    "v",
)

RECORD_CONTAINER_ALIASES = ("samples", "records", "events", "points", "data")


@dataclass
class RawObservation:
    value: Any
    order: int
    time: Any = None
    has_time: bool = False
    shard_id: str | None = None
    local_index: int | None = None
    sequence: int | None = None
    parsed_time: Decimal | None = None


@dataclass
class RawStream:
    name: str
    observations: list[RawObservation] = field(default_factory=list)
    declared_time_unit: str | None = None


@dataclass
class PreparedStream:
    name: str
    values: list[float]
    fractions: list[Fraction]
    valid: list[bool]
    time_seconds: list[Decimal] | None
    time_keys: list[int]
    ranks: list[int]
    duplicate_identity_count: int
    duplicate_extra_count: int
    invalid_count: int
    raw_count: int


@dataclass
class PreparedPair:
    left: PreparedStream
    right: PreparedStream
    grid: TimeGrid
    time_mode: bool


def _first_mapping_value(mapping: Mapping[str, Any], aliases: Sequence[str]) -> Any:
    for key in aliases:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _as_fraction(value: Any) -> Fraction | None:
    if isinstance(value, bool):
        return Fraction(int(value))
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return Fraction(value)
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        return Fraction(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            decimal_value = Decimal(text)
        except Exception:
            return None
        if not decimal_value.is_finite():
            return None
        return Fraction(decimal_value)
    return None


def _has_finite_numeric_value(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, Decimal):
        return value.is_finite()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return False
        try:
            return Decimal(text).is_finite()
        except Exception:
            return False
    return False


def _float_value(value: Any) -> float:
    if isinstance(value, bool):
        return float(int(value))
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, str):
        return float(Decimal(value.strip()))
    raise InputValidationError(f"unsupported numeric value type {type(value).__name__}")


def _record_from_mapping(mapping: Mapping[str, Any], order: int) -> RawObservation:
    time_value = _first_mapping_value(mapping, TIME_ALIASES)
    value_value = _first_mapping_value(mapping, VALUE_ALIASES)
    if value_value is None:
        raise InputValidationError("record does not contain a value field")
    sequence = mapping.get("sequence", mapping.get("position", mapping.get("seq", mapping.get("index"))))
    try:
        sequence_value = int(sequence) if sequence is not None else None
    except (TypeError, ValueError):
        sequence_value = None
    return RawObservation(
        value=value_value,
        order=order,
        time=time_value,
        has_time=time_value is not None,
        sequence=sequence_value,
    )


def extract_stream(spec: Any, name: str = "stream") -> RawStream:
    """Extract the supported JSON/Python input forms into raw observations."""

    stream = RawStream(name=name)
    if spec is None:
        return stream

    if isinstance(spec, RawStream):
        spec.name = name
        return spec

    if isinstance(spec, PreparedStream):
        raise InputValidationError("PreparedStream cannot be extracted again")

    if isinstance(spec, Mapping):
        container = _first_mapping_value(spec, RECORD_CONTAINER_ALIASES)
        if isinstance(container, Sequence) and not isinstance(container, (str, bytes)):
            for order, record in enumerate(container):
                if not isinstance(record, Mapping):
                    raise InputValidationError("record container entries must be objects")
                stream.observations.append(_record_from_mapping(record, order))
            unit = spec.get("time_unit") or spec.get("timeUnit")
            stream.declared_time_unit = str(unit) if unit is not None else None
            return stream

        times = None
        values = None
        for key in TIME_ALIASES:
            candidate = spec.get(key)
            if isinstance(candidate, Sequence) and not isinstance(candidate, (str, bytes)):
                times = candidate
                break
        for key in VALUE_ALIASES:
            candidate = spec.get(key)
            if isinstance(candidate, Sequence) and not isinstance(candidate, (str, bytes)):
                values = candidate
                break

        if values is not None:
            if times is not None and len(times) != len(values):
                raise InputValidationError(
                    f"{name}: time and value lengths differ "
                    f"({len(times)} != {len(values)})"
                )
            for order, value in enumerate(values):
                time_value = times[order] if times is not None else None
                stream.observations.append(
                    RawObservation(
                        value=value,
                        order=order,
                        time=time_value,
                        has_time=time_value is not None,
                    )
                )
            unit = spec.get("time_unit") or spec.get("timeUnit")
            stream.declared_time_unit = str(unit) if unit is not None else None
            return stream

        # A single mapping may itself be one time/value observation.
        if _first_mapping_value(spec, VALUE_ALIASES) is not None:
            stream.observations.append(_record_from_mapping(spec, 0))
            return stream

        raise InputValidationError(f"{name}: unsupported mapping input")

    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        for order, item in enumerate(spec):
            if isinstance(item, Mapping):
                stream.observations.append(_record_from_mapping(item, order))
            elif isinstance(item, tuple) and len(item) == 2:
                stream.observations.append(
                    RawObservation(value=item[1], order=order, time=item[0], has_time=True)
                )
            else:
                stream.observations.append(RawObservation(value=item, order=order))
        return stream

    # A scalar is a one-point stream.
    stream.observations.append(RawObservation(value=spec, order=0))
    return stream


def tag_shard(stream: RawStream, shard_id: str | None, start_index: int = 0) -> RawStream:
    for local_index, observation in enumerate(stream.observations):
        observation.shard_id = shard_id
        if observation.local_index is None:
            observation.local_index = start_index + local_index
    return stream


def _shard_sort_key(shard_id: str | None) -> tuple[int, int, str]:
    if shard_id is None:
        return (2, 0, "")
    try:
        return (0, int(shard_id), "")
    except (TypeError, ValueError):
        return (1, 0, str(shard_id))


def _tie_key(observation: RawObservation) -> tuple[Any, ...]:
    if observation.sequence is not None:
        return (0, observation.sequence, observation.order)
    shard_group, shard_number, shard_text = _shard_sort_key(observation.shard_id)
    local = observation.local_index if observation.local_index is not None else observation.order
    return (1, shard_group, shard_number, shard_text, local, observation.order)


def _prepare_stream(
    raw: RawStream,
    *,
    use_time: bool,
    time_unit: str,
    grid: TimeGrid | None,
    keep_exact: bool,
) -> PreparedStream:
    entries: list[dict[str, Any]] = []
    invalid_count = 0
    time_seconds: list[Decimal] | None = [] if use_time else None

    for observation in raw.observations:
        valid = _has_finite_numeric_value(observation.value)
        if not valid:
            invalid_count += 1
        fraction = _as_fraction(observation.value) if keep_exact and valid else None

        if use_time:
            if not observation.has_time or observation.time is None:
                raise InputValidationError(f"{raw.name}: every observation requires a time")
            unit = raw.declared_time_unit or time_unit
            seconds = observation.parsed_time
            if seconds is None:
                seconds = parse_decimal_time(observation.time, unit)
                observation.parsed_time = seconds
            assert time_seconds is not None
            time_seconds.append(seconds)
            key = build_stream_keys([seconds], grid)[0] if grid is not None else 0
        else:
            key = observation.order

        if valid:
            try:
                value_float = _float_value(observation.value)
            except (InputValidationError, ValueError, OverflowError):
                value_float = math.nan
                valid = False
                invalid_count += 1
                fraction = None
        else:
            value_float = math.nan
            valid = False

        entries.append(
            {
                "observation": observation,
                "value_float": value_float,
                "fraction": fraction,
                "valid": valid,
                "time_seconds": seconds if use_time else None,
                "key": key,
            }
        )

    if use_time:
        entries.sort(key=lambda item: (item["key"], _tie_key(item["observation"])))
        assert grid is not None
        keys = [int(item["key"]) for item in entries]
        sorted_times = [item["time_seconds"] for item in entries]
    else:
        entries.sort(key=lambda item: _tie_key(item["observation"]))
        keys = list(range(len(entries)))
        sorted_times = None

    ranks: list[int] = []
    duplicate_identities = 0
    duplicate_extra = 0
    previous_key: int | None = None
    rank = 0
    group_size = 0
    for index, item in enumerate(entries):
        key = keys[index]
        if key != previous_key:
            if previous_key is not None and group_size > 1:
                duplicate_identities += 1
                duplicate_extra += group_size - 1
            previous_key = key
            rank = 0
            group_size = 1
        else:
            rank += 1
            group_size += 1
        ranks.append(rank)
    if previous_key is not None and group_size > 1:
        duplicate_identities += 1
        duplicate_extra += group_size - 1

    return PreparedStream(
        name=raw.name,
        values=[float(item["value_float"]) for item in entries],
        fractions=[item["fraction"] if item["fraction"] is not None else Fraction(0) for item in entries],
        valid=[bool(item["valid"]) for item in entries],
        time_seconds=sorted_times,
        time_keys=keys,
        ranks=ranks,
        duplicate_identity_count=duplicate_identities,
        duplicate_extra_count=duplicate_extra,
        invalid_count=invalid_count,
        raw_count=len(raw.observations),
    )


def prepare_pair(
    left: RawStream,
    right: RawStream,
    *,
    alignment: str = "auto",
    time_unit: str = "s",
    tick_seconds: object | None = None,
    keep_exact: bool = False,
) -> PreparedPair:
    if alignment not in {"auto", "index", "time", "timestamp"}:
        raise InputValidationError(f"unsupported alignment {alignment!r}")
    wants_time = alignment in {"time", "timestamp"}
    has_time = any(observation.has_time for observation in left.observations) or any(
        observation.has_time for observation in right.observations
    )
    if alignment == "auto":
        use_time = has_time
    else:
        use_time = wants_time

    grid: TimeGrid | None = None
    if use_time:
        all_times: list[Decimal] = []
        for raw in (left, right):
            unit = raw.declared_time_unit or time_unit
            for observation in raw.observations:
                if not observation.has_time or observation.time is None:
                    raise InputValidationError(f"{raw.name}: every observation requires a time")
                seconds = parse_decimal_time(observation.time, unit)
                observation.parsed_time = seconds
                all_times.append(seconds)
        grid = resolve_time_grid(all_times, tick_seconds=tick_seconds)

    left_prepared = _prepare_stream(
        left,
        use_time=use_time,
        time_unit=time_unit,
        grid=grid,
        keep_exact=keep_exact,
    )
    right_prepared = _prepare_stream(
        right,
        use_time=use_time,
        time_unit=time_unit,
        grid=grid,
        keep_exact=keep_exact,
    )
    if grid is None:
        grid = TimeGrid("index", None, None)
    return PreparedPair(
        left=left_prepared,
        right=right_prepared,
        grid=grid,
        time_mode=use_time,
    )
