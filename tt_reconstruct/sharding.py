"""Non-divisible shard planning, identity recovery, and core assembly."""

from __future__ import annotations

import array
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

from .errors import CoreIdentityError, ShardOrderError
from .model import CoreIdentity, OrderReport
from .native import NATIVE_AVAILABLE, assemble_core_native
from .tensor import Tensor, as_tensor, product


@dataclass
class ShardFragment:
    """One contiguous slice of a TT core's mode axis."""

    fragment_id: str
    data: Any
    start: int | None = None
    end: int | None = None
    dimension_index: int | None = None
    core_id: str | None = None
    node_id: str | None = None
    shard_index: int | None = None
    sequence: int | None = None
    shape: tuple[int, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AssembledCore:
    identity: CoreIdentity
    tensor: Tensor
    fragment_ids: tuple[str, ...]


def _first(mapping: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def fragment_from_input(value: ShardFragment | Mapping[str, Any], position: int) -> ShardFragment:
    if isinstance(value, ShardFragment):
        if value.fragment_id:
            return value
        return replace(value, fragment_id=f"fragment-{position:04d}")
    if not isinstance(value, Mapping):
        raise TypeError("each shard fragment must be a ShardFragment or mapping")

    raw_range = _first(value, ("range", "dimension_range", "interval"))
    start = _first(value, ("start", "offset", "range_start"))
    end = _first(value, ("end", "stop", "range_end"))
    length = _first(value, ("length", "size", "chunk_length"))
    if isinstance(raw_range, (list, tuple)) and len(raw_range) == 2:
        start, end = raw_range

    if start is not None and length is not None and end is None:
        end = int(start) + int(length)
    if end is not None and length is not None and start is None:
        start = int(end) - int(length)

    return ShardFragment(
        fragment_id=str(_first(value, ("fragment_id", "shard_id", "id", "fragment"),
                                f"fragment-{position:04d}")),
        data=_first(value, ("data", "values", "array", "core_shard", "payload", "core")),
        start=None if start is None else int(start),
        end=None if end is None else int(end),
        dimension_index=_first(value, ("dimension_index", "dim_index", "dimension", "mode", "axis")),
        core_id=_first(value, ("core_id", "core", "core_name", "identity")),
        node_id=_first(value, ("node_id", "node", "worker", "worker_id")),
        shard_index=_first(value, ("shard_index", "shard_no", "index", "chunk_index")),
        sequence=_first(value, ("sequence", "order", "shard_order", "position")),
        shape=tuple(int(x) for x in value["shape"]) if "shape" in value and value["shape"] else None,
        metadata={k: v for k, v in value.items()
                  if k not in {"data", "values", "array", "core_shard", "payload", "core"}},
    )


def fragments_from_nodes(nodes: Sequence[Mapping[str, Any] | Any]) -> list[ShardFragment]:
    fragments: list[ShardFragment] = []
    for node_position, node in enumerate(nodes):
        if isinstance(node, ShardFragment):
            fragments.append(node)
            continue
        if not isinstance(node, Mapping):
            raise TypeError("nodes must be mappings with a fragments list")
        node_id = _first(node, ("node_id", "node", "worker", "worker_id"),
                         f"node-{node_position:02d}")
        node_fragments = _first(node, ("fragments", "shards", "cores", "pieces"), [])
        for fragment_position, fragment in enumerate(node_fragments):
            prepared = fragment_from_input(fragment, len(fragments))
            if prepared.node_id is None:
                prepared = replace(prepared, node_id=str(node_id))
            if prepared.shard_index is None:
                prepared = replace(prepared, shard_index=fragment_position)
            fragments.append(prepared)
    return fragments


def contiguous_ranges(
    dimension: int,
    *,
    workers: int | None = None,
    chunk_size: int | None = None,
) -> list[tuple[int, int]]:
    """Return deterministic contiguous intervals, including a short tail."""
    if dimension < 0:
        raise ValueError("dimension must be non-negative")
    if workers is not None and workers <= 0:
        raise ValueError("workers must be positive")
    if chunk_size is not None and chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if chunk_size is not None:
        ranges: list[tuple[int, int]] = []
        start = 0
        while start < dimension:
            end = min(dimension, start + chunk_size)
            ranges.append((start, end))
            start = end
        if dimension == 0:
            ranges.append((0, 0))
        return ranges

    count = int(workers or 1)
    quotient, remainder = divmod(dimension, count)
    ranges = []
    start = 0
    for index in range(count):
        length = quotient + (1 if index < remainder else 0)
        end = start + length
        ranges.append((start, end))
        start = end
    return ranges


def slice_core_into_fragments(
    core: Tensor,
    ranges: Sequence[tuple[int, int]],
    *,
    core_id: str,
    dimension_index: int,
    node_ids: Sequence[str] | None = None,
) -> list[ShardFragment]:
    if core.ndim != 3:
        raise ValueError("a TT core must have shape (left_rank, dimension, right_rank)")
    left_rank, dimension, right_rank = core.shape
    fragments: list[ShardFragment] = []
    for index, (start, end) in enumerate(ranges):
        if not (0 <= start <= end <= dimension):
            raise ValueError(f"invalid core range {(start, end)} for dimension {dimension}")
        local_dimension = end - start
        data = array.array("d")
        for left in range(left_rank):
            source_start = (left * dimension + start) * right_rank
            source_end = source_start + local_dimension * right_rank
            data.extend(core.data[source_start:source_end])
        fragment_shape = (left_rank, local_dimension, right_rank)
        fragments.append(ShardFragment(
            fragment_id=f"{core_id}-shard-{index:03d}",
            data=Tensor(data, fragment_shape),
            start=start,
            end=end,
            dimension_index=dimension_index,
            core_id=str(core_id),
            node_id=node_ids[index % len(node_ids)] if node_ids else f"node-{index % 4}",
            shard_index=index,
            sequence=index,
        ))
    return fragments


def _assemble_core_python(
    left_rank: int,
    dimension: int,
    right_rank: int,
    entries: Sequence[tuple[ShardFragment, Tensor, int, int, int]],
) -> Tensor:
    output = Tensor(array.array("d", [0.0]) * product((left_rank, dimension, right_rank)),
                    (left_rank, dimension, right_rank))
    for _fragment, fragment_tensor, start, _end, length in entries:
        for left in range(left_rank):
            destination = (left * dimension + start) * right_rank
            source = left * length * right_rank
            count = length * right_rank
            output.data[destination : destination + count] = fragment_tensor.data[
                source : source + count
            ]
    return output


def assemble_sharded_cores(
    fragments: Sequence[ShardFragment | Mapping[str, Any]],
    dimensions: Sequence[int] | None = None,
    ranks: Sequence[int] | None = None,
    dimension_names: Sequence[str | None] | None = None,
    *,
    native: bool = True,
    require_all_dimensions: bool = True,
) -> tuple[list[AssembledCore], OrderReport]:
    prepared_input: list[ShardFragment] = []
    for position, fragment in enumerate(fragments):
        if isinstance(fragment, ShardFragment):
            prepared_input.append(
                fragment if fragment.fragment_id else replace(
                    fragment, fragment_id=f"fragment-{position:04d}"
                )
            )
        else:
            prepared_input.append(fragment_from_input(fragment, position))

    groups: dict[tuple[str, Any], list[tuple[ShardFragment, Tensor, int, int, int]]] = {}
    for fragment in prepared_input:
        tensor = as_tensor(fragment.data, fragment.shape, name=fragment.fragment_id)
        if tensor.ndim != 3:
            raise CoreIdentityError(
                f"fragment {fragment.fragment_id} must be a 3D core slice, got {tensor.shape}"
            )
        left_rank, local_dimension, right_rank = tensor.shape
        start = 0 if fragment.start is None else fragment.start
        end = start + local_dimension if fragment.end is None else fragment.end
        if end - start != local_dimension:
            raise CoreIdentityError(
                f"fragment {fragment.fragment_id} range length {end - start} "
                f"does not match middle axis {local_dimension}"
            )
        if fragment.core_id is not None:
            key = ("core", str(fragment.core_id))
        elif fragment.dimension_index is not None:
            key = ("dimension", int(fragment.dimension_index))
        else:
            key = ("anonymous", fragment.fragment_id)
        groups.setdefault(key, []).append((fragment, tensor, start, end, local_dimension))

    assembled_cores: list[AssembledCore] = []
    coverage_report: list[dict[str, Any]] = []
    canonical_fragment_order: list[str] = []
    reordered_groups: list[str] = []
    empty_fragment_count = 0
    warnings: list[str] = []
    dimension_by_core: dict[str, int] = {}

    for group_key, entries in groups.items():
        declared_dimensions = {
            int(item[0].dimension_index)
            for item in entries
            if item[0].dimension_index is not None
        }
        if len(declared_dimensions) > 1:
            raise CoreIdentityError(
                f"core group {group_key} has conflicting dimension indices {declared_dimensions}"
            )
        declared_dimension = next(iter(declared_dimensions), None)

        left_ranks = {item[1].shape[0] for item in entries}
        right_ranks = {item[1].shape[2] for item in entries}
        if len(left_ranks) != 1 or len(right_ranks) != 1:
            raise CoreIdentityError(
                f"core group {group_key} has inconsistent bond ranks "
                f"left={left_ranks} right={right_ranks}"
            )
        left_rank = next(iter(left_ranks))
        right_rank = next(iter(right_ranks))

        def sort_key(entry: tuple[ShardFragment, Tensor, int, int, int]) -> tuple[Any, ...]:
            fragment, _tensor, start, end, _length = entry
            sequence = fragment.sequence
            if sequence is None:
                sequence = fragment.shard_index
            if isinstance(sequence, int):
                sequence_key: tuple[Any, ...] = (0, sequence)
            elif sequence is not None:
                sequence_key = (1, str(sequence))
            else:
                sequence_key = (2, fragment.fragment_id)
            return (start, end, sequence_key, fragment.fragment_id)

        ordered = sorted(entries, key=sort_key)
        input_order = [item[0].fragment_id for item in entries]
        canonical_order = [item[0].fragment_id for item in ordered]
        if input_order != canonical_order:
            reordered_groups.append(str(group_key[1]))
            warnings.append(
                f"shard order for core {group_key[1]} was recovered from global intervals"
            )

        cursor = 0
        group_coverage: list[dict[str, Any]] = []
        group_empty_count = 0
        for fragment, _tensor, start, end, length in ordered:
            item = {
                "fragment_id": fragment.fragment_id,
                "node_id": fragment.node_id,
                "start": start,
                "end": end,
                "length": length,
                "status": "empty" if length == 0 else "filled",
            }
            group_coverage.append(item)
            if length == 0:
                group_empty_count += 1
                empty_fragment_count += 1
                continue
            if start != cursor:
                raise ShardOrderError(
                    f"core {group_key[1]} shard {fragment.fragment_id} interval "
                    f"[{start},{end}) does not continue at {cursor}; "
                    "overlap, gap, or swapped shard order"
                )
            cursor = end

        inferred_dimension = max((item[3] for item in ordered), default=0)
        remapped = False
        if dimensions is not None:
            global_dimensions = tuple(int(value) for value in dimensions)
            if (
                declared_dimension is not None
                and 0 <= declared_dimension < len(global_dimensions)
                and global_dimensions[declared_dimension] == inferred_dimension
            ):
                dimension_index = declared_dimension
            else:
                matches = [
                    index for index, value in enumerate(global_dimensions)
                    if value == inferred_dimension
                ]
                if len(matches) == 1:
                    dimension_index = matches[0]
                    remapped = declared_dimension != dimension_index
                elif declared_dimension is not None and (
                    0 <= declared_dimension < len(global_dimensions)
                ):
                    dimension_index = declared_dimension
                    remapped = True
                else:
                    raise CoreIdentityError(
                        f"cannot map core group {group_key} with middle dimension "
                        f"{inferred_dimension} to unique global dimension"
                    )
            dimension = global_dimensions[dimension_index]
            if cursor != dimension:
                raise ShardOrderError(
                    f"core {group_key[1]} covers {cursor} coordinates but global "
                    f"dimension {dimension_index} has length {dimension}; tail is missing"
                )
        else:
            dimension = inferred_dimension
            dimension_index = (
                declared_dimension if declared_dimension is not None else len(dimension_by_core)
            )

        if ranks is not None:
            rank_values = tuple(int(value) for value in ranks)
            expected_shape = (
                rank_values[dimension_index],
                dimension,
                rank_values[dimension_index + 1],
            )
            if (left_rank, dimension, right_rank) != expected_shape:
                raise CoreIdentityError(
                    f"core {group_key[1]} shape {(left_rank, dimension, right_rank)} "
                    f"does not match rank contract {expected_shape}; "
                    "core identity or gradient rank was swapped"
                )

        if native and NATIVE_AVAILABLE:
            core_tensor = assemble_core_native(
                left_rank,
                dimension,
                right_rank,
                [item[1] for item in ordered],
                [item[2] for item in ordered],
                [item[4] for item in ordered],
            )
        else:
            core_tensor = _assemble_core_python(left_rank, dimension, right_rank, ordered)

        core_id = str(entries[0][0].core_id or group_key[1])
        canonical_id = f"core-{dimension_index:02d}"
        notes: list[str] = []
        if remapped:
            notes.append(
                f"declared dimension {declared_dimension} remapped to canonical {dimension_index}"
            )
        if input_order != canonical_order:
            notes.append("canonical order determined by dimension ranges")
        if group_empty_count:
            notes.append(f"retained {group_empty_count} zero-length fragment(s)")
        if dimension_names is not None and dimension_index < len(dimension_names):
            dimension_name = dimension_names[dimension_index]
        else:
            dimension_name = None

        identity = CoreIdentity(
            core_id=core_id,
            canonical_id=canonical_id,
            dimension_index=dimension_index,
            dimension_name=dimension_name,
            dimension_range=(0, dimension),
            shape=(left_rank, dimension, right_rank),
            rank_left=left_rank,
            rank_right=right_rank,
            ordered_fragment_ids=tuple(canonical_order),
            ordered_node_ids=tuple(item[0].node_id for item in ordered),
            shard_ranges=tuple((item[2], item[3]) for item in ordered),
            declared_dimension_index=declared_dimension,
            identity_remapped=remapped,
            notes=tuple(notes),
        )
        assembled_cores.append(AssembledCore(identity, core_tensor, tuple(canonical_order)))
        dimension_by_core[str(group_key[1])] = dimension_index
        canonical_fragment_order.extend(canonical_order)
        coverage_report.extend(
            {"core_id": core_id, "dimension_index": dimension_index, **item}
            for item in group_coverage
        )

    dimension_indices = [core.identity.dimension_index for core in assembled_cores]
    if len(set(dimension_indices)) != len(dimension_indices):
        raise CoreIdentityError("multiple cores map to the same dimension index")
    assembled_cores.sort(key=lambda core: core.identity.dimension_index)
    canonical_dimension_order = [
        core.identity.dimension_index for core in assembled_cores
    ]
    canonical_fragment_order = [
        fragment_id
        for core in assembled_cores
        for fragment_id in core.identity.ordered_fragment_ids
    ]
    coverage_report.sort(
        key=lambda item: (
            item["dimension_index"], item["start"], item["fragment_id"]
        )
    )

    if dimensions is not None:
        global_dimensions = tuple(int(value) for value in dimensions)
        missing = [
            index for index in range(len(global_dimensions))
            if index not in dimension_indices
        ]
        if missing and require_all_dimensions:
            raise CoreIdentityError(f"no assembled core for dimensions {missing}")
        if any(index >= len(global_dimensions) for index in dimension_indices):
            raise CoreIdentityError("assembled core has a dimension index outside dimensions")

    singleton_dimensions = [
        index for index, dimension in enumerate(dimensions or []) if int(dimension) == 1
    ]
    order = OrderReport(
        ok=True,
        canonical_dimension_order=canonical_dimension_order,
        fragment_order=canonical_fragment_order,
        coverage=coverage_report,
        empty_fragments_retained=empty_fragment_count,
        singleton_dimensions=singleton_dimensions,
        reordered_groups=reordered_groups,
        warnings=warnings,
    )
    return assembled_cores, order
