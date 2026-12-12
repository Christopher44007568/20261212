"""High-level Tensor Train reconstruction and gradient entry points."""

from __future__ import annotations

import array
import time
from typing import Any, Mapping, Sequence

from .errors import CoreIdentityError, NonFiniteCoreError
from .model import (
    CoreIdentity,
    CoreReport,
    GradientReport,
    OrderReport,
    ReconstructionResult,
)
from .native import NATIVE_AVAILABLE, gradients_native, reconstruct_native, scan_finite_native
from .reference import gradients_python, reconstruct_python, validate_tt_shapes
from .sharding import assemble_sharded_cores, fragments_from_nodes
from .sharding import ShardFragment
from .tensor import Tensor, as_tensor, product

VALID_NAN_POLICIES = ("isolate", "quarantine", "propagate", "strict")


def _finite_report(tensor: Tensor) -> dict[str, Any]:
    if NATIVE_AVAILABLE:
        try:
            report = scan_finite_native(tensor)
            report["finite"] = report["nan_count"] == 0 and report["inf_count"] == 0
            return report
        except Exception:
            return tensor.finite_report()
    return tensor.finite_report()


def _canonicalize_cores(
    cores: Sequence[Any],
    dimensions: Sequence[int] | None,
    ranks: Sequence[int] | None,
) -> tuple[list[Tensor], tuple[int, ...], tuple[int, ...]]:
    if cores is None or len(cores) == 0:
        raise ValueError("at least one TT core is required")

    converted: list[Tensor] = []
    inferred_dims: list[int] = []
    inferred_ranks: list[int] = [1]
    for index, core in enumerate(cores):
        if dimensions is not None and ranks is not None:
            shape = (
                int(ranks[index]),
                int(dimensions[index]),
                int(ranks[index + 1]),
            )
            tensor = as_tensor(core, shape=shape, name=f"core-{index}")
        else:
            tensor = as_tensor(core, name=f"core-{index}")
            if tensor.ndim != 3:
                raise CoreIdentityError(
                    f"core {index} must have shape (left_rank, dimension, right_rank), "
                    f"got {tensor.shape}"
                )
            inferred_dims.append(tensor.shape[1])
            inferred_ranks.append(tensor.shape[2])
        converted.append(tensor)

    if dimensions is None:
        dimensions = tuple(inferred_dims)
    else:
        dimensions = tuple(int(value) for value in dimensions)

    if ranks is None:
        ranks = tuple(inferred_ranks)
        if converted[0].shape[0] != 1:
            raise CoreIdentityError("first TT core must have left boundary rank 1")
        if converted[-1].shape[2] != 1:
            raise CoreIdentityError("last TT core must have right boundary rank 1")
    else:
        ranks = tuple(int(value) for value in ranks)

    if len(dimensions) != len(converted):
        raise CoreIdentityError("dimension count must equal core count")
    if len(ranks) != len(converted) + 1:
        raise CoreIdentityError("rank list must have m+1 entries")

    validate_tt_shapes(dimensions, ranks, converted)
    for index in range(len(converted) - 1):
        if ranks[index + 1] != converted[index].shape[2]:
            raise CoreIdentityError(f"bond rank after core {index} is inconsistent")
        if ranks[index + 1] != converted[index + 1].shape[0]:
            raise CoreIdentityError(f"bond rank before core {index + 1} is inconsistent")
    return converted, dimensions, ranks


def _direct_identities(
    dimensions: tuple[int, ...],
    ranks: tuple[int, ...],
    core_ids: Sequence[str] | None,
    dimension_names: Sequence[str | None] | None,
) -> list[CoreIdentity]:
    identities = []
    for index, dimension in enumerate(dimensions):
        core_id = str(core_ids[index]) if core_ids is not None else f"core-{index:02d}"
        identities.append(CoreIdentity(
            core_id=core_id,
            canonical_id=f"core-{index:02d}",
            dimension_index=index,
            dimension_name=(
                dimension_names[index]
                if dimension_names is not None and index < len(dimension_names)
                else None
            ),
            dimension_range=(0, dimension),
            shape=(ranks[index], dimension, ranks[index + 1]),
            rank_left=ranks[index],
            rank_right=ranks[index + 1],
            ordered_fragment_ids=(core_id,),
            ordered_node_ids=(None,),
            shard_ranges=((0, dimension),),
            notes=("canonical dense TT core",),
        ))
    return identities


def _run_math(
    identities: Sequence[CoreIdentity],
    cores: Sequence[Tensor],
    dimensions: tuple[int, ...],
    ranks: tuple[int, ...],
    upstream_grad: Any,
    *,
    nan_policy: str,
    compute_gradients: bool,
    use_native: bool,
    order: OrderReport,
    assembly_stats: dict[str, Any] | None = None,
) -> ReconstructionResult:
    if nan_policy not in VALID_NAN_POLICIES:
        raise ValueError(f"nan_policy must be one of {VALID_NAN_POLICIES}")
    isolate = nan_policy in ("isolate", "quarantine")
    kernel_name = "c11" if use_native and NATIVE_AVAILABLE else "python"
    warnings: list[str] = []

    core_reports: list[CoreReport] = []
    for identity, core in zip(identities, cores):
        report = _finite_report(core)
        if nan_policy == "strict" and not report["finite"]:
            raise NonFiniteCoreError(
                f"core {identity.core_id} contains NaN/Inf: {report}"
            )
        if not report["finite"] and nan_policy == "propagate":
            warnings.append(
                f"core {identity.core_id} has non-finite values; IEEE propagation is enabled"
            )
        core_reports.append(CoreReport(identity=identity, tensor=core, finite_report=report))

    if upstream_grad is None:
        upstream = Tensor(
            array.array("d", [1.0]) * product(dimensions), dimensions
        )
        upstream_source = "ones: derivative of sum(reconstructed_tensor)"
    else:
        upstream = as_tensor(upstream_grad, shape=dimensions, name="upstream_grad")
        upstream_source = "caller-provided upstream gradient"
    upstream_report = _finite_report(upstream)
    if not upstream_report["finite"] and isolate:
        warnings.append("non-finite upstream entries are quarantined to zero")

    started = time.perf_counter()
    if kernel_name == "c11":
        tensor, reconstruct_work = reconstruct_native(
            dimensions, ranks, cores, isolate_nonfinite=isolate
        )
    else:
        tensor = reconstruct_python(
            dimensions, ranks, cores, isolate_nonfinite=isolate
        )
        reconstruct_work = 0
    forward_seconds = time.perf_counter() - started

    gradient_reports: list[GradientReport] = []
    gradient_work = 0
    backward_seconds = 0.0
    if compute_gradients:
        started = time.perf_counter()
        if kernel_name == "c11":
            gradient_tensors, gradient_work = gradients_native(
                dimensions, ranks, cores, upstream, isolate_nonfinite=isolate
            )
        else:
            gradient_tensors = gradients_python(
                dimensions, ranks, cores, upstream, isolate_nonfinite=isolate
            )
        backward_seconds = time.perf_counter() - started
        for identity, gradient in zip(identities, gradient_tensors):
            gradient_reports.append(
                GradientReport(
                    identity=identity,
                    tensor=gradient,
                    finite_report=_finite_report(gradient),
                )
            )

    output_bytes = tensor.nbytes
    auxiliary_bytes = max(reconstruct_work, gradient_work)
    stats = {
        "kernel": kernel_name,
        "native_available": NATIVE_AVAILABLE,
        "upstream_source": upstream_source,
        "element_count": tensor.size,
        "output_bytes": output_bytes,
        "core_parameter_count": sum(core.size for core in cores),
        "core_bytes": sum(core.nbytes for core in cores),
        "gradient_parameter_count": sum(g.tensor.size for g in gradient_reports),
        "gradient_bytes": sum(g.tensor.nbytes for g in gradient_reports),
        "native_scratch_bytes": auxiliary_bytes,
        "auxiliary_bytes": auxiliary_bytes,
        "auxiliary_ratio_to_output": (
            auxiliary_bytes / output_bytes if output_bytes else 0.0
        ),
        "forward_seconds": forward_seconds,
        "backward_seconds": backward_seconds,
        "elapsed_seconds": forward_seconds + backward_seconds,
        "elements_per_second_forward": (
            tensor.size / forward_seconds if forward_seconds > 0 else None
        ),
        "elements_per_second_full": (
            tensor.size / (forward_seconds + backward_seconds)
            if forward_seconds + backward_seconds > 0 else None
        ),
        "assembly": assembly_stats or {},
        "upstream_finite_report": upstream_report,
    }
    if not NATIVE_AVAILABLE and use_native:
        warnings.append("native kernel unavailable; using pure-Python fallback")

    return ReconstructionResult(
        tensor=tensor,
        cores=core_reports,
        gradients=gradient_reports,
        order=order,
        stats=stats,
        warnings=warnings,
        nan_policy=nan_policy,
    )


def reconstruct_tt(
    cores: Sequence[Any],
    dimensions: Sequence[int] | None = None,
    ranks: Sequence[int] | None = None,
    upstream_grad: Any = None,
    *,
    core_ids: Sequence[str] | None = None,
    dimension_names: Sequence[str | None] | None = None,
    nan_policy: str = "isolate",
    compute_gradients: bool = True,
    use_native: bool = True,
) -> ReconstructionResult:
    canonical_cores, dims, rank_values = _canonicalize_cores(cores, dimensions, ranks)
    identities = _direct_identities(dims, rank_values, core_ids, dimension_names)
    order = OrderReport(
        ok=True,
        canonical_dimension_order=list(range(len(dims))),
        fragment_order=[identity.canonical_id for identity in identities],
        coverage=[
            {"core_id": identity.core_id, "dimension_index": index,
             "start": 0, "end": dims[index], "length": dims[index],
             "status": "whole"}
            for index, identity in enumerate(identities)
        ],
        empty_fragments_retained=sum(1 for dimension in dims if dimension == 0),
        singleton_dimensions=[index for index, dimension in enumerate(dims) if dimension == 1],
        reordered_groups=[],
    )
    return _run_math(
        identities, canonical_cores, dims, rank_values, upstream_grad,
        nan_policy=nan_policy,
        compute_gradients=compute_gradients,
        use_native=use_native,
        order=order,
    )


def reconstruct_sharded(
    fragments: Sequence[Any] | None = None,
    nodes: Sequence[Mapping[str, Any]] | None = None,
    dimensions: Sequence[int] | None = None,
    ranks: Sequence[int] | None = None,
    upstream_grad: Any = None,
    *,
    dimension_names: Sequence[str | None] | None = None,
    nan_policy: str = "isolate",
    compute_gradients: bool = True,
    use_native: bool = True,
    base_cores: Sequence[Any] | None = None,
    core_ids: Sequence[str] | None = None,
) -> ReconstructionResult:
    fragment_list: list[Any] = list(fragments or [])
    if nodes:
        fragment_list.extend(fragments_from_nodes(nodes))
    if not fragment_list:
        raise ValueError("at least one shard fragment or node is required")

    assembled, order = assemble_sharded_cores(
        fragment_list,
        dimensions=dimensions,
        ranks=ranks,
        dimension_names=dimension_names,
        native=use_native,
        require_all_dimensions=base_cores is None,
    )
    assembly_stats = {
        "fragment_count": len(order.fragment_order),
        "reordered_groups": order.reordered_groups,
        "empty_fragments_retained": order.empty_fragments_retained,
    }

    if base_cores is not None:
        canonical_cores, dims, rank_values = _canonicalize_cores(
            base_cores, dimensions, ranks
        )
        identities = _direct_identities(
            dims, rank_values, core_ids, dimension_names
        )
        cores = list(canonical_cores)
        replaced = set()
        for assembled_core in assembled:
            index = assembled_core.identity.dimension_index
            cores[index] = assembled_core.tensor
            identities[index] = assembled_core.identity
            replaced.add(index)

        canonical_fragment_order: list[str] = []
        coverage = list(order.coverage)
        empty_count = order.empty_fragments_retained
        for index, identity in enumerate(identities):
            if index in replaced:
                canonical_fragment_order.extend(identity.ordered_fragment_ids)
            else:
                canonical_fragment_order.append(identity.core_id)
                coverage.append({
                    "core_id": identity.core_id,
                    "dimension_index": index,
                    "start": 0,
                    "end": dims[index],
                    "length": dims[index],
                    "status": "whole",
                })
                if dims[index] == 0:
                    empty_count += 1

        order = OrderReport(
            ok=True,
            canonical_dimension_order=list(range(len(dims))),
            fragment_order=canonical_fragment_order,
            coverage=coverage,
            empty_fragments_retained=empty_count,
            singleton_dimensions=[
                index for index, dimension in enumerate(dims) if dimension == 1
            ],
            reordered_groups=order.reordered_groups,
            warnings=list(order.warnings),
        )
        assembly_stats["replaced_dimensions"] = sorted(replaced)
        identities = list(identities)
    else:
        dims = tuple(core.identity.shape[1] for core in assembled)
        rank_values = [assembled[0].identity.rank_left]
        rank_values.extend(core.identity.rank_right for core in assembled)
        for index in range(len(assembled) - 1):
            if assembled[index].identity.rank_right != assembled[index + 1].identity.rank_left:
                raise CoreIdentityError("assembled TT bond ranks are not contiguous")
        identities = [core.identity for core in assembled]
        cores = [core.tensor for core in assembled]

    return _run_math(
        identities,
        cores,
        dims,
        tuple(rank_values),
        upstream_grad,
        nan_policy=nan_policy,
        compute_gradients=compute_gradients,
        use_native=use_native,
        order=order,
        assembly_stats=assembly_stats,
    )


def reconstruct_train_tensor(
    input_data: Any = None,
    dimensions: Sequence[int] | None = None,
    ranks: Sequence[int] | None = None,
    upstream_grad: Any = None,
    *,
    cores: Sequence[Any] | None = None,
    fragments: Sequence[Any] | None = None,
    nodes: Sequence[Mapping[str, Any]] | None = None,
    core_ids: Sequence[str] | None = None,
    dimension_names: Sequence[str | None] | None = None,
    nan_policy: str = "isolate",
    compute_gradients: bool = True,
    use_native: bool = True,
) -> ReconstructionResult:
    """Canonical entry point for dense TT cores or non-divisible shards."""
    if isinstance(input_data, Mapping):
        dimensions = dimensions or input_data.get("dimensions")
        ranks = ranks or input_data.get("ranks")
        dimension_names = dimension_names or input_data.get("dimension_names")
        upstream_grad = upstream_grad if upstream_grad is not None else input_data.get("upstream_grad")
        cores = cores if cores is not None else input_data.get("cores")
        fragments = fragments if fragments is not None else input_data.get("fragments")
        nodes = nodes if nodes is not None else input_data.get("nodes")

    if fragments is not None or nodes is not None:
        return reconstruct_sharded(
            fragments=fragments,
            nodes=nodes,
            dimensions=dimensions,
            ranks=ranks,
            upstream_grad=upstream_grad,
            dimension_names=dimension_names,
            nan_policy=nan_policy,
            compute_gradients=compute_gradients,
            use_native=use_native,
            base_cores=cores,
            core_ids=core_ids,
        )

    if cores is None and isinstance(input_data, Sequence) and not isinstance(input_data, (str, bytes)):
        looks_like_fragments = bool(input_data) and all(
            isinstance(item, ShardFragment)
            or (
                isinstance(item, Mapping)
                and any(key in item for key in ("fragment_id", "shard_id", "start", "end", "range"))
            )
            for item in input_data
        )
        if looks_like_fragments:
            fragments = input_data
            return reconstruct_sharded(
                fragments=fragments,
                dimensions=dimensions,
                ranks=ranks,
                upstream_grad=upstream_grad,
                dimension_names=dimension_names,
                nan_policy=nan_policy,
                compute_gradients=compute_gradients,
                use_native=use_native,
                base_cores=cores,
                core_ids=core_ids,
            )
        cores = input_data
    if cores is None:
        raise ValueError(
            "provide cores, fragments/nodes, or a mapping with cores/fragments/nodes"
        )
    return reconstruct_tt(
        cores,
        dimensions=dimensions,
        ranks=ranks,
        upstream_grad=upstream_grad,
        core_ids=core_ids,
        dimension_names=dimension_names,
        nan_policy=nan_policy,
        compute_gradients=compute_gradients,
        use_native=use_native,
    )


# Concise aliases for callers that prefer the mathematical name.
reconstruct = reconstruct_train_tensor
tt_reconstruct = reconstruct_train_tensor
reconstruct_tensor_train = reconstruct_train_tensor
