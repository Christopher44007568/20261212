"""Tensor Train reconstruction for unevenly sharded training tensors.

Public entry points:

* :func:`reconstruct_train_tensor` -- dense cores or sharded fragments.
* :func:`reconstruct_tt` -- canonical ordered TT cores.
* :func:`reconstruct_sharded` -- assemble non-divisible node shards first.
* :func:`assemble_sharded_cores` -- identity/range/order normalization only.
"""

from __future__ import annotations

from .engine import (
    reconstruct_sharded,
    reconstruct_tt,
    reconstruct_train_tensor,
    reconstruct,
    tt_reconstruct,
    reconstruct_tensor_train,
)
from .model import (
    CoreIdentity,
    CoreReport,
    GradientReport,
    OrderReport,
    ReconstructionResult,
)
from .sharding import (
    ShardFragment,
    contiguous_ranges,
    fragments_from_nodes,
    slice_core_into_fragments,
    assemble_sharded_cores,
)
from .tensor import Tensor, as_tensor
from .errors import (
    TTRecoverError,
    ShardOrderError,
    CoreIdentityError,
    GradientShapeError,
    NonFiniteCoreError,
)

__version__ = "0.1.0"

__all__ = [
    "reconstruct_train_tensor",
    "reconstruct_tt",
    "reconstruct_sharded",
    "reconstruct",
    "tt_reconstruct",
    "reconstruct_tensor_train",
    "assemble_sharded_cores",
    "contiguous_ranges",
    "fragments_from_nodes",
    "slice_core_into_fragments",
    "ShardFragment",
    "CoreIdentity",
    "CoreReport",
    "GradientReport",
    "OrderReport",
    "ReconstructionResult",
    "Tensor",
    "as_tensor",
    "TTRecoverError",
    "ShardOrderError",
    "CoreIdentityError",
    "GradientShapeError",
    "NonFiniteCoreError",
    "__version__",
]
