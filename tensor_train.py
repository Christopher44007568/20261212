"""Compatibility entry point for the Tensor Train reconstruction package."""

from tt_reconstruct import *  # noqa: F401,F403
from tt_reconstruct import __version__  # noqa: F401
from tt_reconstruct.engine import (  # noqa: F401
    reconstruct_tt,
    reconstruct_sharded,
    reconstruct_train_tensor,
)

reconstruct_tensor_train = reconstruct_train_tensor
