"""ctypes binding for the small PMF C kernel."""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

from .errors import NativeKernelError


PACKAGE_DIR = Path(__file__).resolve().parent
NATIVE_DIR = PACKAGE_DIR / "native"
LIBRARY_PATH = NATIVE_DIR / "libpmf_core.so"
SOURCE_PATHS = [NATIVE_DIR / "pmf_core.c", NATIVE_DIR / "pmf_fast.c"]
BUILD_TMP_DIR = PACKAGE_DIR.parent / ".build-tmp"


class PMFUpdateInfo(ctypes.Structure):
    _fields_ = [
        ("score_before", ctypes.c_double),
        ("score_after", ctypes.c_double),
        ("residual", ctypes.c_double),
        ("user_factor_norm_before", ctypes.c_double),
        ("item_factor_norm_before", ctypes.c_double),
        ("user_version", ctypes.c_long),
        ("item_version", ctypes.c_long),
        ("user_count", ctypes.c_int),
        ("item_count", ctypes.c_int),
    ]


def build_native_library() -> Path:
    """Compile the bundled C kernel when the shared object is absent."""

    BUILD_TMP_DIR.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["TMPDIR"] = str(BUILD_TMP_DIR)
    command = [
        "gcc",
        "-O3",
        "-std=c11",
        "-fPIC",
        "-shared",
        "-Wall",
        "-Wextra",
        *[str(source) for source in SOURCE_PATHS],
        "-o",
        str(LIBRARY_PATH),
        "-lm",
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, env=environment)
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise NativeKernelError(f"failed to build PMF native kernel: {detail}") from exc
    return LIBRARY_PATH


def load_native_library() -> ctypes.CDLL:
    path = LIBRARY_PATH if LIBRARY_PATH.exists() else build_native_library()
    try:
        library = ctypes.CDLL(str(path))
    except OSError as exc:
        raise NativeKernelError(f"cannot load PMF native kernel {path}: {exc}") from exc

    library.pmf_engine_create.argtypes = [ctypes.c_int]
    library.pmf_engine_create.restype = ctypes.c_void_p
    library.pmf_engine_destroy.argtypes = [ctypes.c_void_p]
    library.pmf_engine_destroy.restype = None
    library.pmf_user_count.argtypes = [ctypes.c_void_p]
    library.pmf_user_count.restype = ctypes.c_int
    library.pmf_item_count.argtypes = [ctypes.c_void_p]
    library.pmf_item_count.restype = ctypes.c_int
    factor_pointer = ctypes.POINTER(ctypes.c_double)
    library.pmf_add_user.argtypes = [
        ctypes.c_void_p,
        factor_pointer,
        ctypes.c_double,
        ctypes.c_long,
        ctypes.c_long,
    ]
    library.pmf_add_user.restype = ctypes.c_int
    library.pmf_add_item.argtypes = [
        ctypes.c_void_p,
        factor_pointer,
        ctypes.c_double,
        ctypes.c_long,
        ctypes.c_long,
    ]
    library.pmf_add_item.restype = ctypes.c_int
    library.pmf_get_user_state.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        factor_pointer,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_long),
        ctypes.POINTER(ctypes.c_long),
    ]
    library.pmf_get_user_state.restype = ctypes.c_int
    library.pmf_get_item_state.argtypes = library.pmf_get_user_state.argtypes
    library.pmf_get_item_state.restype = ctypes.c_int
    library.pmf_predict.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
    ]
    library.pmf_predict.restype = ctypes.c_int
    library.pmf_update.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(PMFUpdateInfo),
        factor_pointer,
        factor_pointer,
    ]
    library.pmf_update.restype = ctypes.c_int
    library.pmf_objective.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        factor_pointer,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    library.pmf_objective.restype = ctypes.c_int
    library.pmf_regularization.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    library.pmf_regularization.restype = ctypes.c_int
    library.pmf_update_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        factor_pointer,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(PMFUpdateInfo),
    ]
    library.pmf_update_batch.restype = ctypes.c_int
    return library


class NativeKernel:
    """Object-oriented wrapper around the C engine handle."""

    backend = "c11"

    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.library = load_native_library()
        self.handle = self.library.pmf_engine_create(rank)
        if not self.handle:
            raise NativeKernelError("pmf_engine_create failed")

    def close(self) -> None:
        if self.handle:
            self.library.pmf_engine_destroy(self.handle)
            self.handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @property
    def user_count(self) -> int:
        return int(self.library.pmf_user_count(self.handle))

    @property
    def item_count(self) -> int:
        return int(self.library.pmf_item_count(self.handle))

    def add_user(self, factors: list[float], bias: float, version: int, update_count: int) -> int:
        array = (ctypes.c_double * self.rank)(*factors)
        index = self.library.pmf_add_user(
            self.handle, array, float(bias), int(version), int(update_count)
        )
        if index < 0:
            raise NativeKernelError(f"pmf_add_user failed with status {index}")
        return int(index)

    def add_item(self, factors: list[float], bias: float, version: int, update_count: int) -> int:
        array = (ctypes.c_double * self.rank)(*factors)
        index = self.library.pmf_add_item(
            self.handle, array, float(bias), int(version), int(update_count)
        )
        if index < 0:
            raise NativeKernelError(f"pmf_add_item failed with status {index}")
        return int(index)

    def get_user(self, index: int) -> tuple[list[float], float, int, int]:
        factors = (ctypes.c_double * self.rank)()
        bias = ctypes.c_double()
        version = ctypes.c_long()
        update_count = ctypes.c_long()
        status = self.library.pmf_get_user_state(
            self.handle, index, factors, ctypes.byref(bias),
            ctypes.byref(version), ctypes.byref(update_count),
        )
        if status != 0:
            raise NativeKernelError(f"pmf_get_user_state failed: {status}")
        return list(factors), float(bias.value), int(version.value), int(update_count.value)

    def get_item(self, index: int) -> tuple[list[float], float, int, int]:
        factors = (ctypes.c_double * self.rank)()
        bias = ctypes.c_double()
        version = ctypes.c_long()
        update_count = ctypes.c_long()
        status = self.library.pmf_get_item_state(
            self.handle, index, factors, ctypes.byref(bias),
            ctypes.byref(version), ctypes.byref(update_count),
        )
        if status != 0:
            raise NativeKernelError(f"pmf_get_item_state failed: {status}")
        return list(factors), float(bias.value), int(version.value), int(update_count.value)

    def predict(self, user_index: int, item_index: int, global_mean: float) -> float:
        score = ctypes.c_double()
        status = self.library.pmf_predict(
            self.handle, user_index, item_index, float(global_mean), ctypes.byref(score)
        )
        if status != 0:
            raise NativeKernelError(f"pmf_predict failed: {status}")
        return float(score.value)

    def update(
        self,
        user_index: int,
        item_index: int,
        rating: float,
        global_mean: float,
        learning_rate: float,
        factor_regularization: float,
        bias_regularization: float,
        *,
        return_factors: bool = False,
    ) -> tuple[PMFUpdateInfo, list[float] | None, list[float] | None]:
        info = PMFUpdateInfo()
        user_after = (ctypes.c_double * self.rank)() if return_factors else None
        item_after = (ctypes.c_double * self.rank)() if return_factors else None
        status = self.library.pmf_update(
            self.handle,
            user_index,
            item_index,
            float(rating),
            float(global_mean),
            float(learning_rate),
            float(factor_regularization),
            float(bias_regularization),
            ctypes.byref(info),
            user_after,
            item_after,
        )
        if status != 0:
            raise NativeKernelError(f"pmf_update failed: {status}")
        return (
            info,
            list(user_after) if user_after is not None else None,
            list(item_after) if item_after is not None else None,
        )

    def objective(
        self,
        records: list[tuple[int, int, float]],
        global_mean: float,
        factor_regularization: float,
        bias_regularization: float,
    ) -> tuple[float, float, float, float]:
        count = len(records)
        user_array = (ctypes.c_int * count)(*(record[0] for record in records)) if count else None
        item_array = (ctypes.c_int * count)(*(record[1] for record in records)) if count else None
        rating_array = (ctypes.c_double * count)(*(record[2] for record in records)) if count else None
        data_loss = ctypes.c_double()
        factor_reg = ctypes.c_double()
        bias_reg = ctypes.c_double()
        total = ctypes.c_double()
        status = self.library.pmf_objective(
            self.handle, user_array, item_array, rating_array, count,
            float(global_mean), float(factor_regularization), float(bias_regularization),
            ctypes.byref(data_loss), ctypes.byref(factor_reg),
            ctypes.byref(bias_reg), ctypes.byref(total),
        )
        if status != 0:
            raise NativeKernelError(f"pmf_objective failed: {status}")
        return data_loss.value, factor_reg.value, bias_reg.value, total.value

    def regularization(
        self, factor_regularization: float, bias_regularization: float
    ) -> tuple[float, float, float]:
        factor_reg = ctypes.c_double()
        bias_reg = ctypes.c_double()
        total_reg = ctypes.c_double()
        status = self.library.pmf_regularization(
            self.handle,
            float(factor_regularization),
            float(bias_regularization),
            ctypes.byref(factor_reg),
            ctypes.byref(bias_reg),
            ctypes.byref(total_reg),
        )
        if status != 0:
            raise NativeKernelError(f"pmf_regularization failed: {status}")
        return factor_reg.value, bias_reg.value, total_reg.value
