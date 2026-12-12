"""High-throughput native batch ingestion for large rating shards."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import asdict
from typing import Any

from ._native import load_native_library
from .errors import NativeKernelError
from .types import PMFConfig


class FastIngestReport(ctypes.Structure):
    _fields_ = [
        ("received", ctypes.c_long),
        ("accepted", ctypes.c_long),
        ("duplicates", ctypes.c_long),
        ("invalid", ctypes.c_long),
        ("sequence", ctypes.c_long),
        ("user_count", ctypes.c_int),
        ("item_count", ctypes.c_int),
        ("unique_pairs", ctypes.c_int),
        ("global_mean", ctypes.c_double),
    ]


@dataclass(slots=True)
class FastBatchReport:
    received: int
    accepted: int
    duplicates: int
    invalid: int
    sequence: int
    user_count: int
    item_count: int
    unique_pairs: int
    global_mean: float

    @classmethod
    def from_ctypes(cls, report: FastIngestReport) -> "FastBatchReport":
        return cls(
            received=int(report.received),
            accepted=int(report.accepted),
            duplicates=int(report.duplicates),
            invalid=int(report.invalid),
            sequence=int(report.sequence),
            user_count=int(report.user_count),
            item_count=int(report.item_count),
            unique_pairs=int(report.unique_pairs),
            global_mean=float(report.global_mean),
        )

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


class FastPMFKernel:
    """Owns the C hash-table batch trainer."""

    backend = "c11-batch"

    def __init__(self, config: PMFConfig) -> None:
        config.validate()
        self.config = config
        self.library = load_native_library()
        self._bind()
        self.handle = self.library.pmf_fast_create(
            config.rank,
            float(config.learning_rate),
            float(config.factor_regularization),
            float(config.bias_regularization),
            float(config.init_scale),
            ctypes.c_uint64(int(config.seed)),
        )
        if not self.handle:
            raise NativeKernelError("pmf_fast_create failed")

    def _bind(self) -> None:
        lib = self.library
        lib.pmf_fast_create.argtypes = [
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_uint64,
        ]
        lib.pmf_fast_create.restype = ctypes.c_void_p
        lib.pmf_fast_destroy.argtypes = [ctypes.c_void_p]
        lib.pmf_fast_destroy.restype = None
        lib.pmf_fast_ingest_strings.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(FastIngestReport),
        ]
        lib.pmf_fast_ingest_strings.restype = ctypes.c_int
        lib.pmf_fast_user_count.argtypes = [ctypes.c_void_p]
        lib.pmf_fast_user_count.restype = ctypes.c_int
        lib.pmf_fast_item_count.argtypes = [ctypes.c_void_p]
        lib.pmf_fast_item_count.restype = ctypes.c_int
        lib.pmf_fast_user_id.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.pmf_fast_user_id.restype = ctypes.c_char_p
        lib.pmf_fast_item_id.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.pmf_fast_item_id.restype = ctypes.c_char_p
        state_args = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_long),
            ctypes.POINTER(ctypes.c_long),
        ]
        lib.pmf_fast_get_user_state.argtypes = state_args
        lib.pmf_fast_get_user_state.restype = ctypes.c_int
        lib.pmf_fast_get_item_state.argtypes = state_args
        lib.pmf_fast_get_item_state.restype = ctypes.c_int
        lib.pmf_fast_objective.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.pmf_fast_objective.restype = ctypes.c_int

    def close(self) -> None:
        if self.handle:
            self.library.pmf_fast_destroy(self.handle)
            self.handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @property
    def user_count(self) -> int:
        return int(self.library.pmf_fast_user_count(self.handle))

    @property
    def item_count(self) -> int:
        return int(self.library.pmf_fast_item_count(self.handle))

    def ingest(
        self,
        user_ids: Sequence[Any],
        item_ids: Sequence[Any],
        ratings: Sequence[float],
    ) -> FastBatchReport:
        count = len(user_ids)
        if count != len(item_ids) or count != len(ratings):
            raise ValueError("user_ids, item_ids, and ratings must have equal length")
        user_bytes = [str(user_id).encode("utf-8") for user_id in user_ids]
        item_bytes = [str(item_id).encode("utf-8") for item_id in item_ids]
        user_array = (ctypes.c_char_p * count)(*user_bytes) if count else None
        item_array = (ctypes.c_char_p * count)(*item_bytes) if count else None
        rating_array = (ctypes.c_double * count)(*(float(rating) for rating in ratings)) if count else None
        report = FastIngestReport()
        status = self.library.pmf_fast_ingest_strings(
            self.handle,
            count,
            user_array,
            item_array,
            rating_array,
            ctypes.byref(report),
        )
        if status != 0:
            raise NativeKernelError(f"pmf_fast_ingest_strings failed: {status}")
        return FastBatchReport.from_ctypes(report)

    def ingest_bytes(
        self,
        user_ids: Sequence[bytes],
        item_ids: Sequence[bytes],
        ratings: Sequence[float],
    ) -> FastBatchReport:
        """Ingest pre-encoded UTF-8 identifiers to isolate kernel throughput."""

        count = len(user_ids)
        if count != len(item_ids) or count != len(ratings):
            raise ValueError("user_ids, item_ids, and ratings must have equal length")
        user_array = (ctypes.c_char_p * count)(*user_ids) if count else None
        item_array = (ctypes.c_char_p * count)(*item_ids) if count else None
        rating_array = (ctypes.c_double * count)(*(float(rating) for rating in ratings)) if count else None
        report = FastIngestReport()
        status = self.library.pmf_fast_ingest_strings(
            self.handle,
            count,
            user_array,
            item_array,
            rating_array,
            ctypes.byref(report),
        )
        if status != 0:
            raise NativeKernelError(f"pmf_fast_ingest_strings failed: {status}")
        return FastBatchReport.from_ctypes(report)

    def entity_id(self, side: str, index: int) -> str:
        if side == "user":
            raw = self.library.pmf_fast_user_id(self.handle, index)
        else:
            raw = self.library.pmf_fast_item_id(self.handle, index)
        return raw.decode("utf-8") if raw else ""

    def entity_state(self, side: str, index: int) -> tuple[list[float], float, int, int]:
        factors = (ctypes.c_double * self.config.rank)()
        bias = ctypes.c_double()
        version = ctypes.c_long()
        update_count = ctypes.c_long()
        function = (
            self.library.pmf_fast_get_user_state
            if side == "user"
            else self.library.pmf_fast_get_item_state
        )
        status = function(
            self.handle, index, factors, ctypes.byref(bias),
            ctypes.byref(version), ctypes.byref(update_count),
        )
        if status != 0:
            raise NativeKernelError(f"fast entity state failed: {status}")
        return list(factors), float(bias.value), int(version.value), int(update_count.value)

    def objective(self) -> tuple[float, float, float, float]:
        data_loss = ctypes.c_double()
        factor_reg = ctypes.c_double()
        bias_reg = ctypes.c_double()
        total = ctypes.c_double()
        status = self.library.pmf_fast_objective(
            self.handle,
            ctypes.byref(data_loss),
            ctypes.byref(factor_reg),
            ctypes.byref(bias_reg),
            ctypes.byref(total),
        )
        if status != 0:
            raise NativeKernelError("pmf_fast_objective failed")
        return data_loss.value, factor_reg.value, bias_reg.value, total.value


class FastPMFTrainer:
    """Convenience wrapper for bulk shard ingestion."""

    def __init__(self, config: PMFConfig | None = None) -> None:
        self.config = config or PMFConfig()
        self.kernel = FastPMFKernel(self.config)

    def close(self) -> None:
        self.kernel.close()

    def ingest(
        self,
        user_ids: Sequence[Any],
        item_ids: Sequence[Any],
        ratings: Sequence[float],
    ) -> FastBatchReport:
        return self.kernel.ingest(user_ids, item_ids, ratings)

    def ingest_records(self, records: Iterable[tuple[Any, Any, float]]) -> FastBatchReport:
        users: list[Any] = []
        items: list[Any] = []
        ratings: list[float] = []
        for user_id, item_id, rating in records:
            users.append(user_id)
            items.append(item_id)
            ratings.append(float(rating))
        return self.kernel.ingest(users, items, ratings)

    @property
    def counts(self) -> dict[str, int]:
        return {
            "users": self.kernel.user_count,
            "items": self.kernel.item_count,
        }
