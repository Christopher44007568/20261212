#!/usr/bin/env python3
"""Small ctypes wrapper around the strict C ULEB128/u64 codec."""

from __future__ import annotations

import ctypes
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parent
LIBRARY_PATH = ROOT / "build" / "libuvvar.so"

STATUS_NAMES = {
    0: "ok",
    1: "truncated_tail",
    2: "non_canonical",
    3: "too_long",
    4: "value_overflow",
    5: "invalid_argument",
    6: "output_too_small",
}


class _Record(ctypes.Structure):
    _fields_ = [
        ("value", ctypes.c_uint64),
        ("start", ctypes.c_size_t),
        ("end", ctypes.c_size_t),
        ("length", ctypes.c_uint32),
        ("canonical", ctypes.c_uint8),
    ]


class _Report(ctypes.Structure):
    _fields_ = [
        ("accepted", ctypes.c_size_t),
        ("consumed", ctypes.c_size_t),
        ("first_bad_offset", ctypes.c_size_t),
        ("first_bad_start", ctypes.c_size_t),
        ("status", ctypes.c_int),
        ("error_kind", ctypes.c_int),
    ]


@dataclass(frozen=True)
class Record:
    value: int
    start: int
    end: int
    length: int
    canonical: bool

    @property
    def range(self) -> tuple[int, int]:
        return (self.start, self.end)

    def to_dict(self) -> dict:
        result = asdict(self)
        result["range"] = [self.start, self.end]
        return result


@dataclass(frozen=True)
class DecodeReport:
    ok: bool
    status: int
    error: str
    accepted: int
    consumed: int
    first_bad_offset: int | None
    first_bad_start: int | None
    records: tuple[Record, ...]

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "status": self.status,
            "error": self.error,
            "accepted": self.accepted,
            "consumed": self.consumed,
            "first_bad_offset": self.first_bad_offset,
            "first_bad_start": self.first_bad_start,
            "records": [record.to_dict() for record in self.records],
        }


def _load_library() -> ctypes.CDLL:
    if not LIBRARY_PATH.exists():
        raise RuntimeError(f"missing {LIBRARY_PATH}; run make first")
    library = ctypes.CDLL(str(LIBRARY_PATH))
    library.uvvar_encoded_batch_length.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
    ]
    library.uvvar_encoded_batch_length.restype = ctypes.c_size_t
    library.uvvar_encode_batch.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    library.uvvar_encode_batch.restype = ctypes.c_int
    library.uvvar_decode_batch_records.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(_Record),
        ctypes.c_size_t,
        ctypes.POINTER(_Report),
    ]
    library.uvvar_decode_batch_records.restype = ctypes.c_int
    return library


LIB = _load_library()
NO_OFFSET = ctypes.c_size_t(-1).value


def encode(values: Sequence[int]) -> bytes:
    """Encode uint64 values as canonical unsigned LEB128."""
    values = list(values)
    if any(not isinstance(value, int) or isinstance(value, bool) for value in values):
        raise TypeError("values must be integers")
    if any(value < 0 or value > 0xFFFFFFFFFFFFFFFF for value in values):
        raise ValueError("values must fit in uint64")

    count = len(values)
    array = (ctypes.c_uint64 * max(1, count))(*values) if count else (ctypes.c_uint64 * 0)()
    required = LIB.uvvar_encoded_batch_length(array, count)
    output = (ctypes.c_uint8 * max(1, required))()
    written = ctypes.c_size_t(0)
    status = LIB.uvvar_encode_batch(array, count, output, required, ctypes.byref(written))
    if status != 0:
        raise ValueError(f"encode failed: {STATUS_NAMES.get(status, status)}")
    return bytes(output[: written.value])


def decode(data: bytes) -> DecodeReport:
    """Strictly decode a complete canonical ULEB128 batch."""
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("data must be bytes")
    data = bytes(data)
    size = len(data)
    buffer = (ctypes.c_uint8 * max(1, size))()
    if size:
        ctypes.memmove(buffer, data, size)
    records_array = (_Record * max(1, size))()
    report = _Report()
    status = LIB.uvvar_decode_batch_records(
        buffer, size, records_array, size, ctypes.byref(report)
    )

    records = tuple(
        Record(
            value=int(records_array[index].value),
            start=int(records_array[index].start),
            end=int(records_array[index].end),
            length=int(records_array[index].length),
            canonical=bool(records_array[index].canonical),
        )
        for index in range(int(report.accepted))
    )
    return DecodeReport(
        ok=status == 0,
        status=int(status),
        error=STATUS_NAMES.get(int(status), "unknown"),
        accepted=int(report.accepted),
        consumed=int(report.consumed),
        first_bad_offset=None if report.first_bad_offset == NO_OFFSET else int(report.first_bad_offset),
        first_bad_start=None if report.first_bad_start == NO_OFFSET else int(report.first_bad_start),
        records=records,
    )


def main(argv: Sequence[str] | None = None) -> int:
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) == 2 and args[0] == "decode-json":
        report = decode(Path(args[1]).read_bytes())
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.ok else 1
    if len(args) == 2 and args[0] == "encode-json":
        values = json.loads(Path(args[1]).read_text())
        print(encode(values).hex())
        return 0
    print("usage: python3 uvvar_codec.py {encode-json values.json | decode-json stream.uv}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
