"""Minimal ctypes binding for the cubic spline C ABI."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LIBRARY = ROOT / "build" / "libcubicspline.so"

CSPLINE_OK = 0
CSPLINE_EMPTY_INPUT = 1
CSPLINE_TOO_FEW_POINTS = 2
CSPLINE_INVALID_ARGUMENT = 3
CSPLINE_NON_FINITE_INPUT = 4
CSPLINE_UNSORTED_CONTROL_POINTS = 5
CSPLINE_CONFLICTING_DUPLICATE = 6
CSPLINE_NUMERIC_FAILURE = 7
CSPLINE_OUT_OF_MEMORY = 8
CSPLINE_BAD_SERIALIZATION = 9
CSPLINE_IDENTITY_MISMATCH = 10
CSPLINE_INVALID_STATE = 11
CSPLINE_BUFFER_TOO_SMALL = 12

CSPLINE_NATURAL = 0
CSPLINE_CLAMPED = 1

CSPLINE_INTERVAL_ACTIVE = 0
CSPLINE_INTERVAL_EMPTY = 1
CSPLINE_INTERVAL_NONE = 255

CSPLINE_QUERY_INSIDE = 0
CSPLINE_QUERY_LEFT_BOUNDARY = 1
CSPLINE_QUERY_AT_KNOT = 2
CSPLINE_QUERY_RIGHT_BOUNDARY = 3
CSPLINE_QUERY_OUTSIDE = 4


class NativeQuery(ctypes.Structure):
    _fields_ = [
        ("value", ctypes.c_double),
        ("derivative", ctypes.c_double),
        ("left_node", ctypes.c_uint32),
        ("right_node", ctypes.c_uint32),
        ("interval_index", ctypes.c_uint32),
        ("segment_index", ctypes.c_uint32),
        ("interval_state", ctypes.c_uint8),
        ("state", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 2),
    ]


class NativeInterval(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_uint32),
        ("left_node", ctypes.c_uint32),
        ("right_node", ctypes.c_uint32),
        ("segment_index", ctypes.c_uint32),
        ("x0", ctypes.c_double),
        ("x1", ctypes.c_double),
        ("state", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 7),
    ]


def _library_path() -> Path:
    configured = os.environ.get("CUBIC_SPLINE_LIB")
    return Path(configured) if configured else DEFAULT_LIBRARY


def _load_library() -> ctypes.CDLL:
    path = _library_path()
    if not path.exists():
        subprocess.run(["make", "lib"], cwd=ROOT, check=True)
    library = ctypes.CDLL(str(path))

    library.cspline_create.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int),
    ]
    library.cspline_create.restype = ctypes.c_void_p
    library.cspline_destroy.argtypes = [ctypes.c_void_p]
    library.cspline_evaluate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.POINTER(NativeQuery),
    ]
    library.cspline_evaluate.restype = ctypes.c_int
    library.cspline_evaluate_many.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
        ctypes.POINTER(NativeQuery),
    ]
    library.cspline_evaluate_many.restype = ctypes.c_int

    for name in (
        "cspline_control_count",
        "cspline_knot_count",
        "cspline_segment_count",
        "cspline_interval_count",
        "cspline_empty_interval_count",
        "cspline_duplicate_group_count",
        "cspline_storage_bytes",
        "cspline_serialized_size",
    ):
        function = getattr(library, name)
        function.argtypes = [ctypes.c_void_p]
        function.restype = ctypes.c_size_t

    library.cspline_get_boundary_mode.argtypes = [ctypes.c_void_p]
    library.cspline_get_boundary_mode.restype = ctypes.c_int
    library.cspline_domain_start.argtypes = [ctypes.c_void_p]
    library.cspline_domain_start.restype = ctypes.c_double
    library.cspline_domain_end.argtypes = [ctypes.c_void_p]
    library.cspline_domain_end.restype = ctypes.c_double
    library.cspline_identity.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    library.cspline_interval_at.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(NativeInterval),
    ]
    library.cspline_interval_at.restype = ctypes.c_int
    library.cspline_copy_empty_intervals.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
    ]
    library.cspline_copy_empty_intervals.restype = ctypes.c_size_t
    library.cspline_serialize.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    library.cspline_serialize.restype = ctypes.c_int
    library.cspline_deserialize.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int),
    ]
    library.cspline_deserialize.restype = ctypes.c_void_p
    library.cspline_version.argtypes = []
    library.cspline_version.restype = ctypes.c_char_p
    library.cspline_status_message.argtypes = [ctypes.c_int]
    library.cspline_status_message.restype = ctypes.c_char_p
    return library


LIB = _load_library()


def status_message(status: int) -> str:
    raw = LIB.cspline_status_message(int(status))
    return raw.decode("utf-8", "replace") if raw else f"status {status}"


def version() -> str:
    return LIB.cspline_version().decode("utf-8")
