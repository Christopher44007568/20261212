"""Shared helpers for building .plb batch files and the Decimal oracle."""

import math
import struct
from decimal import Decimal, getcontext
from pathlib import Path

MAGIC = b"PLBPOLY1"

getcontext().prec = 80


def write_plb(path, blocks):
    """blocks: iterable of (polyline_id, [(x, y), ...]); [] is an empty line."""
    with open(path, "wb") as f:
        f.write(MAGIC)
        for poly_id, points in blocks:
            f.write(struct.pack("<QQ", poly_id, len(points)))
            for x, y in points:
                f.write(struct.pack("<dd", x, y))


def truncate(path, keep_bytes: int):
    p = Path(path)
    data = p.read_bytes()[:keep_bytes]
    p.write_bytes(data)


def reference_stats(points):
    """High-precision reference for one polyline block.

    Only finite doubles reach Decimal: non-finite coordinates are detected
    with math.isfinite and excluded from length work, never coerced to 0.
    Duplicate finite points contribute a valid zero-length segment.
    """
    total = Decimal(0)
    valid_segments = 0
    invalid = [i for i, (x, y) in enumerate(points)
               if not (math.isfinite(x) and math.isfinite(y))]

    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if (math.isfinite(x0) and math.isfinite(y0)
                and math.isfinite(x1) and math.isfinite(y1)):
            dx = Decimal(repr(x1)) - Decimal(repr(x0))
            dy = Decimal(repr(y1)) - Decimal(repr(y0))
            total += (dx * dx + dy * dy).sqrt()
            valid_segments += 1

    if not points:
        tail = "empty"
    else:
        x, y = points[-1]
        tail = "finite" if math.isfinite(x) and math.isfinite(y) else "non_finite"

    return {
        "point_count": len(points),
        "total_length": float(total),
        "valid_segments": valid_segments,
        "invalid_points": len(invalid),
        "first_invalid": invalid[0] if invalid else None,
        "last_invalid": invalid[-1] if invalid else None,
        "tail": tail,
    }


def lengths_close(a, b, rel=1e-10, abs_tol=1e-12):
    if a == b:
        return True
    return abs(a - b) <= max(abs_tol, rel * max(abs(a), abs(b)))
