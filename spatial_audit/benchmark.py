"""Throughput benchmark for the complete audit pipeline."""

from __future__ import annotations

import json
import platform
import resource
import statistics
import time
from pathlib import Path
from typing import Any

from .audit import audit_payload
from .options import AuditOptions

THROUGHPUT_THRESHOLD_PER_SECOND = 500_000


def build_grid_payload(side: int = 708) -> tuple[dict[str, Any], int, int]:
    """Build a compact square rook grid with one record per physical edge."""
    if side < 2:
        raise ValueError("benchmark grid side must be at least 2")

    cells: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    for row in range(side):
        for col in range(side):
            cell_id = row * side + col
            value = ((row * 131 + col * 17 + row * col) % 101) - 50
            cells.append({"id": cell_id, "row": row, "col": col, "value": value})

    for row in range(side):
        for col in range(side - 1):
            source = row * side + col
            edges.append(
                {"source": source, "target": source + 1, "weight": 1.0}
            )

    for row in range(side - 1):
        for col in range(side):
            source = row * side + col
            edges.append(
                {"source": source, "target": source + side, "weight": 1.0}
            )

    physical_edges = side * (side - 1) + (side - 1) * side
    payload = {
        "weights_id": f"rook-square-{side}x{side}-benchmark",
        "cells": cells,
        "adjacency": edges,
    }
    return payload, physical_edges, side * side


def run_benchmark(
    side: int = 708,
    repeats: int = 3,
    output: str | Path | None = None,
) -> dict[str, Any]:
    payload, edge_count, cell_count = build_grid_payload(side)

    # Warm one run so the measured repeats exercise the same allocated paths.
    warm_report = audit_payload(payload, AuditOptions())
    if warm_report["valid_cell_count"] != cell_count:
        raise RuntimeError("benchmark warm-up produced an unexpected cell count")

    runs: list[dict[str, float | int]] = []
    for repeat in range(1, repeats + 1):
        started = time.perf_counter()
        report = audit_payload(payload, AuditOptions())
        after_audit = time.perf_counter()
        serialized = json.dumps(report, ensure_ascii=False)
        after_serialize = time.perf_counter()

        audit_seconds = after_audit - started
        serialization_seconds = after_serialize - after_audit
        runs.append(
            {
                "repeat": repeat,
                "relations": edge_count,
                "cells": cell_count,
                "audit_seconds": audit_seconds,
                "serialization_seconds": serialization_seconds,
                "audit_relations_per_second": edge_count / audit_seconds,
                "end_to_end_relations_per_second": edge_count
                / (audit_seconds + serialization_seconds),
                "serialized_report_bytes": len(serialized.encode("utf-8")),
            }
        )

    audit_rates = [float(run["audit_relations_per_second"]) for run in runs]
    end_to_end_rates = [
        float(run["end_to_end_relations_per_second"]) for run in runs
    ]
    median_rate = statistics.median(audit_rates)
    slowest_rate = min(audit_rates)
    median_end_to_end = statistics.median(end_to_end_rates)
    max_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    result = {
        "threshold_relations_per_second": THROUGHPUT_THRESHOLD_PER_SECOND,
        "measured_relation_count": edge_count,
        "measured_cell_count": cell_count,
        "grid_side": side,
        "repeats": repeats,
        "audit_median_relations_per_second": median_rate,
        "audit_slowest_relations_per_second": slowest_rate,
        "audit_fastest_relations_per_second": max(audit_rates),
        "end_to_end_median_relations_per_second": median_end_to_end,
        "threshold_passed": slowest_rate >= THROUGHPUT_THRESHOLD_PER_SECOND,
        "median_threshold_passed": median_rate >= THROUGHPUT_THRESHOLD_PER_SECOND,
        "max_resident_set_mib": round(max_rss_kib / 1024.0, 2),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os_cpu_count(),
        "runs": runs,
        "measurement_scope": (
            "Complete audit_payload normalization, shard deduplication, boundary and "
            "direction verification, Moran calculation, and analytic significance."
        ),
    }

    if output is not None:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return result


def os_cpu_count() -> int | None:
    import os

    return os.cpu_count()
