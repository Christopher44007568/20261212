"""Programmatic bridge to the bounded-state native dense path."""

from __future__ import annotations

import array
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from typing import Any, Iterable, Sequence

from .core import (
    _LeafTable,
    _build_hierarchy,
    _edge_identity,
    _fold_fingerprint,
    _leaf_key,
)
from .errors import InvalidDistanceError


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BINARY = ROOT / "build" / "stable_hac_native"


class NativeUnavailableError(RuntimeError):
    """The native helper cannot be built or executed."""


def native_binary(*, build: bool = True) -> Path:
    configured = os.environ.get("STABLE_HAC_NATIVE")
    path = Path(configured) if configured else DEFAULT_BINARY
    if path.is_file() and os.access(path, os.X_OK):
        return path
    source = ROOT / "cpp" / "stable_hac.cpp"
    if not build or not source.is_file() or shutil.which("g++") is None:
        raise NativeUnavailableError("native helper is unavailable")
    path.parent.mkdir(parents=True, exist_ok=True)
    compiler = os.environ.get("CXX", "g++")
    process = subprocess.run(
        [
            compiler,
            "-O3",
            "-std=c++17",
            "-o",
            str(path),
            str(source),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if process.returncode != 0:
        raise NativeUnavailableError(process.stderr.strip() or "native build failed")
    return path


def native_dense_merges(
    matrix: Sequence[Sequence[Any]],
    *,
    build: bool = True,
) -> tuple[list[tuple[int, int, float]], dict[str, Any]]:
    n = len(matrix)
    for row in matrix:
        if len(row) != n:
            raise InvalidDistanceError("distance matrix must be square")
    binary = native_binary(build=build)
    with tempfile.TemporaryDirectory(prefix="stable-hac-native-") as directory:
        matrix_path = Path(directory) / "matrix.bin"
        output_path = Path(directory) / "merges.bin"
        with matrix_path.open("wb") as handle:
            for row in matrix:
                handle.write(array.array("d", (float(value) for value in row)).tobytes())
        process = subprocess.run(
            [
                str(binary),
                "dense-build",
                "--n",
                str(n),
                "--matrix",
                str(matrix_path),
                "--out",
                str(output_path),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if process.returncode != 0:
            raise NativeUnavailableError(process.stderr.strip() or "native dense build failed")
        stats = json.loads(process.stdout)
        data = output_path.read_bytes()
    if len(data) % 16:
        raise NativeUnavailableError("native output has a truncated merge record")
    edges = [
        struct.unpack("<IId", data[offset : offset + 16])
        for offset in range(0, len(data), 16)
    ]
    return edges, stats


def cluster_dense_native(
    matrix: Sequence[Sequence[Any]],
    nodes: Iterable[Any] | None = None,
    *,
    build: bool = True,
):
    """Cluster a dense matrix through the native path.

    Merge membership, order, tie identity, cluster ids, and exact heights match
    the Python canonical reference.  The ``input_fingerprint`` is computed over
    the selected canonical forest because the native path intentionally does
    not retain the full distance matrix.
    """
    n = len(matrix)
    input_nodes = list(nodes) if nodes is not None else list(range(n))
    if len(input_nodes) != n:
        raise InvalidDistanceError("node count does not match the distance matrix")
    table = _LeafTable.from_nodes(input_nodes)
    if n == 0:
        return _build_hierarchy(
            table,
            {},
            ingestion_stats={
                "received_pair_records": 0,
                "accepted_pair_records": 0,
                "self_pair_records": 0,
                "duplicate_pair_records": 0,
                "tolerance_merged_records": 0,
                "shard_count": 0,
                "duplicate_shards": 0,
            },
        )
    if [leaf.leaf_id for leaf in table.leaves] == input_nodes:
        native_matrix = matrix
    else:
        input_index = {
            _leaf_key(value): index
            for index, value in enumerate(input_nodes)
        }
        native_matrix = [
            [
                matrix[input_index[leaf.key]][other_input]
                for other_input in (
                    input_index[other.key] for other in table.leaves
                )
            ]
            for leaf in table.leaves
        ]
    records, native_stats = native_dense_merges(native_matrix, build=build)
    fold = native_stats.get("edge_fold", {})
    input_fingerprint = _fold_fingerprint(
        [leaf.key for leaf in table.leaves],
        int(fold.get("count", 0)),
        int(fold.get("sum1", 0)),
        int(fold.get("sum2", 0)),
        int(fold.get("xor1", 0)),
        int(fold.get("xor2", 0)),
    )
    edges: dict[tuple[int, int], tuple[float, str, Any, Any]] = {}
    for left, right, height in records:
        if left == right:
            raise NativeUnavailableError("native path returned a self edge")
        if left > right:
            left, right = right, left
        edge_key = _edge_identity((table.leaves[left].key, table.leaves[right].key))
        edges[(left, right)] = (
            height,
            edge_key,
            table.leaves[left].leaf_id,
            table.leaves[right].leaf_id,
        )
    full_pairs = int(native_stats.get("unique_distance_pairs", 0))
    ingestion = {
        "received_pair_records": full_pairs,
        "accepted_pair_records": full_pairs,
        "self_pair_records": 0,
        "duplicate_pair_records": 0,
        "tolerance_merged_records": 0,
        "shard_count": 1 if full_pairs else 0,
        "duplicate_shards": 0,
    }
    hierarchy = _build_hierarchy(
        table,
        edges,
        ingestion_stats=ingestion,
        input_fingerprint_override=input_fingerprint,
    )
    stats = dict(hierarchy.stats)
    stats.update(
        {
            "unique_distance_pairs": full_pairs,
            "unique_edges": full_pairs,
            "edges_processed": full_pairs,
            "cycle_edges": max(0, full_pairs - len(hierarchy.merges)),
            "merge_count": len(hierarchy.merges),
            "tail_edges_flushed": True,
        }
    )
    return replace(hierarchy, stats=stats, backend_stats=native_stats)

