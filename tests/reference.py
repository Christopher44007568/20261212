"""Independent high-precision reference used by differential tests.

This implementation deliberately uses Fraction arithmetic and a straightforward
double loop. It does not import the production Moran summation code.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any, Iterable


def extract_cells(payload: dict[str, Any]) -> dict[Any, tuple[int | None, int | None, object]]:
    cells: dict[Any, tuple[int | None, int | None, object]] = {}
    raw_cells = list(payload.get("cells", []) or [])
    for shard in payload.get("shards", []) or []:
        raw_cells.extend(shard.get("cells", []) or [])
    for raw in raw_cells:
        cell_id = raw.get("id", raw.get("cell_id", raw.get("cellId")))
        row = raw.get("row", raw.get("r"))
        col = raw.get("col", raw.get("c"))
        value = raw.get("value", raw.get("v", raw.get("z")))
        missing = bool(raw.get("missing", False)) or raw.get("valid", True) is False
        if missing or value is None:
            value = None
        cells[cell_id] = (
            int(row) if row is not None else None,
            int(col) if col is not None else None,
            value,
        )
    return cells


def extract_edges(payload: dict[str, Any]) -> list[dict[str, Any]]:
    edges: list[dict[str, Any]] = []
    sources = ("adjacency", "edges", "links")
    for key in sources:
        if key in payload:
            edges.extend(payload.get(key) or [])
    for shard in payload.get("shards", []) or []:
        for key in sources:
            if key in shard:
                edges.extend(shard.get(key) or [])
    return edges


def reference_moran(
    cells: dict[Any, tuple[int | None, int | None, object]],
    edges: Iterable[dict[str, Any]],
    convention: str = "pair",
) -> dict[str, Any]:
    valid_ids = [
        cell_id
        for cell_id, (_, _, value) in cells.items()
        if value is not None
    ]
    index = {cell_id: position for position, cell_id in enumerate(valid_ids)}
    values = [Fraction(cells[cell_id][2]) for cell_id in valid_ids]  # type: ignore[arg-type]
    weights: dict[tuple[int, int], Fraction] = {}

    def add(source: Any, target: Any, weight: Any) -> None:
        if source not in index or target not in index or source == target:
            return
        key = (index[source], index[target])
        weights[key] = weights.get(key, Fraction(0)) + Fraction(weight)

    for edge in edges:
        source = edge.get("source", edge.get("src", edge.get("from")))
        target = edge.get("target", edge.get("dst", edge.get("to")))
        weight = edge.get("weight", edge.get("w", 1))
        orientation = edge.get("orientation") or edge.get("direction")
        directed = orientation == "directed" or edge.get("directed") is True
        if convention == "directed" or directed:
            add(source, target, weight)
        else:
            add(source, target, weight)
            add(target, source, weight)

    n = len(values)
    if n == 0 or not weights:
        return {"moran_i": None, "n": n, "weight_entries": len(weights)}

    mean = sum(values, Fraction(0)) / n
    centered = [value - mean for value in values]
    denominator = sum((z * z for z in centered), Fraction(0))
    if denominator == 0:
        return {"moran_i": None, "n": n, "weight_entries": len(weights), "reason": "constant"}

    s0 = sum(weights.values(), Fraction(0))
    numerator = sum(
        (weight * centered[source] * centered[target] for (source, target), weight in weights.items()),
        Fraction(0),
    )
    moran = n * numerator / (s0 * denominator)
    return {
        "moran_i": float(moran),
        "exact_moran": moran,
        "n": n,
        "mean": float(mean),
        "denominator": float(denominator),
        "numerator": float(numerator),
        "s0": float(s0),
        "weight_entries": len(weights),
    }


def zero_filled_moran(payload: dict[str, Any]) -> float | None:
    """Incorrect baseline that fills missing cells with zero."""
    cells = extract_cells(payload)
    filled = {
        cell_id: (row, col, 0 if value is None else value)
        for cell_id, (row, col, value) in cells.items()
    }
    result = reference_moran(filled, extract_edges(payload))
    return result["moran_i"]
