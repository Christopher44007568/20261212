#!/usr/bin/env python3
"""Generate small canonical examples for manual CLI checks."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


def write_json(name: str, payload: dict) -> Path:
    path = EXAMPLES / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> None:
    rook = {
        "weights_id": "rook-2x2-example",
        "cells": [
            {"id": "a", "row": 0, "col": 0, "value": 1},
            {"id": "b", "row": 0, "col": 1, "value": 2},
            {"id": "c", "row": 1, "col": 0, "value": 2},
            {"id": "d", "row": 1, "col": 1, "value": 1},
        ],
        "adjacency": [
            {"source": "a", "target": "b"},
            {"source": "a", "target": "c"},
            {"source": "b", "target": "d"},
            {"source": "c", "target": "d"},
        ],
    }
    write_json("rook_2x2.json", rook)

    rows, cols = 3, 4
    cells = [
        {
            "id": f"r{row}c{col}",
            "row": row,
            "col": col,
            "value": ((row * 7 + col * 3) % 9) - 4,
        }
        for row in range(rows)
        for col in range(cols)
    ]

    def edge(source_row: int, source_col: int, target_row: int, target_col: int) -> dict:
        return {
            "source": f"r{source_row}c{source_col}",
            "target": f"r{target_row}c{target_col}",
        }

    left_internal: list[dict] = []
    right_internal: list[dict] = []
    for row in range(rows):
        for col in range(1):
            left_internal.append(edge(row, col, row, col + 1))
        for col in range(2, cols - 1):
            right_internal.append(edge(row, col, row, col + 1))
    for row in range(rows - 1):
        for col in range(2):
            left_internal.append(edge(row, col, row + 1, col))
        for col in range(2, cols):
            right_internal.append(edge(row, col, row + 1, col))

    left_edges = list(left_internal)
    right_edges = list(right_internal)
    for row in range(rows):
        left_edges.append(
            {
                "source": f"r{row}c1",
                "target": f"r{row}c2",
                "boundary": True,
                "shard_id": "L",
            }
        )
        right_edges.append(
            {
                "source": f"r{row}c2",
                "target": f"r{row}c1",
                "boundary": True,
                "shard_id": "R",
            }
        )

    sharded = {
        "weights_id": "rook-3x4-sharded-boundary-example",
        "shards": [
            {
                "shard_id": "L",
                "cells": [cell for cell in cells if cell["col"] <= 1],
                "adjacency": left_edges,
            },
            {
                "shard_id": "R",
                "cells": [cell for cell in cells if cell["col"] >= 2],
                "adjacency": right_edges,
            },
        ],
    }
    write_json("sharded_grid_3x4.json", sharded)
    print("wrote", EXAMPLES)


if __name__ == "__main__":
    main()
