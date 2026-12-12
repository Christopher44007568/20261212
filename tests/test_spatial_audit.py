from __future__ import annotations

import copy
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

from spatial_audit.audit import SpatialAuditor, audit_payload
from spatial_audit.cli import main as cli_main
from spatial_audit.options import AuditOptions

try:  # Support both package discovery and direct `python -m unittest discover -s tests`.
    from .reference import (
        extract_cells,
        extract_edges,
        reference_moran,
        zero_filled_moran,
    )
except ImportError:  # pragma: no cover - exercised by flat discovery
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from reference import (
    extract_cells,
    extract_edges,
    reference_moran,
    zero_filled_moran,
)


ROOT = Path(__file__).resolve().parents[1]


def grid_cells(rows: int, cols: int, value_mode: str = "pattern") -> list[dict]:
    cells = []
    for row in range(rows):
        for col in range(cols):
            if value_mode == "pattern":
                value = ((row * 13 + col * 7 + row * col) % 11) - 5
            elif value_mode == "alternating":
                value = 1 if (row + col) % 2 == 0 else -1
            else:
                value = row * cols + col
            cells.append(
                {
                    "id": f"r{row}c{col}",
                    "row": row,
                    "col": col,
                    "value": value,
                }
            )
    return cells


def rook_edges(rows: int, cols: int, marked_cut_col: int | None = None) -> list[dict]:
    edges: list[dict] = []
    for row in range(rows):
        for col in range(cols - 1):
            edge = {
                "source": f"r{row}c{col}",
                "target": f"r{row}c{col + 1}",
            }
            if marked_cut_col is not None and col == marked_cut_col:
                edge["boundary"] = True
            edges.append(edge)
    for row in range(rows - 1):
        for col in range(cols):
            edges.append(
                {
                    "source": f"r{row}c{col}",
                    "target": f"r{row + 1}c{col}",
                }
            )
    return edges


def endpoint_col(cell_id: str) -> int:
    return int(cell_id[cell_id.index("c") + 1 :])


def sharded_3x4() -> tuple[dict, dict]:
    rows, cols = 3, 4
    cells = grid_cells(rows, cols)
    whole_edges = rook_edges(rows, cols, marked_cut_col=1)
    whole = {
        "weights_id": "shard-3x4-reference",
        "cells": cells,
        "adjacency": whole_edges,
    }

    left_cells = [cell for cell in cells if cell["col"] <= 1]
    right_cells = [cell for cell in cells if cell["col"] >= 2]

    left_edges = [
        copy.deepcopy(edge)
        for edge in whole_edges
        if endpoint_col(edge["source"]) <= 1 and endpoint_col(edge["target"]) <= 1
    ]
    right_edges = [
        copy.deepcopy(edge)
        for edge in whole_edges
        if endpoint_col(edge["source"]) >= 2 and endpoint_col(edge["target"]) >= 2
    ]

    for row in range(rows):
        left_edges.append(
            {
                "source": f"r{row}c1",
                "target": f"r{row}c2",
                "weight": 1,
                "boundary": True,
                "shard_id": "L",
            }
        )
        right_edges.append(
            {
                "source": f"r{row}c2",
                "target": f"r{row}c1",
                "weight": 1,
                "boundary": True,
                "shard_id": "R",
            }
        )

    sharded = {
        "weights_id": "shard-3x4-reference",
        "shards": [
            {"shard_id": "L", "cells": left_cells, "adjacency": left_edges},
            {"shard_id": "R", "cells": right_cells, "adjacency": right_edges},
        ],
    }
    return whole, sharded


class DegenerateCaseTests(unittest.TestCase):
    def test_empty_object_and_empty_cell_list(self) -> None:
        for payload in ({}, {"cells": []}):
            with self.subTest(payload=payload):
                report = audit_payload(payload)
                self.assertIsNone(report["morans_i"])
                self.assertIsNone(report["自相关值"])
                self.assertEqual(report["boundary_edge_count"], 0)
                self.assertEqual(report["边界边数"], 0)
                self.assertEqual(report["valid_cell_count"], 0)
                self.assertEqual(report["有效格数"], 0)
                self.assertEqual(report["significance_status"], "empty_grid")
                self.assertEqual(report["显著性状态"], "空网格")
                self.assertEqual(report["audit_status"], "completed")

    def test_single_cell(self) -> None:
        report = audit_payload(
            {"cells": [{"id": "x", "row": 0, "col": 0, "value": 1}]}
        )
        self.assertIsNone(report["morans_i"])
        self.assertEqual(report["valid_cell_count"], 1)
        self.assertEqual(report["boundary_edge_count"], 0)
        self.assertEqual(report["significance_status"], "single_cell")

    def test_constant_grid_has_undefined_i_not_zero(self) -> None:
        payload = {
            "weights_id": "constant",
            "cells": [
                {"id": "a", "value": 2},
                {"id": "b", "value": 2},
            ],
            "adjacency": [{"source": "a", "target": "b"}],
        }
        report = audit_payload(payload)
        self.assertIsNone(report["morans_i"])
        self.assertEqual(report["valid_cell_count"], 2)
        self.assertEqual(report["significance_status"], "constant_values")
        self.assertEqual(
            report["moran"]["reason"], "constant_values_have_zero_variance"
        )

    def test_coordinates_never_create_missing_adjacency(self) -> None:
        payload = {
            "weights_id": "coordinates-only",
            "cells": grid_cells(2, 2),
            "adjacency": [],
        }
        report = audit_payload(payload)
        self.assertIsNone(report["morans_i"])
        self.assertEqual(report["boundary_edge_count"], 0)
        self.assertEqual(report["counts"]["unique_weight_entries"], 0)
        self.assertEqual(report["significance_status"], "no_valid_adjacency")


class MoranReferenceTests(unittest.TestCase):
    def test_rook_2x2_checkerboard_matches_exact_value(self) -> None:
        payload = {
            "weights_id": "rook-2x2",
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
        report = audit_payload(payload)
        reference = reference_moran(extract_cells(payload), extract_edges(payload))
        self.assertAlmostEqual(report["morans_i"], -1.0, places=15)
        self.assertAlmostEqual(report["morans_i"], reference["moran_i"], places=12)
        self.assertEqual(report["boundary_edge_count"], 4)
        self.assertEqual(report["valid_cell_count"], 4)

    def test_missing_cell_is_excluded_not_zero_filled(self) -> None:
        payload = {
            "weights_id": "missing-2x2",
            "cells": [
                {"id": "A", "row": 0, "col": 0, "value": 1},
                {"id": "B", "row": 0, "col": 1, "value": 2},
                {"id": "C", "row": 1, "col": 0, "value": None},
                {"id": "D", "row": 1, "col": 1, "value": 1},
            ],
            "adjacency": [
                {"source": "A", "target": "B"},
                {"source": "A", "target": "C"},
                {"source": "B", "target": "D"},
                {"source": "C", "target": "D"},
            ],
        }
        report = audit_payload(payload)
        reference = reference_moran(extract_cells(payload), extract_edges(payload))
        zero_baseline = zero_filled_moran(payload)

        self.assertEqual(report["valid_cell_count"], 3)
        self.assertEqual(report["counts"]["missing_cells"], 1)
        self.assertEqual(
            report["counts"]["excluded_missing_endpoint_entries"], 4
        )
        self.assertAlmostEqual(report["morans_i"], -1.0, places=15)
        self.assertAlmostEqual(report["morans_i"], reference["moran_i"], places=12)
        self.assertAlmostEqual(zero_baseline, 0.0, places=15)
        self.assertNotAlmostEqual(report["morans_i"], zero_baseline, places=6)
        self.assertEqual(report["boundary_edge_count"], 4)

    def test_asymmetric_directed_weights_keep_direction(self) -> None:
        payload = {
            "weights_id": "asymmetric-line",
            "cells": [
                {"id": 0, "row": 0, "col": 0, "value": 1},
                {"id": 1, "row": 0, "col": 1, "value": 2},
                {"id": 2, "row": 0, "col": 2, "value": 4},
            ],
            "adjacency": [
                {"source": 0, "target": 1, "weight": 1, "orientation": "directed"},
                {"source": 1, "target": 0, "weight": 2, "orientation": "directed"},
                {"source": 1, "target": 2, "weight": 1, "orientation": "directed"},
                {"source": 2, "target": 1, "weight": 3, "orientation": "directed"},
            ],
        }
        report = audit_payload(payload)
        reference = reference_moran(
            extract_cells(payload), extract_edges(payload), convention="directed"
        )
        self.assertAlmostEqual(report["morans_i"], -4 / 49, places=15)
        self.assertAlmostEqual(report["morans_i"], reference["moran_i"], places=12)
        self.assertEqual(report["counts"]["unique_weight_entries"], 4)
        self.assertEqual(report["boundary_edge_count"], 2)

    def test_implicit_asymmetric_reverse_weights_use_directed_ledger(self) -> None:
        payload = {
            "weights_id": "implicit-asymmetric-line",
            "cells": [
                {"id": 0, "row": 0, "col": 0, "value": 1},
                {"id": 1, "row": 0, "col": 1, "value": 2},
                {"id": 2, "row": 0, "col": 2, "value": 4},
            ],
            "adjacency": [
                {"source": 0, "target": 1, "weight": 1},
                {"source": 1, "target": 0, "weight": 2},
                {"source": 1, "target": 2, "weight": 1},
                {"source": 2, "target": 1, "weight": 3},
            ],
        }
        report = audit_payload(payload)
        self.assertAlmostEqual(report["morans_i"], -4 / 49, places=15)
        self.assertEqual(report["significance_status"], "not_significant")


class ShardMergeTests(unittest.TestCase):
    def test_duplicated_boundary_edges_merge_to_whole_batch(self) -> None:
        whole, sharded = sharded_3x4()
        whole_report = audit_payload(whole)
        shard_report = audit_payload(sharded)

        required_keys = [
            "morans_i",
            "adjacency_weight_identity",
            "boundary_edge_count",
            "valid_cell_count",
            "significance_status",
        ]
        for key in required_keys:
            self.assertEqual(shard_report[key], whole_report[key], msg=key)

        self.assertEqual(whole_report["counts"]["raw_edge_records"], 17)
        self.assertEqual(shard_report["counts"]["raw_edge_records"], 20)
        self.assertEqual(shard_report["counts"]["unique_physical_edges"], 17)
        self.assertEqual(whole_report["boundary_edge_count"], 3)
        self.assertEqual(shard_report["boundary_edge_count"], 3)
        self.assertEqual(shard_report["boundary"]["raw_boundary_record_count"], 6)
        self.assertEqual(
            shard_report["boundary"]["duplicate_boundary_record_count"], 3
        )
        self.assertEqual(shard_report["boundary"]["scope"], "declared")
        self.assertEqual(
            shard_report["boundary"]["verification_status"], "passed"
        )

        reference = reference_moran(extract_cells(whole), extract_edges(whole))
        self.assertAlmostEqual(
            shard_report["morans_i"], reference["moran_i"], places=12
        )

    def test_shuffle_order_is_invariant(self) -> None:
        whole, sharded = sharded_3x4()
        expected = audit_payload(whole)
        for seed in range(12):
            rng = random.Random(seed)
            reordered = copy.deepcopy(sharded)
            rng.shuffle(reordered["shards"])
            for shard in reordered["shards"]:
                rng.shuffle(shard["cells"])
                rng.shuffle(shard["adjacency"])
            report = audit_payload(reordered)
            self.assertAlmostEqual(
                report["morans_i"], expected["morans_i"], places=14
            )
            self.assertEqual(
                report["adjacency_weight_identity"],
                expected["adjacency_weight_identity"],
            )
            self.assertEqual(
                report["boundary_edge_count"], expected["boundary_edge_count"]
            )
            self.assertEqual(report["valid_cell_count"], expected["valid_cell_count"])
            self.assertEqual(
                report["significance_status"], expected["significance_status"]
            )

    def test_streaming_auditor_merges_shards_without_raw_history(self) -> None:
        whole, sharded = sharded_3x4()
        expected = audit_payload(whole)
        auditor = SpatialAuditor(AuditOptions())
        auditor.ledger.weights_identity = sharded["weights_id"]
        for shard in sharded["shards"]:
            auditor.add_shard(shard)
        report = auditor.report()

        for key in (
            "morans_i",
            "adjacency_weight_identity",
            "boundary_edge_count",
            "valid_cell_count",
            "significance_status",
        ):
            self.assertEqual(report[key], expected[key], msg=key)
        self.assertEqual(report["counts"]["raw_edge_records"], 20)
        self.assertEqual(report["counts"]["unique_physical_edges"], 17)
        self.assertEqual(report["boundary"]["count"], 3)

    def test_fractional_values_match_fraction_oracle(self) -> None:
        payload = {
            "weights_id": "fractional",
            "cells": [
                {"id": "a", "row": 0, "col": 0, "value": 0.1},
                {"id": "b", "row": 0, "col": 1, "value": 0.2},
                {"id": "c", "row": 1, "col": 0, "value": 0.3},
                {"id": "d", "row": 1, "col": 1, "value": 0.4},
            ],
            "adjacency": [
                {"source": "a", "target": "b"},
                {"source": "a", "target": "c"},
                {"source": "b", "target": "d"},
                {"source": "c", "target": "d"},
            ],
        }
        report = audit_payload(payload)
        reference = reference_moran(
            extract_cells(payload), extract_edges(payload)
        )
        self.assertIsNotNone(report["morans_i"])
        self.assertAlmostEqual(
            report["morans_i"], reference["moran_i"], places=12
        )

    def test_random_grids_match_independent_reference(self) -> None:
        rng = random.Random(50069)
        for case_number in range(40):
            rows = rng.randint(1, 5)
            cols = rng.randint(1, 5)
            cells = grid_cells(rows, cols, value_mode="random")
            for cell in cells:
                cell["value"] = rng.randint(-8, 8)
                if rng.random() < 0.12:
                    cell["value"] = None
            edges = rook_edges(rows, cols)
            rng.shuffle(cells)
            rng.shuffle(edges)
            payload = {
                "weights_id": f"random-{case_number}",
                "cells": cells,
                "adjacency": edges,
            }
            report = audit_payload(payload)
            reference = reference_moran(
                extract_cells(payload), extract_edges(payload)
            )
            if reference["moran_i"] is None:
                self.assertIsNone(report["morans_i"], msg=case_number)
            else:
                self.assertIsNotNone(report["morans_i"], msg=case_number)
                self.assertAlmostEqual(
                    report["morans_i"],
                    reference["moran_i"],
                    places=10,
                    msg=case_number,
                )
            self.assertEqual(
                report["valid_cell_count"], reference["n"], msg=case_number
            )


class VerificationAndCliTests(unittest.TestCase):
    def test_coordinate_direction_mismatch_is_reported(self) -> None:
        payload = {
            "weights_id": "bad-direction",
            "cells": [
                {"id": "a", "row": 0, "col": 0, "value": 1},
                {"id": "b", "row": 0, "col": 2, "value": 2},
            ],
            "adjacency": [
                {
                    "source": "a",
                    "target": "b",
                    "boundary": True,
                    "direction": "east",
                }
            ],
        }
        report = audit_payload(payload)
        self.assertEqual(report["boundary"]["verification_status"], "mismatch")
        self.assertTrue(
            any(
                item["type"] == "coordinate_adjacency_mismatch"
                for item in report["boundary"]["mismatches"]
            )
        )
        strict_report = audit_payload(payload, AuditOptions(strict=True))
        self.assertEqual(strict_report["audit_status"], "verification_failed")

    def test_cli_audit_writes_json_report(self) -> None:
        payload = {
            "weights_id": "cli-smoke",
            "cells": grid_cells(2, 2, "alternating"),
            "adjacency": rook_edges(2, 2),
        }
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.json"
            output_path = Path(directory) / "report.json"
            input_path.write_text(json.dumps(payload), encoding="utf-8")
            exit_code = cli_main(
                ["audit", str(input_path), "--output", str(output_path)]
            )
            self.assertEqual(exit_code, 0)
            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(report["adjacency_weight_identity"], "cli-smoke")
            self.assertEqual(report["valid_cell_count"], 4)
            self.assertEqual(report["boundary_edge_count"], 4)
            self.assertIsNotNone(report["morans_i"])


if __name__ == "__main__":
    unittest.main()
