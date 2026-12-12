from __future__ import annotations

import array
import json
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from stable_hac import cluster, cluster_dense, cluster_dense_native, reference_hierarchy


ROOT = Path(__file__).resolve().parents[1]


class DifferentialReferenceTests(unittest.TestCase):
    def test_random_dense_ties_match_reference(self):
        rng = random.Random(0x5A17)
        for _ in range(120):
            n = rng.randint(0, 22)
            matrix = [[0.0] * n for _ in range(n)]
            for left in range(n):
                for right in range(left + 1, n):
                    if rng.random() < 0.2:
                        height = rng.choice([0.0, 1.0, 2.0, 2.0, 4.0])
                    else:
                        height = round(rng.random() * 8.0, 6)
                    matrix[left][right] = matrix[right][left] = height
            actual = cluster_dense(matrix)
            expected = reference_hierarchy(matrix=matrix)
            self.assertEqual(actual.run_fingerprint, expected.run_fingerprint)
            self._assert_report_equal(actual, expected)

    def test_random_pair_streams_with_duplicates_and_tail_match_reference(self):
        rng = random.Random(0xC1057E)
        for _ in range(100):
            n = rng.randint(0, 25)
            nodes = [f"v{index}" for index in range(n)]
            records = []
            for left in range(n):
                for right in range(left + 1, n):
                    if rng.random() < 0.15:
                        continue
                    height = float(rng.randrange(4))
                    records.append((nodes[left], nodes[right], height))
                    if rng.random() < 0.25:
                        records.append((nodes[right], nodes[left], height))
            rng.shuffle(records)
            actual = cluster(nodes, pairs=records)
            expected = reference_hierarchy(nodes, pairs=records)
            self.assertEqual(actual.run_fingerprint, expected.run_fingerprint)
            self._assert_report_equal(actual, expected)

    def _assert_report_equal(self, actual, expected):
        left = actual.to_dict()
        right = expected.to_dict()
        for report in (left, right):
            report["stats"].pop("shard_count", None)
            report["stats"].pop("duplicate_shards", None)
        self.assertEqual(left, right)


class CliTests(unittest.TestCase):
    def _run(self, args, stdin=None):
        return subprocess.run(
            [sys.executable, "-m", "stable_hac", *args],
            input=stdin,
            text=True,
            capture_output=True,
            cwd=ROOT,
            check=False,
        )

    def test_json_cli(self):
        payload = {
            "nodes": ["a", "b", "c"],
            "pairs": [["a", "b", 2], ["b", "c", 1], ["a", "c", 2]],
        }
        result = self._run(["--pretty"], json.dumps(payload))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["merges"][0]["height"], 1.0)
        self.assertEqual(report["roots"], report["roots"][:1])

    def test_jsonl_shards_in_any_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shards.jsonl"
            lines = [
                {"nodes": [0, 1, 2, 3]},
                {"shard_id": "late", "pairs": [[2, 3, 9.0], [1, 2, 1.0]]},
                {"shard_id": "early", "pairs": [[0, 1, 1.0], [0, 3, 9.0]]},
            ]
            path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
            result = self._run([str(path), "--format", "jsonl"])
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["stats"]["unique_edges"], 4)
        self.assertEqual(report["status"], "ok")

    def test_cli_error_is_json_on_stderr(self):
        result = self._run(["--format", "json"], '{"nodes":["a","a"],"pairs":[]}')
        self.assertEqual(result.returncode, 2)
        error = json.loads(result.stderr)
        self.assertEqual(error["status"], "error")


class NativeDifferentialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if shutil.which("g++") is None:
            raise unittest.SkipTest("g++ is not installed")
        subprocess.run(["make", "build/stable_hac_native"], cwd=ROOT, check=True)
        cls.binary = ROOT / "build" / "stable_hac_native"

    def _native_edges(self, matrix):
        n = len(matrix)
        with tempfile.TemporaryDirectory() as directory:
            matrix_path = Path(directory) / "matrix.bin"
            output_path = Path(directory) / "edges.bin"
            with matrix_path.open("wb") as handle:
                for row in matrix:
                    handle.write(array.array("d", row).tobytes())
            process = subprocess.run(
                [
                    str(self.binary),
                    "dense-build",
                    "--n",
                    str(n),
                    "--matrix",
                    str(matrix_path),
                    "--out",
                    str(output_path),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            stats = json.loads(process.stdout)
            data = output_path.read_bytes()
        edges = [
            struct.unpack("<IId", data[offset : offset + 16])
            for offset in range(0, len(data), 16)
        ]
        return edges, stats

    def test_native_dense_matches_python_under_ties(self):
        rng = random.Random(912)
        for _ in range(35):
            n = rng.randint(24, 40)
            matrix = [[0.0] * n for _ in range(n)]
            for left in range(n):
                for right in range(left + 1, n):
                    matrix[left][right] = matrix[right][left] = float(rng.randrange(5))
            expected = cluster_dense(matrix)
            native, stats = self._native_edges(matrix)
            python = [
                (merge.edge_left, merge.edge_right, merge.height)
                for merge in expected.merges
            ]
            normalized = [
                (min(left, right), max(left, right), height)
                for left, right, height in python
            ]
            self.assertEqual(native, normalized)
            self.assertEqual(stats["output_edges"], len(normalized))
            self.assertTrue(stats["tail_edges_flushed"])
            self.assertLess(stats["storage_ratio"], 0.35)

    def test_native_sparse_edges_match_python(self):
        rng = random.Random(441)
        for _ in range(30):
            n = rng.randint(2, 30)
            edges = []
            for left in range(n):
                for right in range(left + 1, n):
                    if rng.random() < 0.35:
                        edges.append((left, right, float(rng.randrange(5))))
            rng.shuffle(edges)
            with tempfile.TemporaryDirectory() as directory:
                edge_path = Path(directory) / "edges.bin"
                output_path = Path(directory) / "merges.bin"
                with edge_path.open("wb") as handle:
                    handle.write(
                        b"".join(struct.pack("<IId", left, right, height) for left, right, height in edges)
                    )
                process = subprocess.run(
                    [
                        str(self.binary),
                        "edges-build",
                        "--n",
                        str(n),
                        "--edges",
                        str(edge_path),
                        "--out",
                        str(output_path),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                stats = json.loads(process.stdout)
                data = output_path.read_bytes()
            native = [
                struct.unpack("<IId", data[offset : offset + 16])
                for offset in range(0, len(data), 16)
            ]
            expected = cluster(n=n, pairs=edges)
            python = [
                (merge.edge_left, merge.edge_right, merge.height)
                for merge in expected.merges
            ]
            self.assertEqual(native, python)
            self.assertFalse(stats["unique_pairs_known"])
            self.assertTrue(stats["tail_edges_flushed"])

    def test_programmatic_native_path_preserves_cluster_identity(self):
        nodes = ["c", "a", "b", "d", "e"]
        matrix = [
            [0.0, 1.0, 4.0, 2.0, 2.0],
            [1.0, 0.0, 3.0, 5.0, 2.0],
            [4.0, 3.0, 0.0, 6.0, 2.0],
            [2.0, 5.0, 6.0, 0.0, 2.0],
            [2.0, 2.0, 2.0, 2.0, 0.0],
        ]
        expected = cluster_dense(matrix, nodes)
        actual = cluster_dense_native(matrix, nodes)
        self.assertEqual(
            [
                (
                    merge.cluster_id,
                    merge.left_id,
                    merge.right_id,
                    merge.members,
                    merge.height,
                    merge.tie_id,
                    merge.tie_rank,
                )
                for merge in actual.merges
            ],
            [
                (
                    merge.cluster_id,
                    merge.left_id,
                    merge.right_id,
                    merge.members,
                    merge.height,
                    merge.tie_id,
                    merge.tie_rank,
                )
                for merge in expected.merges
            ],
        )
        self.assertEqual(actual.roots, expected.roots)
        self.assertEqual(actual.run_fingerprint, expected.run_fingerprint)
        self.assertEqual(
            actual.stats["input_fingerprint"],
            expected.stats["input_fingerprint"],
        )
        self.assertEqual(actual.to_dict(), expected.to_dict())

    def test_auto_backend_switches_large_dense_input_without_identity_change(self):
        rng = random.Random(90125)
        n = 256
        matrix = [[0.0] * n for _ in range(n)]
        for left in range(n):
            for right in range(left + 1, n):
                matrix[left][right] = matrix[right][left] = float(rng.randrange(7))
        expected = cluster_dense(matrix, backend="python")
        actual = cluster_dense(matrix)
        self.assertEqual(actual.to_dict(), expected.to_dict())


if __name__ == "__main__":
    unittest.main()

