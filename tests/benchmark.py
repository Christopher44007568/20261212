"""Throughput gate: fused batch scanner must beat the naive path by >= 8x.

Builds a large multi-batch workload (including non-finite points and
duplicate points), runs build/bench, and checks both the 8x throughput
gate and the < 5% auxiliary-space gate.
"""

import math
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plb_io import write_plb

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "build" / "bench"

# ~2 million points => 32 MiB coordinate array, comfortably above the
# fixed 64 KiB stream buffer for the space-ratio check.
BATCHES = 8
LINES_PER_BATCH = 16
POINTS_PER_LINE = 16000


def build_workload(directory: Path):
    for b in range(BATCHES):
        blocks = []
        for line in range(LINES_PER_BATCH):
            points = []
            for i in range(POINTS_PER_LINE):
                if i % 997 == 3:
                    points.append((float("nan"), float(i)))
                elif i % 1009 == 7:
                    points.append((float("inf"), float("-inf")))
                else:
                    points.append((float(i) * 0.5 + line,
                                   math.sin(i * 0.01 + b)))
            # Force some zero-length duplicate segments.
            points[100] = points[99]
            points[101] = points[99]
            blocks.append((b * 1000 + line, points))
        write_plb(directory / f"batch_{b:02d}.plb", blocks)


def main():
    if not BENCH.exists():
        print("build/bench missing; run `make`", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory() as raw:
        directory = Path(raw)
        build_workload(directory)
        data_files = sorted(directory.glob("*.plb"))

        speeds = []
        for f in data_files:
            proc = subprocess.run([str(BENCH), str(f), "7"],
                                  capture_output=True, text=True)
            print(proc.stdout.strip())
            if proc.returncode not in (0, 3):
                print(proc.stderr, file=sys.stderr)
                return proc.returncode or 1
            for line in proc.stdout.splitlines():
                for token in line.split():
                    if token.startswith("speedup="):
                        speeds.append(float(
                            token.split("=", 1)[1].rstrip("x")))
                    if token.startswith("ratio="):
                        ratio = float(
                            token.split("=", 1)[1].rstrip("%"))
                        assert ratio < 5.0, (
                            f"auxiliary space {ratio}% >= 5%")
            if proc.returncode == 3:
                print("THROUGHPUT GATE FAILED: speedup below 8x",
                      file=sys.stderr)
                return 1

        worst = min(speeds)
        print(f"\n{len(speeds)} batches, worst speedup {worst:.2f}x "
              f"(gate: >= 8.00x)")
        assert worst >= 8.0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
