"""Command-line interface for batch RGB565/A1 packing and restoration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .codec import pack_frame, restore_packed
from .errors import RGB565PlaneError
from .model import Frame
from .pipeline import pack_directory, restore_directory
from .reference import iter_pixel_records, pack_frame_naive, restore_frame_naive


def _print_json(value: object, stream=sys.stdout) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False), file=stream)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rgb565plane",
        description="Batch RGB565 color plane and row-aligned A1 transparency plane packer/restorer.",
    )
    parser.add_argument("--version", action="version", version=f"rgb565plane {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    pack = subparsers.add_parser("pack", help="pack a directory of RGBA frames into a bundle")
    pack.add_argument("input_dir", type=Path, help="directory containing manifest.json or *_WxH.rgba")
    pack.add_argument("output_bundle", type=Path, help="new or existing bundle directory")
    pack.add_argument("--alpha-threshold", type=int, default=128,
                      help="source alpha < threshold sets the transparent bit (default 128)")
    pack.add_argument("--backend", choices=("auto", "native", "reference"), default="auto")

    restore = subparsers.add_parser("restore", help="restore a bundle to raw RGBA files and JSONL records")
    restore.add_argument("bundle_dir", type=Path)
    restore.add_argument("output_dir", type=Path)
    restore.add_argument("--backend", choices=("auto", "native", "reference"), default="auto")
    restore.add_argument("--no-pixel-records", action="store_true",
                         help="do not write pixel-records.jsonl")

    selftest = subparsers.add_parser("selftest", help="run a small in-process codec smoke test")
    selftest.add_argument("--backend", choices=("auto", "native", "reference"), default="auto")

    bench = subparsers.add_parser("bench", help="run the 10x performance gate")
    bench.add_argument("--pixels", type=int, default=1_048_576)
    bench.add_argument("--frames", type=int, default=1)
    bench.add_argument("--repeats", type=int, default=7)
    bench.add_argument("--json-out", type=Path)
    bench.add_argument("--check", action="store_true", help="exit non-zero when the gate fails")

    return parser


def _cmd_pack(args: argparse.Namespace) -> int:
    try:
        manifest = pack_directory(
            args.input_dir,
            args.output_bundle,
            alpha_threshold=args.alpha_threshold,
            backend=args.backend,
        )
    except (RGB565PlaneError, OSError) as exc:
        error = exc.to_dict() if isinstance(exc, RGB565PlaneError) else {
            "code": "io_error",
            "message": str(exc),
            "details": {},
        }
        _print_json({"ok": False, "error": error}, stream=sys.stderr)
        return 2
    _print_json(
        {
            "ok": True,
            "command": "pack",
            "bundle_dir": str(args.output_bundle),
            "frame_count": manifest["frame_count"],
            "pack_report": str(Path(args.output_bundle) / "pack-report.json"),
            "manifest": str(Path(args.output_bundle) / "manifest.json"),
        }
    )
    return 0


def _cmd_restore(args: argparse.Namespace) -> int:
    try:
        result = restore_directory(
            args.bundle_dir,
            args.output_dir,
            emit_pixel_records=not args.no_pixel_records,
            backend=args.backend,
        )
    except (RGB565PlaneError, OSError) as exc:
        error = exc.to_dict() if isinstance(exc, RGB565PlaneError) else {
            "code": "io_error",
            "message": str(exc),
            "details": {},
        }
        _print_json({"ok": False, "error": error}, stream=sys.stderr)
        return 2
    report = result.report()
    _print_json(
        {
            "ok": result.ok,
            "command": "restore",
            "output_dir": str(args.output_dir),
            "restored_frame_count": len(result.frames),
            "failed_frame_count": len(result.failures),
            "report": str(Path(args.output_dir) / "restore-report.json"),
            "pixel_records": result.pixel_records_path,
            "failures": report["failures"],
        }
    )
    return 0 if result.ok else 3


def _cmd_selftest(args: argparse.Namespace) -> int:
    width, height = 3, 2
    rgba = bytes(
        (
            255, 0, 0, 255,
            0, 255, 0, 255,
            0, 0, 255, 0,
            255, 255, 255, 0,
            0, 0, 0, 255,
            123, 45, 67, 1,
        )
    )
    frame = Frame("selftest", width, height, rgba, alpha_threshold=128)
    fast = pack_frame(frame, 0, backend=args.backend)
    naive = pack_frame_naive(frame, 0)
    if fast.color != naive.color or fast.alpha != naive.alpha:
        print("selftest failed: native/reference packed planes differ", file=sys.stderr)
        return 1
    restored_fast = restore_packed(fast, backend=args.backend)
    restored_naive = restore_frame_naive(naive)
    if restored_fast != restored_naive:
        print("selftest failed: restored RGBA differs from oracle", file=sys.stderr)
        return 1
    records = list(iter_pixel_records(fast, batch_id="selftest"))
    required = {
        "red", "green", "blue", "transparent", "pixel_index",
        "writable_interval", "row_writable_interval", "error",
    }
    if len(records) != width * height or not required.issubset(records[0]):
        print("selftest failed: pixel record schema incomplete", file=sys.stderr)
        return 1
    print(
        f"selftest OK: {width * height} pixels, backend={fast.backend}, "
        f"alpha={fast.alpha.hex()}, records={len(records)}"
    )
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from .benchmarking import run_benchmark

    report = run_benchmark(
        pixels=args.pixels,
        frame_count=args.frames,
        repeats=args.repeats,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _print_json(report)
    if args.check and not report["speed_gate_passed"]:
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "pack":
        return _cmd_pack(args)
    if args.command == "restore":
        return _cmd_restore(args)
    if args.command == "selftest":
        return _cmd_selftest(args)
    if args.command == "bench":
        return _cmd_bench(args)
    parser.error(f"unknown command {args.command}")
    return 2
