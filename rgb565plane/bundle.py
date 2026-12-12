"""Directory bundle format ``rgb565-plane-batch/v1``.

A bundle is a self-contained directory containing a JSON manifest and separate
little-endian RGB565 and row-aligned A1 files.  Every frame has its own files
and explicit writable intervals; restoration never shares decoder state.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from .codec import restore_packed
from .errors import BundleFormatError, FrameDecodeError
from .model import (
    FORMAT_NAME,
    FORMAT_VERSION,
    BatchRestoreResult,
    FrameFailure,
    PackedFrame,
    RestoredFrame,
)
from .records import append_pixel_records
from .reference import build_writable_interval, row_alpha_bytes

_SAFE_ID = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_name(value: str, fallback: str = "frame") -> str:
    cleaned = _SAFE_ID.sub("_", value).strip("._-")[:80]
    return cleaned or fallback


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_packed_bundle(
    bundle_dir: str | Path,
    packed_frames: list[PackedFrame],
    *,
    batch_id: str | None = None,
    source_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root = Path(bundle_dir)
    frames_dir = root / "frames"
    root.mkdir(parents=True, exist_ok=True)
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)

    batch_identifier = batch_id or root.name
    entries: list[dict[str, Any]] = []
    duplicate_groups: dict[str, list[dict[str, Any]]] = {}

    for packed in packed_frames:
        stem = f"{packed.frame_index:04d}-{safe_name(packed.frame_id)}"
        color_rel = f"frames/{stem}.color.rgb565"
        alpha_rel = f"frames/{stem}.alpha.a1"
        (root / color_rel).write_bytes(packed.color)
        (root / alpha_rel).write_bytes(packed.alpha)

        entry = packed.to_manifest_entry(color_rel, alpha_rel)
        entries.append(entry)

        duplicate_key = packed.source_sha256 or f"{packed.color_sha256}:{packed.alpha_sha256}"
        duplicate_groups.setdefault(duplicate_key, []).append(
            {
                "frame_index": packed.frame_index,
                "frame_id": packed.frame_id,
                "width": packed.width,
                "height": packed.height,
            }
        )

    duplicates = [
        {"content_sha256": key, "frames": group}
        for key, group in duplicate_groups.items()
        if len(group) > 1
    ]

    manifest = {
        "schema": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "batch_id": batch_identifier,
        "byte_order": "little",
        "color_format": {
            "name": "RGB565",
            "red_bits": 5,
            "green_bits": 6,
            "blue_bits": 5,
            "channel_order": "R5G6B5",
            "word_storage": "little_endian",
            "expansion": "bit_replication",
        },
        "alpha_format": {
            "name": "A1",
            "layout": "row_msb",
            "bit_order": "most_significant_bit_first",
            "row_byte_alignment": 1,
            "row_bytes_formula": "ceil(width / 8)",
            "polarity": "transparent_bit_one",
            "threshold_semantics": "source alpha < threshold sets the bit",
            "padding_bits": "zero and never addressed as pixels",
        },
        "frame_count": len(entries),
        "frames": entries,
        "duplicate_content_groups": duplicates,
        "source_manifest": source_manifest or {},
    }

    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report = {
        "schema": "rgb565plane-pack-report/v1",
        "ok": True,
        "batch_id": batch_identifier,
        "bundle_dir": str(root),
        "frame_count": len(entries),
        "pixel_count": sum(frame.pixel_count for frame in packed_frames),
        "color_bytes": sum(len(frame.color) for frame in packed_frames),
        "alpha_bytes": sum(len(frame.alpha) for frame in packed_frames),
        "duplicate_content_groups": duplicates,
        "frames": entries,
    }
    (root / "pack-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def read_manifest(bundle_dir: str | Path) -> dict[str, Any]:
    root = Path(bundle_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise BundleFormatError(
            "manifest.json is missing", details={"bundle_dir": str(root)}
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BundleFormatError(
            "manifest.json is not valid JSON",
            details={"path": str(manifest_path), "error": str(exc)},
        ) from exc
    if manifest.get("schema") != FORMAT_NAME:
        raise BundleFormatError(
            "unexpected bundle schema",
            details={"expected": FORMAT_NAME, "actual": manifest.get("schema")},
        )
    if manifest.get("format_version") != FORMAT_VERSION:
        raise BundleFormatError(
            "unsupported bundle format version",
            details={"expected": FORMAT_VERSION, "actual": manifest.get("format_version")},
        )
    frames = manifest.get("frames")
    if not isinstance(frames, list):
        raise BundleFormatError("manifest.frames must be a list")
    return manifest


def _resolved_bundle_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise BundleFormatError("frame file path must be a non-empty string")
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise BundleFormatError(
            "frame file path escapes the bundle directory",
            details={"relative_path": relative},
        ) from exc
    return candidate


def load_packed_frame(bundle_dir: str | Path, entry: dict[str, Any]) -> PackedFrame:
    root = Path(bundle_dir)
    frame_index = entry.get("frame_index")
    frame_id = entry.get("frame_id")
    try:
        width = int(entry["width"])
        height = int(entry["height"])
    except (KeyError, TypeError, ValueError) as exc:
        raise FrameDecodeError(
            "invalid_manifest_dimensions",
            "frame manifest has invalid width or height",
            frame_id=str(frame_id) if frame_id is not None else None,
            frame_index=int(frame_index) if isinstance(frame_index, int) else None,
            details={"entry": entry},
        ) from exc

    color_path = _resolved_bundle_path(root, entry.get("color_file", ""))
    alpha_path = _resolved_bundle_path(root, entry.get("alpha_file", ""))
    if not color_path.is_file():
        raise FrameDecodeError(
            "missing_color_file",
            "RGB565 color file is missing",
            frame_id=str(frame_id) if frame_id is not None else None,
            frame_index=frame_index if isinstance(frame_index, int) else None,
            details={"path": str(color_path)},
        )
    if not alpha_path.is_file():
        raise FrameDecodeError(
            "missing_alpha_file",
            "A1 alpha file is missing",
            frame_id=str(frame_id) if frame_id is not None else None,
            frame_index=frame_index if isinstance(frame_index, int) else None,
            details={"path": str(alpha_path)},
        )

    color = color_path.read_bytes()
    alpha = alpha_path.read_bytes()
    expected_color = width * height * 2
    expected_alpha = height * row_alpha_bytes(width)
    if len(color) < expected_color:
        raise FrameDecodeError(
            "color_plane_truncated",
            "RGB565 color plane ends before the last pixel",
            frame_id=str(frame_id) if frame_id is not None else None,
            frame_index=frame_index if isinstance(frame_index, int) else None,
            details={"expected_bytes": expected_color, "actual_bytes": len(color)},
        )
    if len(alpha) < expected_alpha:
        raise FrameDecodeError(
            "alpha_plane_truncated",
            "A1 transparent plane has a missing tail or row byte",
            frame_id=str(frame_id) if frame_id is not None else None,
            frame_index=frame_index if isinstance(frame_index, int) else None,
            details={"expected_bytes": expected_alpha, "actual_bytes": len(alpha)},
        )

    expected_color_hash = entry.get("color_sha256")
    expected_alpha_hash = entry.get("alpha_sha256")
    actual_color_hash = hashlib.sha256(color).hexdigest()
    actual_alpha_hash = hashlib.sha256(alpha).hexdigest()
    if expected_color_hash and expected_color_hash != actual_color_hash:
        raise FrameDecodeError(
            "color_checksum_mismatch",
            "RGB565 color file checksum does not match the manifest",
            frame_id=str(frame_id) if frame_id is not None else None,
            frame_index=frame_index if isinstance(frame_index, int) else None,
        )
    if expected_alpha_hash and expected_alpha_hash != actual_alpha_hash:
        raise FrameDecodeError(
            "alpha_checksum_mismatch",
            "A1 alpha file checksum does not match the manifest",
            frame_id=str(frame_id) if frame_id is not None else None,
            frame_index=frame_index if isinstance(frame_index, int) else None,
        )

    return PackedFrame(
        frame_id=str(frame_id or f"frame-{frame_index}"),
        frame_index=int(frame_index) if isinstance(frame_index, int) else 0,
        width=width,
        height=height,
        color=color,
        alpha=alpha,
        alpha_layout=str(entry.get("alpha_layout", "row_msb")),
        alpha_polarity=str(entry.get("alpha_polarity", "transparent_bit_one")),
        alpha_threshold=int(entry.get("alpha_threshold", 128)),
        writable_interval=build_writable_interval(width, height),
        color_sha256=actual_color_hash,
        alpha_sha256=actual_alpha_hash,
        source_sha256=entry.get("source_sha256"),
        backend=str(entry.get("backend", "unknown")),
    )


def restore_bundle(
    bundle_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    pixel_records_path: str | Path | None = None,
    report_path: str | Path | None = None,
    backend: str = "native",
) -> BatchRestoreResult:
    root = Path(bundle_dir)
    manifest = read_manifest(root)
    out_root = Path(output_dir) if output_dir is not None else None
    if out_root is not None:
        out_root.mkdir(parents=True, exist_ok=True)

    records_handle = None
    if pixel_records_path is not None:
        records_path = Path(pixel_records_path)
        records_path.parent.mkdir(parents=True, exist_ok=True)
        records_handle = records_path.open("w", encoding="utf-8")

    result = BatchRestoreResult(
        bundle_dir=str(root),
        output_dir=str(out_root) if out_root is not None else None,
        pixel_records_path=str(pixel_records_path) if pixel_records_path else None,
    )
    batch_id = manifest.get("batch_id") or root.name

    try:
        for entry in manifest["frames"]:
            frame_id = entry.get("frame_id")
            frame_index = entry.get("frame_index")
            try:
                packed = load_packed_frame(root, entry)
                rgba = restore_packed(packed, backend=backend)
                if len(rgba) != packed.width * packed.height * 4:
                    raise FrameDecodeError(
                        "restored_length_mismatch",
                        "restored RGBA length does not match dimensions",
                        frame_id=packed.frame_id,
                        frame_index=packed.frame_index,
                    )

                output_file = None
                if out_root is not None:
                    output_name = (
                        f"{packed.frame_index:04d}-{safe_name(packed.frame_id)}.rgba"
                    )
                    output_path = out_root / output_name
                    output_path.write_bytes(rgba)
                    output_file = output_name

                transparent_count = rgba[3::4].count(0)
                restored = RestoredFrame(
                    frame_id=packed.frame_id,
                    frame_index=packed.frame_index,
                    width=packed.width,
                    height=packed.height,
                    rgba=rgba,
                    transparent_count=transparent_count,
                    opaque_count=packed.pixel_count - transparent_count,
                    color_sha256=packed.color_sha256,
                    alpha_sha256=packed.alpha_sha256,
                    output_file=output_file,
                )
                result.frames.append(restored)
                if records_handle is not None:
                    append_pixel_records(records_handle, packed, batch_id=batch_id)
            except FrameDecodeError as exc:
                result.failures.append(
                    FrameFailure(
                        code=exc.code,
                        reason=exc.message,
                        frame_id=exc.frame_id or (str(frame_id) if frame_id is not None else None),
                        frame_index=exc.frame_index
                        if exc.frame_index is not None
                        else (frame_index if isinstance(frame_index, int) else None),
                        details=exc.details,
                    )
                )
            except OSError as exc:
                result.failures.append(
                    FrameFailure(
                        code="output_write_failed",
                        reason=str(exc),
                        frame_id=str(frame_id) if frame_id is not None else None,
                        frame_index=frame_index if isinstance(frame_index, int) else None,
                    )
                )
    finally:
        if records_handle is not None:
            records_handle.close()

    if report_path is not None:
        report_file = Path(report_path)
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(
            json.dumps(result.report(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    elif out_root is not None:
        (out_root / "restore-report.json").write_text(
            json.dumps(result.report(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return result
