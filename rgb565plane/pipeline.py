"""Directory-to-bundle and bundle-to-directory batch pipelines."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .bundle import restore_bundle as restore_bundle_impl
from .bundle import write_packed_bundle
from .codec import pack_batch
from .errors import BundleFormatError
from .model import DEFAULT_ALPHA_THRESHOLD, Frame

_RAW_NAME = re.compile(
    r"^(?P<id>.+)_(?P<width>\d+)x(?P<height>\d+)\.rgba$",
    re.IGNORECASE,
)


def load_input_manifest(input_dir: str | Path) -> dict[str, Any]:
    root = Path(input_dir)
    for name in ("manifest.json", "batch.json", "input.json"):
        path = root / name
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise BundleFormatError(
                    f"input manifest {name} is not valid JSON",
                    details={"path": str(path), "error": str(exc)},
                ) from exc
            if not isinstance(data, dict) or not isinstance(data.get("frames"), list):
                raise BundleFormatError(
                    f"input manifest {name} must contain a frames list",
                    details={"path": str(path)},
                )
            return data
    return {"schema": "rgb565plane-raw-directory/v1", "frames": []}


def _frames_from_manifest(root: Path, manifest: dict[str, Any],
                          default_threshold: int) -> list[Frame]:
    frames: list[Frame] = []
    for index, spec in enumerate(manifest["frames"]):
        if not isinstance(spec, dict):
            raise BundleFormatError("each input frame must be an object")
        frame_id = str(spec.get("id") or spec.get("frame_id") or f"frame-{index:04d}")
        width = int(spec["width"])
        height = int(spec["height"])
        relative = spec.get("path") or spec.get("file") or spec.get("rgba")
        if not relative:
            raise BundleFormatError(
                "input frame has no RGBA path",
                details={"frame_id": frame_id, "frame_index": index},
            )
        path = Path(relative)
        if not path.is_absolute():
            path = root / path
        if not path.is_file():
            raise BundleFormatError(
                "input RGBA file is missing",
                details={"frame_id": frame_id, "path": str(path)},
            )
        threshold = int(spec.get("alpha_threshold", default_threshold))
        frames.append(
            Frame(
                frame_id=frame_id,
                width=width,
                height=height,
                rgba=path.read_bytes(),
                alpha_threshold=threshold,
                source_path=str(path),
            )
        )
    return frames


def _frames_from_raw_directory(root: Path, default_threshold: int) -> list[Frame]:
    frames: list[Frame] = []
    for path in sorted(root.glob("*.rgba")):
        match = _RAW_NAME.match(path.name)
        if not match:
            raise BundleFormatError(
                "raw RGBA filename must use <id>_<width>x<height>.rgba or provide manifest.json",
                details={"filename": path.name},
            )
        frames.append(
            Frame(
                frame_id=match.group("id"),
                width=int(match.group("width")),
                height=int(match.group("height")),
                rgba=path.read_bytes(),
                alpha_threshold=default_threshold,
                source_path=str(path),
            )
        )
    if not frames:
        raise BundleFormatError(
            "input directory contains no manifest frames or *_WxH.rgba files",
            details={"input_dir": str(root)},
        )
    return frames


def pack_directory(
    input_dir: str | Path,
    output_bundle: str | Path,
    *,
    alpha_threshold: int = DEFAULT_ALPHA_THRESHOLD,
    backend: str = "native",
) -> dict[str, Any]:
    root = Path(input_dir)
    if not root.is_dir():
        raise BundleFormatError("input path is not a directory", details={"path": str(root)})

    manifest = load_input_manifest(root)
    if manifest.get("frames"):
        frames = _frames_from_manifest(root, manifest, alpha_threshold)
        source_manifest = manifest
    else:
        frames = _frames_from_raw_directory(root, alpha_threshold)
        source_manifest = None

    packed = pack_batch(frames, backend=backend)
    return write_packed_bundle(
        output_bundle,
        packed,
        batch_id=Path(output_bundle).name,
        source_manifest=source_manifest,
    )


def restore_directory(
    bundle_dir: str | Path,
    output_dir: str | Path,
    *,
    emit_pixel_records: bool = True,
    backend: str = "native",
) -> Any:
    output = Path(output_dir)
    records_path = output / "pixel-records.jsonl" if emit_pixel_records else None
    report_path = output / "restore-report.json"
    return restore_bundle_impl(
        bundle_dir,
        output,
        pixel_records_path=records_path,
        report_path=report_path,
        backend=backend,
    )
