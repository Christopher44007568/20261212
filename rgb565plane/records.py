"""JSONL diagnostic record streaming."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .model import PackedFrame
from .reference import iter_pixel_records


def write_pixel_records(
    path: str | Path,
    packed_frames: Iterable[PackedFrame],
    batch_id: str | None = None,
) -> int:
    """Write one JSON object per pixel and return the record count."""
    record_count = 0
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for packed in packed_frames:
            for record in iter_pixel_records(packed, batch_id=batch_id):
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
                handle.write("\n")
                record_count += 1
    return record_count


def append_pixel_records(
    handle,
    packed: PackedFrame,
    batch_id: str | None = None,
) -> int:
    record_count = 0
    for record in iter_pixel_records(packed, batch_id=batch_id):
        handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
        handle.write("\n")
        record_count += 1
    return record_count
