#!/usr/bin/env python3
"""Generate a small deterministic RGB565/A1 batch input for CLI examples."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def write_rgba(path: Path, width: int, height: int, kind: str) -> None:
    pixels = width * height
    data = bytearray(pixels * 4)
    for index in range(pixels):
        offset = index * 4
        if kind == "black":
            data[offset:offset + 4] = bytes((0, 0, 0, 255))
        elif kind == "white":
            data[offset:offset + 4] = bytes((255, 255, 255, 255))
        else:
            data[offset] = (index * 37 + width) & 0xFF
            data[offset + 1] = (index * 91 + height) & 0xFF
            data[offset + 2] = (index * 17) & 0xFF
            data[offset + 3] = (0, 1, 127, 128, 255)[index % 5]
    path.write_bytes(data)


def main() -> int:
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "demo-input"
    output.mkdir(parents=True, exist_ok=True)

    write_rgba(output / "black_2x2.rgba", 2, 2, "black")
    write_rgba(output / "white_3x1.rgba", 3, 1, "white")
    write_rgba(output / "edge_5x3.rgba", 5, 3, "pattern")

    manifest = {
        "schema": "rgb565plane-input/v1",
        "frames": [
            {"id": "all-black-2x2", "width": 2, "height": 2, "path": "black_2x2.rgba"},
            {"id": "all-white-3x1-odd-width", "width": 3, "height": 1, "path": "white_3x1.rgba"},
            {"id": "edge-pattern-5x3", "width": 5, "height": 3, "path": "edge_5x3.rgba"},
            {"id": "duplicate-edge-pattern", "width": 5, "height": 3, "path": "edge_5x3.rgba"},
        ],
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"demo input written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
