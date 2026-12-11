#!/usr/bin/env python3
"""Throughput benchmark: builds a large multi-image ICO and times icodump."""

import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ICODUMP = os.path.join(ROOT, "icodump")

MIN_MB_S = 150.0
TARGET_BYTES = 256 * 1024 * 1024


def chunk(typ, payload):
    return (struct.pack(">I", len(payload)) + typ + payload
            + struct.pack(">I", zlib.crc32(typ + payload) & 0xFFFFFFFF))


def png_blob(payload_bytes):
    ihdr = struct.pack(">IIBBBBB", 64, 64, 8, 6, 0, 0, 0)
    out = [b"\x89PNG\r\n\x1a\n", chunk(b"IHDR", ihdr)]
    left = payload_bytes
    while left > 0:
        n = min(left, 1 << 20)
        out.append(chunk(b"IDAT", b"\x00" * n))
        left -= n
    out.append(chunk(b"IEND", b""))
    return b"".join(out)


def bmp_blob(payload_bytes):
    hdr = struct.pack("<IiiHHIIiiII", 40, 64, 128, 1, 32, 0,
                      payload_bytes, 2835, 2835, 0, 0)
    return hdr + b"\x00" * payload_bytes


def build(path):
    per_image = 512 * 1024
    count = TARGET_BYTES // per_image
    blobs = [png_blob(per_image - 128), bmp_blob(per_image - 128)]
    with open(path, "wb") as f:
        f.write(struct.pack("<HHH", 0, 1, count))
        offset = 6 + 16 * count
        for i in range(count):
            data = blobs[i % 2]
            f.write(struct.pack("<BBBBHHII", 64, 64, 0, 0, 1, 32,
                                len(data), offset))
            offset += len(data)
        for i in range(count):
            f.write(blobs[i % 2])
    return count


def main():
    tmp = tempfile.mkdtemp(prefix="icobench_")
    big = os.path.join(tmp, "big.ico")
    count = build(big)
    size = os.path.getsize(big)

    start = time.perf_counter()
    proc = subprocess.run([ICODUMP, big], capture_output=True, text=True)
    elapsed = time.perf_counter() - start
    if proc.returncode != 0:
        print("icodump failed:", proc.stderr)
        return 1
    lines = proc.stdout.splitlines()
    summary = json.loads(lines[-1])
    if summary["entries_reported"] != count or summary["total_errors"] != 0:
        print("bench parse mismatch:", lines[-1])
        return 1

    speed = size / elapsed / (1024 * 1024)
    print("file: %.1f MiB, %d entries" % (size / (1024 * 1024), count))
    print("parse time: %.3f s" % elapsed)
    print("throughput: %.1f MB/s (minimum %.0f MB/s)" % (speed, MIN_MB_S))

    state = int(subprocess.run([ICODUMP, "--state-size"],
                               capture_output=True, text=True).stdout)
    print("per-file parser state: %d bytes (limit 131072)" % state)

    os.unlink(big)
    os.rmdir(tmp)

    ok = speed >= MIN_MB_S and state < 128 * 1024
    print("BENCH", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
