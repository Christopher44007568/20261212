#!/usr/bin/env python3
"""Full-file reference implementation of the ICO/CUR directory reader.

Reads the whole file into memory and emits the same JSONL stream as the C
icodump binary. The test harness compares both outputs byte for byte.
"""

import json
import struct
import sys

PNG_SIG = b"\x89PNG\r\n\x1a\n"
DIB_SIZES = {12, 40, 52, 56, 108, 124}


def err(pos, code, msg):
    return {"code": code, "position": pos, "message": msg}


def png_check(data, base, size, entry):
    limit = base + size
    p = base + 8
    while True:
        if p + 8 > limit:
            if p == limit:
                entry["errors"].append(err(
                    p, "PNG_NO_IEND",
                    "png IEND chunk not found within image data"))
            else:
                entry["errors"].append(err(
                    p, "TRUNCATED_PNG",
                    "partial png chunk header at end of image data"))
            return
        length = struct.unpack_from(">I", data, p)[0]
        ctype = data[p + 4:p + 8]
        cend = p + 12 + length
        if cend > limit:
            entry["errors"].append(err(
                p, "TRUNCATED_PNG", "png chunk overruns image data"))
            return
        if ctype == b"IHDR":
            if length != 13:
                entry["errors"].append(err(
                    p, "PNG_BAD_IHDR", "png IHDR chunk length is not 13"))
                return
            ihdr = data[p + 8:p + 21]
            entry["image_width"] = struct.unpack_from(">I", ihdr, 0)[0]
            entry["image_height"] = struct.unpack_from(">I", ihdr, 4)[0]
            depth = ihdr[8]
            samples = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(ihdr[9], 0)
            if samples:
                entry["bit_depth"] = depth * samples
        elif ctype == b"IEND":
            return
        p = cend


def bmp_check(data, off, size, entry):
    dib = struct.unpack_from("<I", data, off)[0]
    if size < 16:
        entry["errors"].append(err(
            off + size, "BMP_HEADER_TRUNCATED",
            "bitmap info header extends past image data"))
        return
    if dib == 12:
        entry["bit_depth"] = struct.unpack_from("<H", data, off + 10)[0]
        entry["image_width"] = struct.unpack_from("<H", data, off + 4)[0]
        entry["image_height"] = struct.unpack_from("<H", data, off + 6)[0] // 2
    else:
        entry["bit_depth"] = struct.unpack_from("<H", data, off + 14)[0]
        entry["image_width"] = struct.unpack_from("<I", data, off + 4)[0]
        h = struct.unpack_from("<i", data, off + 8)[0]
        entry["image_height"] = (h // 2) & 0xFFFFFFFF


def parse(data):
    lines = []
    file_size = len(data)
    header_errors = []
    type_raw = 0
    count = 0
    if file_size < 6:
        header_errors.append(err(
            file_size, "TRUNCATED_HEADER",
            "file is smaller than the 6-byte icon directory header"))
    else:
        reserved, type_raw, count = struct.unpack_from("<HHH", data, 0)
        if reserved != 0:
            header_errors.append(err(0, "BAD_RESERVED",
                                     "reserved field must be 0"))
        if type_raw not in (1, 2):
            header_errors.append(err(2, "BAD_TYPE",
                                     "type must be 1 (ICO) or 2 (CUR)"))
        if 6 + count * 16 > file_size:
            header_errors.append(err(file_size, "DIRECTORY_TRUNCATED",
                                     "directory extends past end of file"))
    file_type = {1: "ico", 2: "cur"}.get(type_raw, "unknown")
    lines.append({"kind": "header", "file_size": file_size,
                  "file_type": file_type, "entry_count": count,
                  "errors": header_errors})

    total_errors = len(header_errors)
    entries_with_errors = 0
    for i in range(count):
        rec = 6 + i * 16
        raw = b"\x00" * 16
        errors = []
        truncated = rec + 16 > file_size
        if truncated:
            if rec < file_size:
                raw = data[rec:file_size] + b"\x00" * (rec + 16 - file_size)
            errors.append(err(rec, "TRUNCATED_ENTRY",
                              "directory entry extends past end of file"))
        else:
            raw = data[rec:rec + 16]
        (w, h, colors, resv, fa, fb, size, off) = struct.unpack(
            "<BBBBHHII", raw)
        entry = {
            "kind": "entry",
            "index": i,
            "width": 256 if w == 0 else w,
            "height": 256 if h == 0 else h,
            "color_count": colors,
            "image_type": "none",
            "bit_depth": None,
            "image_width": None,
            "image_height": None,
            "data": {"offset": off, "size": size, "end": off + size},
            "errors": errors,
        }
        if type_raw == 2:
            entry["hotspot"] = {"x": fa, "y": fb}
        else:
            entry["planes"] = fa
            entry["dir_bit_count"] = fb
        if not truncated:
            if resv != 0:
                errors.append(err(rec + 3, "ENTRY_RESERVED_NONZERO",
                                  "entry reserved byte must be 0"))
            if size == 0:
                errors.append(err(rec + 8, "EMPTY_IMAGE",
                                  "image data size is 0"))
            elif off >= 0x80000000:
                errors.append(err(rec + 12, "NEGATIVE_OFFSET",
                                  "image offset is negative when read as int32"))
            elif off + size > file_size:
                errors.append(err(rec + 12, "RANGE_OVERFLOW",
                                  "image data range extends past end of file"))
            else:
                head = data[off:off + min(size, 16)]
                if size >= 8 and head[:8] == PNG_SIG:
                    entry["image_type"] = "png"
                    png_check(data, off, size, entry)
                elif size >= 4 and struct.unpack_from("<I", head)[0] in DIB_SIZES:
                    entry["image_type"] = "bmp"
                    bmp_check(data, off, size, entry)
                else:
                    entry["image_type"] = "unknown"
                    errors.append(err(off, "UNKNOWN_IMAGE_TYPE",
                                      "image data is neither PNG nor DIB"))
        total_errors += len(errors)
        if errors:
            entries_with_errors += 1
        lines.append(entry)

    lines.append({"kind": "summary", "entries_reported": count,
                  "entries_with_errors": entries_with_errors,
                  "total_errors": total_errors})
    return lines


def dump(obj):
    # Match the C field order: entry hotspot/planes keys come after "data".
    if obj.get("kind") == "entry":
        ordered = {"kind": obj["kind"], "index": obj["index"],
                   "width": obj["width"], "height": obj["height"],
                   "color_count": obj["color_count"],
                   "image_type": obj["image_type"],
                   "bit_depth": obj["bit_depth"],
                   "image_width": obj["image_width"],
                   "image_height": obj["image_height"],
                   "data": obj["data"]}
        for key in ("hotspot", "planes", "dir_bit_count"):
            if key in obj:
                ordered[key] = obj[key]
        ordered["errors"] = obj["errors"]
        obj = ordered
    return json.dumps(obj, separators=(",", ":"))


def main():
    with open(sys.argv[1], "rb") as f:
        data = f.read()
    for obj in parse(data):
        print(dump(obj))


if __name__ == "__main__":
    main()
