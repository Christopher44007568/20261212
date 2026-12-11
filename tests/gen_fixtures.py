#!/usr/bin/env python3
"""Generate ICO/CUR fixtures covering the directory-parser edge cases."""

import os
import struct
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "fixtures")


def chunk(typ, payload):
    return (struct.pack(">I", len(payload)) + typ + payload
            + struct.pack(">I", zlib.crc32(typ + payload) & 0xFFFFFFFF))


def png(width, height, bit_depth=8, color_type=6, extra=(), iend=True):
    out = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type,
                       0, 0, 0)
    out += chunk(b"IHDR", ihdr)
    for typ, payload in extra:
        out += chunk(typ, payload)
    out += chunk(b"IDAT", b"\x78\x9c\x63\x60\x00\x00\x00\x02\x00\x01")
    if iend:
        out += chunk(b"IEND", b"")
    return out


def bmp(width, height, bpp=32, core=False):
    if core:
        hdr = struct.pack("<IHHHH", 12, width, height * 2, 1, bpp)
        row = ((width * bpp + 31) // 32) * 4
        return hdr + b"\x00" * (row * height)
    row = ((width * bpp + 31) // 32) * 4
    img = row * height
    mask = ((width + 31) // 32) * 4 * height
    hdr = struct.pack("<IiiHHIIiiII", 40, width, height * 2, 1, bpp, 0,
                      img, 2835, 2835, 0, 0)
    return hdr + b"\x00" * (img + mask)


def icon(file_type, entries, reserved=0, count_override=None):
    """entries: list of dicts with keys w,h,colors,resv,fa,fb,data
    or explicit size/offset overrides."""
    count = count_override if count_override is not None else len(entries)
    out = struct.pack("<HHH", reserved, file_type, count)
    offset = 6 + 16 * count
    dirs = b""
    blob = b""
    for e in entries:
        data = e.get("data", b"")
        size = e.get("size", len(data))
        off = e.get("offset", offset)
        dirs += struct.pack("<BBBBHHII", e.get("w", 0), e.get("h", 0),
                            e.get("colors", 0), e.get("resv", 0),
                            e.get("fa", 1), e.get("fb", 32), size, off)
        if "offset" not in e:
            offset += len(data)
            blob += data
        elif "data" in e:
            blob += data
    return out + dirs + blob


def entry(w, h, data, **kw):
    d = {"w": w, "h": h, "data": data}
    d.update(kw)
    return d


def write(name, blob):
    with open(os.path.join(FIX, name), "wb") as f:
        f.write(blob)


def main():
    os.makedirs(FIX, exist_ok=True)

    # 1. Valid ICO, three PNG entries incl. 256x256 (raw byte 0).
    write("ok_png_multi.ico", icon(1, [
        entry(16, 16, png(16, 16)),
        entry(32, 32, png(32, 32)),
        entry(0, 0, png(256, 256)),
    ]))

    # 2. Valid ICO, BMP entries with duplicate sizes (no dedup allowed).
    write("ok_bmp_dup.ico", icon(1, [
        entry(32, 32, bmp(32, 32, 32)),
        entry(32, 32, bmp(32, 32, 8)),
        entry(16, 16, bmp(16, 16, 24)),
    ]))

    # 3. Duplicate PNG sizes, same dimensions three times.
    write("dup_png.ico", icon(1, [
        entry(32, 32, png(32, 32, 8, 2)),
        entry(32, 32, png(32, 32, 8, 6)),
        entry(32, 32, png(32, 32, 1, 3), fa=1, fb=1),
    ]))

    # 4. Valid CUR with hotspots, PNG + BMP.
    write("ok_cur.cur", icon(2, [
        entry(32, 32, png(32, 32), fa=4, fb=5),
        entry(16, 16, bmp(16, 16, 32), fa=0, fb=15),
    ]))

    # 5. Empty image (size 0) between valid entries.
    write("empty_image.ico", icon(1, [
        entry(16, 16, png(16, 16)),
        entry(24, 24, b"", size=0),
        entry(32, 32, png(32, 32)),
    ]))

    # 6. Negative offset (int32) then a valid entry.
    neg = icon(1, [
        entry(16, 16, b"", size=64, offset=0x80000010),
        entry(32, 32, png(32, 32)),
    ])
    write("negative_offset.ico", neg)

    # 7. Truncated PNG variants: no IEND, overrun chunk, partial header.
    p = png(16, 16, iend=False)
    write("png_no_iend.ico", icon(1, [entry(16, 16, p)]))

    over = png(16, 16)
    write("png_overrun.ico", icon(1, [
        entry(16, 16, over, size=len(over) - 10)]))

    part = png(16, 16)[:33 + 5]  # sig + IHDR chunk + 5 stray bytes
    write("png_partial_chunk.ico", icon(1, [entry(16, 16, part)]))

    # 8. Range overflow: offset + size past EOF.
    write("range_overflow.ico", icon(1, [
        entry(16, 16, png(16, 16)),
        entry(32, 32, b"", size=500, offset=0xFFFFFE00),
    ]))

    # 9. Truncated directory: count says 4, file ends mid 3rd record.
    full = icon(1, [
        entry(16, 16, png(16, 16)),
        entry(32, 32, png(32, 32)),
        entry(48, 48, png(48, 48)),
        entry(64, 64, png(64, 64)),
    ])
    cut = 6 + 16 * 2 + 5  # two full records + 5 bytes of the third
    write("truncated_dir.ico", full[:cut])

    # 10. Bad header fields.
    write("bad_reserved.ico", icon(1, [entry(16, 16, png(16, 16))],
                                 reserved=3))
    write("bad_type.ico", icon(7, [entry(16, 16, png(16, 16))]))

    # 11. Tiny file smaller than the 6-byte header.
    write("tiny.ico", b"\x00\x00\x01")

    # 12. Mixed errors: broken entries must not affect later ones.
    write("mixed_errors.ico", icon(1, [
        entry(16, 16, png(16, 16)),
        entry(24, 24, png(24, 24, iend=False)),
        entry(32, 32, bmp(32, 32, 24)),
        entry(48, 48, b"", size=100, offset=0xFFFFFF00),
        entry(64, 64, png(64, 64)),
    ]))

    # 13. CUR hotspot fields must not leak into ICO state and vice versa.
    write("cur_fields.cur", icon(2, [
        entry(32, 32, png(32, 32), fa=11, fb=22),
    ]))
    write("ico_fields.ico", icon(1, [
        entry(32, 32, png(32, 32), fa=1, fb=32),
    ]))

    # 14. Zero entries.
    write("zero_count.ico", struct.pack("<HHH", 0, 1, 0))

    # 15. Entry reserved byte nonzero.
    write("entry_reserved.ico", icon(1, [
        entry(16, 16, png(16, 16), resv=9),
    ]))

    # 16. Unknown image blob.
    write("unknown_blob.ico", icon(1, [
        entry(16, 16, b"\x01\x02\x03\x04" * 8),
    ]))

    # 17. BITMAPCOREHEADER (DIB size 12) entry.
    write("bmp_core.ico", icon(1, [
        entry(16, 16, bmp(16, 16, 24, core=True)),
    ]))

    # 18. BMP image data too short for its info header.
    write("bmp_short.ico", icon(1, [
        entry(16, 16, struct.pack("<IiiH", 40, 16, 32, 1)),
    ]))

    # 19. PNG with bad IHDR length.
    bad_ihdr = (b"\x89PNG\r\n\x1a\n"
                + chunk(b"IHDR", b"\x00" * 10)
                + chunk(b"IEND", b""))
    write("png_bad_ihdr.ico", icon(1, [entry(16, 16, bad_ihdr)]))

    print("fixtures written to", FIX)


if __name__ == "__main__":
    main()
