# icodump — streaming ICO/CUR directory reader

A fresh, dependency-free C11 tool that reads the directory of Windows icon
(`.ico`) and cursor (`.cur`) resource files and reports every entry in
declared order, together with a full-file Python reference implementation
used to verify the C output byte for byte.

## What it reports

For each directory entry, in file order (duplicates are never merged or
reordered):

- **order** — zero-based index in the directory
- **type** — embedded image kind: `png`, `bmp` (DIB), `unknown`, or `none`
- **size** — width/height from the directory (raw byte 0 reported as 256)
- **bit depth** — bits per pixel decoded from the embedded PNG IHDR or DIB
  header (`null` when the image cannot be probed)
- **data range** — declared `offset`, `size`, and absolute `end`
- **hotspot semantics** — CUR entries carry `hotspot {x, y}`; ICO entries
  carry `planes` / `dir_bit_count`. The two never appear in the same entry.
- **error positions** — every problem is reported with its absolute file
  offset, and a broken entry never affects the entries that follow it

Handled edge cases include empty images (size 0), duplicate dimensions,
negative offsets (directory offset with the int32 sign bit set), truncated
PNG data (missing `IEND`, partial chunk headers, chunk overruns), truncated
directories (trailing entries cut off mid-record), out-of-range data, and
malformed headers.

## Constraints

- Per-file parser state is a fixed 8208 bytes (`./icodump --state-size`),
  far below the 128 KiB budget; image payloads are seeked over, never
  buffered.
- Directory range and file-type validation are always performed (they are
  part of the accuracy cost), and a changed data range fails comparison
  even when the entry count is correct.

## Build, test, benchmark

```sh
make          # builds ./icodump
make test     # generates fixtures, diffs C output vs Python reference
make bench    # 256 MiB synthetic file, requires >= 150 MB/s
```

## Layout

- `src/icoreader.h`, `src/icoreader.c` — streaming reader (fixed 8 KiB
  scratch buffer, `pread`-based, no per-entry allocation)
- `src/main.c` — `icodump` CLI emitting JSON Lines
- `tests/reference.py` — independent full-file Python implementation
- `tests/gen_fixtures.py` — synthetic ICO/CUR fixture generator
- `tests/run_tests.py` — byte-exact C-vs-reference comparison plus
  semantic cross-checks (order, range consistency, ICO/CUR state
  separation, duplicate preservation, state-size limit)
- `tests/bench.py` — throughput benchmark
