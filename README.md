# bc1guard

`bc1guard` is a from-scratch BC1/DXT1 decoder and audit toolkit for images whose
width or height is not a multiple of four. It produces exact RGBA pixels,
transparent/opaque classification, per-pixel compressed-block identity,
per-block write ranges, and explicit tail-block state.

The implementation is C++20 with no third-party runtime dependencies. A
standard-library Python acceptance suite acts as an independent oracle and runs
the CLI end to end.

## Why the tail case is safe

BC1 data is a row-major grid of fixed 8-byte blocks. The true grid dimensions are

```text
block_columns = ceil(width / 4)
block_rows    = ceil(height / 4)
block_id      = block_y * block_columns + block_x
source_offset = block_id * 8
```

Using `width / 4` as the block stride makes a right-edge block alias a block in
the next block row. `bc1guard` always uses `ceil(width / 4)`, so an edge block
reads its own eight bytes.

Every destination pixel is clipped with `x < width` and `y < height`. The RGBA
output is tightly packed with row stride `width * 4`; padded 4x4 texels outside
the image are never written. Palettes are local to each block call, and the
decoder keeps no frame, palette, or cursor state. Consecutive frames therefore
cannot reuse a previous frame's endpoints or selector table.

## Output contract

Raw BC1 blocks use little-endian RGB565 endpoints followed by four index bytes.
Each index byte contains four 2-bit indices in `x = 0..3` order, with the first
pixel in bits `0..1`.

The decoder emits RGBA8 bytes in memory/file order:

- RGB565 expansion uses bit replication:
  `r8 = (r5 << 3) | (r5 >> 2)`, and similarly for 6-bit green.
- When `endpoint0 > endpoint1`, the four colors are opaque and the interpolated
  entries use integer truncation:
  `color2 = (2*c0 + c1) / 3`, `color3 = (c0 + 2*c1) / 3`.
- When `endpoint0 <= endpoint1`, including equality, the one-bit-alpha BC1
  mode is used. Color 2 is `(c0 + c1) / 2`; selector 3 is `RGBA(0,0,0,0)`.

For each decode the CLI can write:

| Artifact | Format | Meaning |
|---|---|---|
| `--output` | raw `width*height*4` bytes | Exact RGBA8 image |
| `--class-output` | `width*height` bytes | `0` opaque, `1` fully transparent |
| `--block-id-output` | `width*height` little-endian `uint32` | True grid block ID for each pixel |
| `--audit-output` | JSON (`bc1guard-audit/v1`) | Layout, palette, row write ranges, tails, extent |

The audit JSON includes one record per block with its source offset, endpoints,
`transparent_mode`, four RGBA palette entries, valid clipping rectangle,
written-pixel count, byte count, and per-row output offsets. Its `tail_blocks`
array reports every block with `valid_width < 4` or `valid_height < 4`, including
missing columns/rows and the number of padded 4x4 positions outside the image.

## Build and verify

Requirements: `g++` with C++20 support (tested with GCC 13.3) and Python 3.12
standard library.

```bash
make all test
python3 tools/acceptance.py
```

Or run the complete reproducible gate:

```bash
./run_acceptance.sh
```

The acceptance report is written to
`artifacts/acceptance-report.json`. The latest local run contains 758 checks
across 43 generated cases and passes all gates. The C++ test binary itself also
runs 741,921 checks, including all 65,536 index masks for five endpoint pairs.

The verification matrix explicitly covers:

- empty `0x0` and zero-width images;
- widths/heights with residues 1, 2, and 3, including one-pixel rows/columns;
- missing right and bottom edges and 5x5 block-grid identity;
- all-transparent selector 3 with equal endpoints and a bright `c1`;
- constant duplicate indices 0, 1, 2, and 3 plus exhaustive index patterns;
- extreme RGB565 values, endpoint ordering branches, and arbitrary colors;
- randomized shapes and deterministic random blocks;
- truncated and trailing input;
- a three-frame sequence with different dimensions and palettes, followed by a
  replay of the first frame.

An AddressSanitizer and UndefinedBehaviorSanitizer build is available with:

```bash
make asan
```

## CLI examples

Decode one raw BC1 frame and write all audit maps:

```bash
./build/bc1guard decode \
  --width 5 --height 5 \
  --input edge.bc1 \
  --output edge.rgba \
  --class-output edge.class.u8 \
  --block-id-output edge.blockids.u32 \
  --audit-output edge.audit.json
```

For consecutive frames, the project uses a simple documented container,
`BC1SEQv1`:

```text
magic                 8 bytes = "BC1SEQv1"
frame_count           uint32 little-endian
repeat per frame:
  width               uint32 little-endian
  height              uint32 little-endian
  payload_size        uint64 little-endian
  bc1_payload         payload_size bytes
```

```bash
./build/bc1guard sequence --input frames.bc1seq --outdir frames-out
```

Each frame gets `frame-NNNN.rgba`, `frame-NNNN.class.u8`,
`frame-NNNN.blockids.u32`, and `frame-NNNN.audit.json`.

## Performance and memory contract

The optimized color path precomputes the four local palette colors and uses
SSSE3 `pshufb` row expansion for complete 4x4 blocks. Partial edge blocks use the
same clipped scalar path. The benchmark compares it with a direct per-pixel
elementwise interpreter that reconstructs the block and palette for every
pixel.

```bash
./build/bc1guard bench --width 4097 --height 4097 --repeats 7 \
  --json artifacts/benchmark-report.json
./build/bc1guard memory-probe --width 4097 --height 4097 \
  --json artifacts/memory-report.json
```

On the reference machine (AMD Ryzen 7 9700X, GCC 13.3, `-O3 -march=native`),
the final 4097x4097 acceptance run measured:

- optimized median: `0.010208293 s` for 16,785,409 pixels;
- elementwise median: `0.095404481 s`;
- median speedup: `9.345782x`, above the required `7x`;
- fast and elementwise outputs have identical FNV-1a checksums;
- decoder heap scratch: `0` bytes;
- measured peak-RSS auxiliary ratio against the 67,141,636-byte RGBA output:
  `3.85552%`, below the `10%` limit.

The exact machine-specific numbers are always saved in the JSON reports.

## C++ API

The public header is `include/bc1guard/bc1guard.hpp`. The fastest entry point is:

```cpp
bc1guard::Layout layout;
bc1guard::StatusCode status = bc1guard::make_layout(width, height, layout, status);

std::vector<uint8_t> rgba(layout.output_bytes);
status = bc1guard::decode_rgba(
    input.data(), input.size(), width, height,
    rgba.data(), rgba.size());
```

Use `bc1guard::decode_audit` when block identities, classifications, write
ranges, and tail states are required. It returns all diagnostic arrays and
records in one stateless call.

## Layout

```text
include/bc1guard/bc1guard.hpp   Public C++ API and report types
src/bc1.cpp                    Layout, palette, SIMD fast path, audit oracle path
src/cli.cpp                    decode and BC1SEQv1 sequence commands
bench/bench_bc1.cpp             7x baseline benchmark and memory probe
tests/test_bc1.cpp             Native contract and exhaustive checks
tools/acceptance.py            Independent Python oracle and end-to-end gates
run_acceptance.sh              One-command build, unit tests, and acceptance
```

The tool consumes raw BC1 block payloads. A DDS file can be converted by
stripping its 128-byte header for an unextended `DXT1` resource or by passing the
embedded BC1 payload to the API/CLI.

Repository initialized for 20261212.
