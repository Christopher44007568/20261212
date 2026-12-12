# rlp-stream

Streaming RLP (Recursive Length Prefix) decoder with chunk-boundary-invariant
events. Zero dependencies.

## Output

- **Value tree** — `decode` / `decode_sequence` / chunked `TreeBuilder`
  produce `Node { id, start, end, depth, value }`.
- **Empty-value kinds** — empty string `0x80` (`Value::Bytes(vec![])`) and
  empty list `0xc0` (`Value::List(vec![])`) are distinct and never merged.
- **Raw byte ranges** — every node/event carries `start..end`, the exact
  input range of the item (header + payload).
- **Nesting depth** — every node/event carries its depth (root = 0).
- **First error position** — `DecodeError { pos, kind }` stops decoding at
  the exact offset of the first problem.

## Streaming guarantees

- Events are a pure function of the byte stream: any chunking of the same
  bytes yields exactly the same event sequence and terminal error as parsing
  the whole buffer at once (verified by tests for every corpus entry,
  including all error cases).
- Decoder bookkeeping is bounded: one 32-byte frame per open list plus a
  9-byte header scratch buffer — far below 128 KiB at the default depth
  limit of 1024 (`Decoder::state_bytes`).
- Duplicate objects are never merged: each item gets a unique `id` in decode
  order plus its own raw range.
- A half-finished list is never committed (`ListEnd`/tree attachment only at
  completion), and a truncated length never consumes bytes belonging to the
  next object: item ends are checked against the enclosing list boundary
  before any payload byte is read.

## Errors

| Kind | Meaning | `pos` |
| --- | --- | --- |
| `LengthOverflow` | declared length overflows `u64` | item prefix byte |
| `Truncated` | item end crosses enclosing list end | item prefix byte |
| `TrailingBytes` | bytes after the top-level value (single-value mode) | first extra byte |
| `UnexpectedEnd` | input ended mid-item (from `finish`) | bytes fed so far |
| `NestingTooDeep` | nesting past the depth limit | list prefix byte |

Non-minimal ("non-canonical") long forms are accepted; length prefixes are
verified structurally.

## Usage

```rust
use rlp_stream::{Decoder, Event, TreeBuilder, decode};

// One-shot value tree:
let root = decode(&[0xc7, 0xc0, 0xc1, 0xc0, 0xc3, 0xc0, 0xc1, 0xc0])?;

// Chunked streaming with bounded memory:
let mut dec = Decoder::new();           // or Decoder::sequence()
let mut events: Vec<Event> = Vec::new();
dec.feed(chunk1, &mut events)?;
dec.feed(chunk2, &mut events)?;
dec.finish(&mut events)?;

// Chunked tree building:
let mut tb = TreeBuilder::new();
tb.feed(chunk1)?;
tb.feed(chunk2)?;
let root = tb.finish()?;
# Ok::<(), rlp_stream::DecodeError>(())
```

## Performance

`cargo run --release --bin bench` (length verification and object-identity
tracking always enabled):

| Workload | Throughput |
| --- | --- |
| tx batch (nested lists, whole / 64 KiB chunks) | ~2.4 GB/s |
| 1-byte items worst case | ~620 MB/s |
| 1 MiB bulk strings | >20 GB/s |

Worst measured case is ~2x the 300 MB/s target; whole-buffer and chunked
runs produce identical event checksums.

## Tests

`cargo test` — conformance (empty values, ranges, depths, duplicates),
error semantics (overflow, truncation, trailing, unexpected end, depth
limit), chunk-equivalence over fixed and random splits, randomized
round-trip with per-node range verification, and the <128 KiB state bound.
