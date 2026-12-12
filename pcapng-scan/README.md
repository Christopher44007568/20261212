# pcapng-scan

Streaming pcapng scanner: walks a pcapng stream block-by-block from any
`io::Read` and emits per-block events plus a final summary. Built for
mixed-interface captures where bad blocks must never rewrite confirmed
state.

## Usage

```sh
cargo run --release -- capture.pcapng            # summary
cargo run --release -- capture.pcapng --events   # per-block events
cat capture.pcapng | pcapng-scan -               # stdin, any chunking
```

Library:

```rust
let summary = pcapng_scan::Scanner::new(reader)
    .scan_all(|ev| {
        // ev: BlockEvent { offset, block_type, total_len, packet, error }
    })?;
```

## What it reports per block

- Block type and total length (trailer-verified).
- Interface identity: `(section_gen, index)` — never a bare index, so a
  packet can never rebind to an interface of a deleted (reset) section.
- Packet direction (EPB `epb_flags` 2 LSBs), data range (absolute
  stream offset + cap_len), timestamp (raw + ns, scaled by the
  interface's `if_tsresol`).
- First bad block offset (sticky), resync bytes, per-kind counters.

## Correctness invariants

- **Two-phase commit.** A block is parsed into a pending delta; only
  after its length trailer matches does the delta apply. Bad blocks
  never rewrite already-confirmed section/interface state.
- **Interface deletion.** A new SHB starts a new section generation and
  deletes the interface table; old interface identities
  `(gen, index)` can never be produced again, so stale packets cannot
  rebind. ISB closes an interface without erasing its identity.
- **Empty packets** (`cap_len == 0`) are valid and never disturb state.
- **Bad blocks never block.** On an implausible header the scanner
  records the block once and resynchronizes byte-by-byte to the next
  plausible block start; later valid blocks are always found.
- **Dangling references are reported, never rebound.** A packet
  referencing an unknown/closed interface keeps its event but binds to
  nothing; interfaces are never created implicitly.
- **Alignment padding and arbitrary input chunking** are invisible to
  the parser: identical results for any read granularity.

## Performance

- Fixed 64 KB read buffer; block bodies are streamed through, never
  buffered whole. Scanner allocations stay well under 256 KB per stream
  (measured: ~64 KB peak live, independent of block size).
- Sustained scan throughput ~1.1 GB/s (measured on 208 MB / 4M-packet
  synthetic stream, release build), comfortably above 500 MB/s.

## Tests

```sh
cargo test            # unit + integration cases
cargo test --release  # includes throughput/memory assertions
```

Cases: empty packets, interface deletion across sections, ISB close,
dangling interface refs, truncated tail blocks, trailer mismatch,
garbage-region resync, sticky first-bad offset, alignment padding,
arbitrary chunking (1 B .. 64 KB), timestamp resolution scaling,
direction flags, multi-section identity separation, throughput and
memory bounds.
