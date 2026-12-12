# 20261212

Repository initialized for 20261212.

## netlink-isolate

Streaming Netlink parser with strict per-connection isolation. Each
`Connection` owns its receive buffer, stream offsets and sequence tracking,
so messages from concurrently fed sockets can never leak sequence numbers,
message types or nested attributes into one another.

For every complete, fully validated message the parser emits:

- connection identity (id, protocol family, negotiated version)
- message sequence number and resolved action (family-aware type names)
- attributes with nesting paths (e.g. `18.1`), raw aligned ranges and
  value ranges that always exclude alignment padding
- validation errors with exact connection-relative byte offsets

Guarantees:

- no half messages: truncated input stays buffered per connection until
  completed or discarded via `reconnect()`
- zero-length payloads, unknown families, deep nesting (up to 32 levels),
  truncated messages and reconnects all stay isolated per connection
- per-connection state stays below 128 KB (`MAX_CONN_STATE`)
- sustained parse throughput above 400 MB/s (measured ~650 MB/s)

```sh
cargo test                          # conformance suite
cargo run --release --example throughput   # benchmark
```
