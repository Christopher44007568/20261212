# muxframe

`muxframe` implements a bounded streaming parser for the 9-byte-frame
`mux-frame/1` multiplexing protocol used by this repository. It emits one JSONL
record per complete frame and preserves per-stream state independently.

## Build and test

```sh
go test ./...
go test -race ./...
go vet ./...
go build -o muxparse ./cmd/muxparse
```

## Parse a frame stream

```sh
./muxparse artifacts/sample.bin > sample.jsonl
```

The parser also accepts a stream on standard input and arbitrary contiguous
fragment sizes. A partial trailing frame is retained until `Finish`; it is
never emitted as a frame before all of its bytes arrive.

## Benchmark

```sh
./muxparse -bench -mb 64
```

The benchmark measures parser throughput in decimal MB/s. The required gate is
300 MB/s. The fixed `Conn` state contains 4096 stream slots and one
maximum-frame reassembly buffer (16 KiB payload plus the 9-byte header) and stays below the 128 KiB
per-connection budget.

## State rules

- DATA charges its complete payload length, including the pad-length byte and
  padding, against both connection and stream windows.
- WINDOW_UPDATE is validated for length, flags, zero increment and overflow.
  A rejected update reports the parsed increment and current window but does
  not mutate state.
- END_STREAM closes a stream. Later DATA, HEADERS and WINDOW_UPDATE frames
  report the closed state and are rejected, so a delayed WINDOW_UPDATE cannot
  reopen the stream.
- Header blocks are reported as ranges only. Payload bytes are never copied or
  concatenated across streams.
- Unknown or invalid frame types still use their declared frame boundary, so
  later valid frames continue to parse.
