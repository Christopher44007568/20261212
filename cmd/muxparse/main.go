package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math/rand"
	"os"
	"time"

	"muxframe/muxframe"
)

func main() {
	bench := flag.Bool("bench", false, "run throughput benchmark")
	mb := flag.Int("mb", 64, "benchmark stream size in MiB")
	gen := flag.String("gen", "", "write a synthetic stream to this file and exit")
	connID := flag.String("conn", "sample-conn", "connection identity emitted in records")
	flag.Parse()

	switch {
	case *gen != "":
		if err := writeSynth(*gen, *mb); err != nil {
			fatal(err)
		}
	case *bench:
		if err := runBench(*mb, *connID); err != nil {
			fatal(err)
		}
	default:
		path := "-"
		if flag.NArg() > 0 {
			path = flag.Arg(0)
		}
		if err := parseFile(path, *connID); err != nil {
			fatal(err)
		}
	}
}

func fatal(err error) {
	fmt.Fprintln(os.Stderr, "muxparse:", err)
	os.Exit(1)
}

func parseFile(path, connID string) error {
	var input io.Reader = os.Stdin
	if path != "-" {
		file, err := os.Open(path)
		if err != nil {
			return err
		}
		defer file.Close()
		input = file
	}
	reader := bufio.NewReaderSize(input, 1<<20)
	writer := bufio.NewWriterSize(os.Stdout, 1<<20)
	encoder := json.NewEncoder(writer)
	conn := muxframe.NewConn(muxframe.WithConnectionID(connID))
	buf := make([]byte, 4<<20)
	var parsedBytes, records, errorRecords int64
	for {
		n, readErr := reader.Read(buf)
		parsedBytes += int64(n)
		if n > 0 {
			err := conn.FeedEach(buf[:n], func(rec *muxframe.Record) {
				records++
				if !rec.Accepted {
					errorRecords++
				}
				_ = encoder.Encode(rec)
			})
			if err != nil {
				writer.Flush()
				return err
			}
		}
		if readErr == io.EOF {
			break
		}
		if readErr != nil {
			return readErr
		}
	}
	finishRecords := conn.Finish()
	for i := range finishRecords {
		rec := finishRecords[i]
		records++
		if !rec.Accepted {
			errorRecords++
		}
		_ = encoder.Encode(&rec)
	}
	if err := writer.Flush(); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "parsed %d bytes, %d records, %d error records\n", parsedBytes, records, errorRecords)
	return nil
}

func runBench(mb int, connID string) error {
	stream := synthStream(rand.New(rand.NewSource(20261212)), mb<<20)
	conn := muxframe.NewConn(muxframe.WithConnectionID(connID))
	records, errors_ := 0, 0
	start := time.Now()
	for off := 0; off < len(stream); {
		end := off + 4<<20
		if end > len(stream) {
			end = len(stream)
		}
		err := conn.FeedEach(stream[off:end], func(rec *muxframe.Record) {
			records++
			if !rec.Accepted {
				errors_++
			}
		})
		if err != nil {
			return err
		}
		off = end
	}
	records += len(conn.Finish())
	elapsed := time.Since(start)
	mbps := float64(len(stream)) / elapsed.Seconds() / 1e6
	fmt.Printf("parsed %d bytes, %d records, %d error records in %s: %.1f MB/s\n", len(stream), records, errors_, elapsed.Round(time.Microsecond), mbps)
	if mbps < 300 {
		return fmt.Errorf("throughput %.1f MB/s below 300 MB/s target", mbps)
	}
	return nil
}

func writeSynth(path string, mb int) error {
	stream := synthStream(rand.New(rand.NewSource(20261212)), mb<<20)
	return os.WriteFile(path, stream, 0o644)
}

func synthStream(rng *rand.Rand, target int) []byte {
	out := buildSettings()
	streams := []uint32{1, 3, 5, 7, 9, 11}
	for _, id := range streams {
		out = append(out, buildHeaders(id, rng.Intn(32)+20)...)
	}
	streamWindows := map[uint32]int{}
	for _, id := range streams {
		streamWindows[id] = muxframe.DefaultInitialWindow
	}
	connectionWindow := muxframe.DefaultInitialWindow
	for len(out) < target {
		id := streams[rng.Intn(len(streams))]
		switch rng.Intn(10) {
		case 0:
			increment := uint32(1 + rng.Intn(60000))
			if int64(connectionWindow)+int64(increment) > muxframe.MaxInt31 {
				continue
			}
			connectionWindow += int(increment)
			out = append(out, buildWindowUpdate(0, increment)...)
		case 1:
			increment := uint32(1 + rng.Intn(60000))
			if int64(streamWindows[id])+int64(increment) > muxframe.MaxInt31 {
				continue
			}
			streamWindows[id] += int(increment)
			out = append(out, buildWindowUpdate(id, increment)...)
		case 2:
			out = append(out, buildPing(rng.Uint64())...)
		case 3:
			out = append(out, buildHeaders(id, rng.Intn(24)+12)...)
		default:
			dataLen := rng.Intn(3000) + 1
			if connectionWindow < muxframe.MaxFramePayload || streamWindows[id] < muxframe.MaxFramePayload {
				connectionIncrement := uint32(1 << 20)
				streamIncrement := uint32(1 << 20)
				if int64(connectionWindow)+int64(connectionIncrement) > muxframe.MaxInt31 ||
					int64(streamWindows[id])+int64(streamIncrement) > muxframe.MaxInt31 {
					continue
				}
				connectionWindow += int(connectionIncrement)
				streamWindows[id] += int(streamIncrement)
				out = append(out, buildWindowUpdate(0, connectionIncrement)...)
				out = append(out, buildWindowUpdate(id, streamIncrement)...)
			}
			padding := rng.Intn(17)
			cost := dataLen
			if padding > 0 {
				cost += padding + 1
			}
			connectionWindow -= cost
			streamWindows[id] -= cost
			out = append(out, buildData(id, dataLen, padding, false)...)
		}
	}
	for _, id := range streams {
		out = append(out, buildData(id, 0, 0, true)...)
	}
	return out
}

func frame(typ byte, flags byte, streamID uint32, payload []byte) []byte {
	out := make([]byte, muxframe.HeaderLen, muxframe.HeaderLen+len(payload))
	out[0], out[1], out[2] = byte(len(payload)>>16), byte(len(payload)>>8), byte(len(payload))
	out[3], out[4] = typ, flags
	out[5], out[6], out[7], out[8] = byte(streamID>>24), byte(streamID>>16), byte(streamID>>8), byte(streamID)
	return append(out, payload...)
}

func buildSettings() []byte {
	values := [][2]uint32{{1, 4096}, {2, 65535}, {3, 16384}, {4, 4096}}
	payload := make([]byte, 0, len(values)*6)
	for _, setting := range values {
		id, value := setting[0], setting[1]
		payload = append(payload, byte(id>>8), byte(id))
		payload = append(payload, byte(value>>24), byte(value>>16), byte(value>>8), byte(value))
	}
	return frame(muxframe.TypeSettings, 0, 0, payload)
}

func buildHeaders(streamID uint32, blockLen int) []byte {
	payload := make([]byte, blockLen)
	for i := range payload {
		payload[i] = byte('a' + i%26)
	}
	return frame(muxframe.TypeHeaders, muxframe.FlagEndHeaders, streamID, payload)
}

func buildData(streamID uint32, dataLen, padding int, end bool) []byte {
	flags := byte(0)
	payload := make([]byte, dataLen)
	if padding > 0 {
		flags |= muxframe.FlagPadded
		payload = append([]byte{byte(padding)}, payload...)
		payload = append(payload, make([]byte, padding)...)
	}
	if end {
		flags |= muxframe.FlagEndStream
	}
	return frame(muxframe.TypeData, flags, streamID, payload)
}

func buildWindowUpdate(streamID, increment uint32) []byte {
	return frame(muxframe.TypeWindowUpdate, 0, streamID, []byte{byte(increment >> 24), byte(increment >> 16), byte(increment >> 8), byte(increment)})
}

func buildPing(value uint64) []byte {
	return frame(muxframe.TypePing, 0, 0, []byte{byte(value >> 56), byte(value >> 48), byte(value >> 40), byte(value >> 32), byte(value >> 24), byte(value >> 16), byte(value >> 8), byte(value)})
}
