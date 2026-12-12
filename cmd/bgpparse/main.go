// Command bgpparse parses a raw BGP message stream from a file and emits one
// JSON record per message, or runs a throughput benchmark.
//
//	bgpparse stream.bin            parse and print JSONL records
//	bgpparse -bench [-mb 512]      measure parse throughput
//	bgpparse -gen stream.bin -mb 64  write a synthetic stream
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

	"bgpstream/bgp"
)

func main() {
	bench := flag.Bool("bench", false, "run throughput benchmark")
	mb := flag.Int("mb", 512, "stream size in MiB for -bench and -gen")
	gen := flag.String("gen", "", "write a synthetic stream to this file and exit")
	flag.Parse()

	switch {
	case *gen != "":
		if err := writeSynth(*gen, *mb); err != nil {
			fatal(err)
		}
	case *bench:
		if err := runBench(*mb); err != nil {
			fatal(err)
		}
	default:
		if flag.NArg() != 1 {
			fmt.Fprintln(os.Stderr, "usage: bgpparse [-bench|-gen out] [-mb N] stream.bin")
			os.Exit(2)
		}
		if err := parseFile(flag.Arg(0)); err != nil {
			fatal(err)
		}
	}
}

func fatal(err error) {
	fmt.Fprintln(os.Stderr, "bgpparse:", err)
	os.Exit(1)
}

func parseFile(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()

	conn := bgp.NewConn()
	out := bufio.NewWriterSize(os.Stdout, 1<<20)
	defer out.Flush()
	enc := json.NewEncoder(out)

	start := time.Now()
	var bytes, msgs, errs int64
	buf := make([]byte, 4<<20)
	emit := func(r *bgp.Record) {
		msgs++
		if r.Error != nil {
			errs++
		}
		_ = enc.Encode(r)
	}
	for {
		n, err := f.Read(buf)
		bytes += int64(n)
		if n > 0 {
			conn.FeedEach(buf[:n], emit)
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}
	}
	for _, r := range conn.Finish() {
		r := r
		emit(&r)
	}
	out.Flush()
	el := time.Since(start)
	fmt.Fprintf(os.Stderr, "parsed %d messages (%d with errors) from %d bytes in %s (%.1f MB/s)\n",
		msgs, errs, bytes, el.Round(time.Millisecond), float64(bytes)/el.Seconds()/1e6)
	return nil
}

func runBench(mb int) error {
	rng := rand.New(rand.NewSource(7))
	stream := bgp.SynthStream(rng, mb<<20)
	conn := bgp.NewConn()
	start := time.Now()
	msgs := 0
	count := func(*bgp.Record) { msgs++ }
	for off := 0; off < len(stream); off += 4 << 20 {
		end := off + 4<<20
		if end > len(stream) {
			end = len(stream)
		}
		conn.FeedEach(stream[off:end], count)
	}
	msgs += len(conn.Finish())
	el := time.Since(start)
	mbs := float64(len(stream)) / el.Seconds() / 1e6
	fmt.Printf("parsed %d messages, %d bytes in %s: %.1f MB/s\n",
		msgs, len(stream), el.Round(time.Millisecond), mbs)
	if mbs < 300 {
		return fmt.Errorf("throughput %.1f MB/s below 300 MB/s target", mbs)
	}
	return nil
}

func writeSynth(path string, mb int) error {
	rng := rand.New(rand.NewSource(7))
	stream := bgp.SynthStream(rng, mb<<20)
	if err := os.WriteFile(path, stream, 0o644); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "wrote %d bytes to %s\n", len(stream), path)
	return nil
}
