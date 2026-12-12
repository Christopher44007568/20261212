package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"time"

	kafkabatch "kafka-recordbatch"
)

func main() {
	verify := flag.Bool("verify", true, "verify CRC32/CRC32C checksums")
	noVerify := flag.Bool("no-verify", false, "disable checksum verification")
	strict := flag.Bool("strict", false, "exit non-zero when a bad batch or boundary is found")
	generate := flag.String("gen", "", "write a deterministic synthetic mixed stream to this path and exit")
	megabytes := flag.Int("mb", 256, "synthetic stream size in MiB for -gen and -bench")
	seed := flag.Int64("seed", 20261212, "deterministic seed for synthetic stream generation")
	bench := flag.Bool("bench", false, "run the in-memory parser throughput benchmark")
	chunkSize := flag.Int("chunk", 64*1024, "file read chunk size for streaming parse")
	flag.Parse()

	checksums := *verify && !*noVerify

	if *generate != "" {
		data := kafkabatch.BuildSyntheticStream(int64(*megabytes)<<20, *seed)
		if err := os.WriteFile(*generate, data, 0o644); err != nil {
			fmt.Fprintf(os.Stderr, "kafkabatch: generate %s: %v\n", *generate, err)
			os.Exit(2)
		}
		fmt.Fprintf(os.Stderr, "wrote %d bytes (%d MiB target) to %s\n", len(data), *megabytes, *generate)
		return
	}

	if *bench {
		runBenchmark(*megabytes, checksums)
		return
	}

	args := flag.Args()
	if len(args) == 0 {
		fmt.Fprintln(os.Stderr, "usage: kafkabatch [-strict] [-no-verify] [-chunk bytes] stream.bin")
		fmt.Fprintln(os.Stderr, "       kafkabatch -gen stream.bin [-mb MiB]")
		fmt.Fprintln(os.Stderr, "       kafkabatch -bench [-mb MiB]")
		os.Exit(2)
	}

	if err := parseFile(args[0], checksums, *strict, *chunkSize); err != nil {
		fmt.Fprintf(os.Stderr, "kafkabatch: %v\n", err)
		os.Exit(2)
	}
}

func parseFile(path string, checksums, strict bool, chunkSize int) error {
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	defer file.Close()

	stream := kafkabatch.NewStream(kafkabatch.WithChecksums(checksums))
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetEscapeHTML(false)
	stream.Processor().OnBatch = func(batch *kafkabatch.Batch) {
		if encodeErr := encoder.Encode(batch); encodeErr != nil {
			fmt.Fprintf(os.Stderr, "kafkabatch: encode output: %v\n", encodeErr)
		}
	}

	buffer := make([]byte, chunkSize)
	started := time.Now()
	for {
		n, readErr := file.Read(buffer)
		if n > 0 {
			if feedErr := stream.Feed(buffer[:n]); feedErr != nil {
				return feedErr
			}
		}
		if readErr == io.EOF {
			break
		}
		if readErr != nil {
			return readErr
		}
	}
	if err := stream.Finish(); err != nil {
		return err
	}
	elapsed := time.Since(started)
	summary := stream.Processor().Summary()
	throughput := float64(summary.Bytes) / elapsed.Seconds() / (1024 * 1024)
	decimalThroughput := float64(summary.Bytes) / elapsed.Seconds() / 1_000_000
	fmt.Fprintf(os.Stderr,
		"parsed %d batches (%d bad), %d records (%d unique submitted) from %d bytes in %s: %.1f MiB/s (%.1f MB/s decimal); stream buffer high-water %d bytes\n",
		summary.Batches, summary.BadBatches, summary.ParsedRecords, summary.SubmittedRecords,
		summary.Bytes, elapsed.Round(time.Microsecond), throughput, decimalThroughput, stream.HighWaterBytes(),
	)
	if strict && summary.BadBatches > 0 {
		return fmt.Errorf("%d bad batches", summary.BadBatches)
	}
	return nil
}

func runBenchmark(megabytes int, checksums bool) {
	data := kafkabatch.BuildSyntheticStream(int64(megabytes)<<20, 424242)
	processor := kafkabatch.NewProcessor(kafkabatch.WithChecksums(checksums))

	// Warm once so generator-independent parser cost is visible separately.
	kafkabatch.Scan(data, processor)
	warm := processor.Summary()

	processor = kafkabatch.NewProcessor(kafkabatch.WithChecksums(checksums))
	started := time.Now()
	kafkabatch.Scan(data, processor)
	elapsed := time.Since(started)
	summary := processor.Summary()
	throughput := float64(len(data)) / elapsed.Seconds() / (1024 * 1024)
	decimalThroughput := float64(len(data)) / elapsed.Seconds() / 1_000_000
	fmt.Fprintf(os.Stderr,
		"benchmark bytes=%d batches=%d records=%d unique=%d elapsed=%s throughput_mib_s=%.1f throughput_mb_s=%.1f warm_batches=%d\n",
		len(data), summary.Batches, summary.ParsedRecords, summary.SubmittedRecords,
		elapsed.Round(time.Microsecond), throughput, decimalThroughput, warm.Batches,
	)
}
