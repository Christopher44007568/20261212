package kafkabatch

import "testing"

func TestStreamParserBufferUnder256KiB(t *testing.T) {
	data := BuildSyntheticStream(1<<20, 20261212)
	stream := NewStream()
	const chunkSize = 64 * 1024
	for offset := 0; offset < len(data); offset += chunkSize {
		end := offset + chunkSize
		if end > len(data) {
			end = len(data)
		}
		if err := stream.Feed(data[offset:end]); err != nil {
			t.Fatal(err)
		}
	}
	if err := stream.Finish(); err != nil {
		t.Fatal(err)
	}

	highWater := stream.HighWaterBytes()
	if highWater >= 256*1024 {
		t.Fatalf("parser buffer high-water = %d bytes, want < 262144", highWater)
	}
	t.Logf("parser buffer high-water = %d bytes (%.1f KiB)", highWater, float64(highWater)/1024)
}
