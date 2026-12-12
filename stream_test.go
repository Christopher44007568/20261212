package kafkabatch

import (
	"bytes"
	"encoding/json"
	"testing"
)

func collectStreamJSON(t *testing.T, data []byte, chunkSizes []int) []byte {
	t.Helper()
	var batches []*Batch
	stream := NewStream(WithBatchHandler(func(batch *Batch) {
		batches = append(batches, batch)
	}))

	offset := 0
	sizeIndex := 0
	for offset < len(data) {
		size := chunkSizes[sizeIndex%len(chunkSizes)]
		sizeIndex++
		if size > len(data)-offset {
			size = len(data) - offset
		}
		if err := stream.Feed(data[offset : offset+size]); err != nil {
			t.Fatalf("Feed at %d: %v", offset, err)
		}
		offset += size
	}
	if err := stream.Finish(); err != nil {
		t.Fatalf("Finish: %v", err)
	}

	encoded, err := json.Marshal(batches)
	if err != nil {
		t.Fatal(err)
	}
	return encoded
}

func TestStreamArbitraryChunkingMatchesOneShot(t *testing.T) {
	data := BuildSyntheticStream(256*1024, 99)
	reference := parseTestBytes(t, data)
	referenceJSON, err := json.Marshal(reference.Batches)
	if err != nil {
		t.Fatal(err)
	}

	patterns := [][]int{
		{1},
		{2},
		{3, 7, 17},
		{1, 2, 3, 5, 8, 13, 64, 257, 4096},
		{64 * 1024},
	}
	for _, pattern := range patterns {
		got := collectStreamJSON(t, data, pattern)
		if string(got) != string(referenceJSON) {
			t.Fatalf("chunk pattern %v produced different batch JSON", pattern)
		}
	}
}

func TestStreamRecoveryKeepsSequenceAcrossChunks(t *testing.T) {
	good1 := BuildV2Batch(V2BatchConfig{BaseOffset: 0, LastOffsetDelta: 0}, []RecordSpec{{Key: []byte("a"), Value: []byte("1")}})
	bad := BuildV2Batch(V2BatchConfig{BaseOffset: 1, LastOffsetDelta: 0}, []RecordSpec{{Key: []byte("b"), Value: bytes.Repeat([]byte("x"), 64)}})
	bad[25] ^= 0xff
	good2 := BuildV2Batch(V2BatchConfig{BaseOffset: 2, LastOffsetDelta: 0}, []RecordSpec{{Key: []byte("c"), Value: []byte("2")}})
	data := append(append(append([]byte{}, good1...), bad...), good2...)

	var batches []*Batch
	stream := NewStream(WithBatchHandler(func(batch *Batch) { batches = append(batches, batch) }))
	for i := 0; i < len(data); i += 37 {
		end := i + 37
		if end > len(data) {
			end = len(data)
		}
		if err := stream.Feed(data[i:end]); err != nil {
			t.Fatal(err)
		}
	}
	if err := stream.Finish(); err != nil {
		t.Fatal(err)
	}

	if stream.Processor().Summary().SubmittedRecords != 2 {
		t.Fatalf("submitted = %d", stream.Processor().Summary().SubmittedRecords)
	}
	if stream.Processor().Summary().BadBatches != 1 {
		t.Fatalf("bad = %d", stream.Processor().Summary().BadBatches)
	}
	var lastGood *Batch
	for _, batch := range batches {
		if batch.Status == StatusValid && len(batch.Records) == 1 && batch.Records[0].Offset == 2 {
			lastGood = batch
		}
	}
	if lastGood == nil || lastGood.Records[0].Seq != 2 {
		t.Fatalf("recovered sequence = %+v", lastGood)
	}
}
