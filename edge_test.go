package kafkabatch

import (
	"math"
	"testing"
)

func TestEmptyInput(t *testing.T) {
	report := parseTestBytes(t, nil)
	if len(report.Batches) != 0 || report.Summary.Batches != 0 || report.Summary.SubmittedRecords != 0 {
		t.Fatalf("empty report = %+v", report.Summary)
	}

	stream := NewStream()
	if err := stream.Feed(nil); err != nil {
		t.Fatal(err)
	}
	if err := stream.Finish(); err != nil {
		t.Fatal(err)
	}
	if stream.Processor().Summary().Batches != 0 {
		t.Fatalf("empty stream summary = %+v", stream.Processor().Summary())
	}
}

func TestLargeOffsetsDoNotWrapAt32Bits(t *testing.T) {
	first := BuildV2Batch(V2BatchConfig{
		BaseOffset:      math.MaxInt32 - 1,
		LastOffsetDelta: 1,
		BaseTimestamp:   100,
		MaxTimestamp:    110,
	}, []RecordSpec{
		{OffsetDelta: 0, TimestampDelta: 0, Key: []byte("a"), Value: []byte("1")},
		{OffsetDelta: 1, TimestampDelta: 10, Key: []byte("b"), Value: []byte("2")},
	})
	second := BuildV2Batch(V2BatchConfig{
		BaseOffset:      math.MaxInt32 + 1,
		LastOffsetDelta: 0,
		BaseTimestamp:   120,
		MaxTimestamp:    120,
	}, []RecordSpec{{OffsetDelta: 0, Key: []byte("c"), Value: []byte("3")}})

	report := parseTestBytes(t, append(first, second...))
	gotOffsets := []int64{
		report.Batches[0].Records[0].Offset,
		report.Batches[0].Records[1].Offset,
		report.Batches[1].Records[0].Offset,
	}
	wantOffsets := []int64{math.MaxInt32 - 1, math.MaxInt32, math.MaxInt32 + 1}
	for i := range wantOffsets {
		if gotOffsets[i] != wantOffsets[i] {
			t.Fatalf("offset[%d] = %d, want %d", i, gotOffsets[i], wantOffsets[i])
		}
	}
	if report.Batches[1].Continuity.Status != "contiguous" {
		t.Fatalf("continuity = %+v", report.Batches[1].Continuity)
	}
}

func TestUnknownMagicIsNotNormalizedToV2(t *testing.T) {
	batch := BuildV2Batch(V2BatchConfig{BaseOffset: 1, LastOffsetDelta: 0}, []RecordSpec{{Key: []byte("k"), Value: []byte("v")}})
	batch[16] = 9 // Magic is covered by neither CRC32C coverage nor the stored CRC field.

	report := parseTestBytes(t, batch)
	if report.Summary.ValidBatches != 0 || report.Summary.BadBatches != 1 {
		t.Fatalf("summary = %+v", report.Summary)
	}
	bad := report.Batches[0]
	if bad.Status != StatusInvalidHeader || bad.Magic != 9 || bad.Version != "unknown-9" {
		t.Fatalf("bad magic batch = %+v", bad)
	}
	if bad.BadBoundary == nil || bad.BadBoundary.End != int64(len(batch)) {
		t.Fatalf("bad boundary = %+v", bad.BadBoundary)
	}
}

func TestChecksumsCanBeDisabledForBenchmarkPath(t *testing.T) {
	batch := BuildV2Batch(V2BatchConfig{BaseOffset: 0}, nil)
	batch[25] ^= 0xff // Corrupt a covered byte.
	report := parseTestBytes(t, batch, WithChecksums(false))
	if len(report.Batches) != 1 || report.Batches[0].Checksum.Checked || !report.Batches[0].Checksum.Valid || report.Batches[0].Status != StatusValid {
		t.Fatalf("disabled verification report = %+v batch=%+v", report.Summary, report.Batches[0])
	}
}
