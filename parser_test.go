package kafkabatch

import (
	"bytes"
	"errors"
	"testing"
)

func parseTestBytes(t *testing.T, data []byte, options ...Option) *Report {
	t.Helper()
	report, err := ParseBytes(data, options...)
	if err != nil {
		t.Fatalf("ParseBytes returned error: %v", err)
	}
	return report
}

func TestV2EmptyControlAndChecksum(t *testing.T) {
	empty := BuildV2Batch(V2BatchConfig{
		BaseOffset:    0,
		BaseTimestamp: 1765000000000,
		MaxTimestamp:  1765000000000,
	}, nil)
	control := BuildV2Batch(V2BatchConfig{
		BaseOffset:       0,
		LastOffsetDelta:  0,
		Attributes:       controlMaskV2 | transactionalMaskV2,
		ProducerID:       1001,
		ProducerEpoch:    3,
		BaseSequence:     0,
		BaseTimestamp:    1765000001000,
		MaxTimestamp:     1765000001000,
		CompressionCodec: 0,
	}, []RecordSpec{{
		Key:   []byte{0, 0, 0, 0},
		Value: []byte{0, 0, 0, 3},
	}})

	report := parseTestBytes(t, append(append([]byte{}, empty...), control...))
	if len(report.Batches) != 2 {
		t.Fatalf("batches = %d, want 2", len(report.Batches))
	}

	emptyBatch := report.Batches[0]
	if emptyBatch.Status != StatusValid || emptyBatch.Version != "v2" || emptyBatch.Magic != 2 {
		t.Fatalf("empty batch = %+v", emptyBatch)
	}
	if emptyBatch.ParsedRecordCount != 0 || len(emptyBatch.Records) != 0 {
		t.Fatalf("empty batch records = %d", emptyBatch.ParsedRecordCount)
	}
	if !emptyBatch.Checksum.Valid || emptyBatch.Checksum.Algorithm != "crc32c-castagnoli" {
		t.Fatalf("empty checksum = %+v", emptyBatch.Checksum)
	}
	if emptyBatch.Continuity.Status != "empty_batch" {
		t.Fatalf("empty continuity = %+v", emptyBatch.Continuity)
	}

	controlBatch := report.Batches[1]
	if !controlBatch.Flags.Control || !controlBatch.Flags.Transactional || controlBatch.Flags.Raw != 0x0030 {
		t.Fatalf("control flags = %+v", controlBatch.Flags)
	}
	if controlBatch.ControlType != "commit@v0" {
		t.Fatalf("control type = %q, want commit@v0", controlBatch.ControlType)
	}
	if len(controlBatch.Records) != 1 || !controlBatch.Records[0].Accepted || controlBatch.Records[0].Seq != 1 {
		t.Fatalf("control records = %+v", controlBatch.Records)
	}
	if controlBatch.Records[0].Offset != 0 || controlBatch.Records[0].KeyLength != 4 || controlBatch.Records[0].ValueLength != 4 {
		t.Fatalf("control record = %+v", controlBatch.Records[0])
	}
	if report.Summary.SubmittedRecords != 1 || report.Summary.BadBatches != 0 {
		t.Fatalf("summary = %+v", report.Summary)
	}
}

func TestV2ContinuitySequenceRangesAndHeaders(t *testing.T) {
	first := BuildV2Batch(V2BatchConfig{
		BaseOffset:       100,
		LastOffsetDelta:  1,
		ProducerID:       2001,
		ProducerEpoch:    2,
		BaseSequence:     5,
		BaseTimestamp:    1000,
		MaxTimestamp:     1010,
		CompressionCodec: 0,
	}, []RecordSpec{
		{
			TimestampDelta: 0,
			OffsetDelta:    0,
			Key:            []byte("key-0"),
			Value:          []byte("value-0"),
			Headers:        []HeaderSpec{{Key: "trace", Value: []byte("a")}},
		},
		{
			TimestampDelta: 10,
			OffsetDelta:    1,
			Key:            []byte("key-1"),
			Value:          []byte("value-1"),
			Headers:        []HeaderSpec{{Key: "trace", Value: []byte("b")}},
		},
	})
	second := BuildV2Batch(V2BatchConfig{
		BaseOffset:      102,
		LastOffsetDelta: 0,
		ProducerID:      2001,
		ProducerEpoch:   2,
		BaseSequence:    7,
		BaseTimestamp:   1020,
		MaxTimestamp:    1020,
	}, []RecordSpec{{
		TimestampDelta: 0,
		OffsetDelta:    0,
		Key:            []byte("key-2"),
		Value:          []byte("value-2"),
	}})

	data := bytes.Join([][]byte{first, second}, nil)
	report := parseTestBytes(t, data)
	if len(report.Batches) != 2 {
		t.Fatalf("batches = %d", len(report.Batches))
	}

	wantOffsets := []int64{100, 101, 102}
	wantSeq := []uint64{1, 2, 3}
	wantProducerSeq := []int64{5, 6, 7}
	for i, batch := range report.Batches {
		if batch.Status != StatusValid {
			t.Fatalf("batch %d invalid: %s", i, batch.Error)
		}
		for j, record := range batch.Records {
			flat := i*2 + j
			if record.Offset != wantOffsets[flat] || record.Seq != wantSeq[flat] || record.ProducerSequence != wantProducerSeq[flat] {
				t.Fatalf("record %d = offset %d seq %d producer %d", flat, record.Offset, record.Seq, record.ProducerSequence)
			}
			if !record.Accepted {
				t.Fatalf("record %d was not accepted", flat)
			}
		}
	}

	if report.Batches[0].Continuity.Status != "initial" {
		t.Fatalf("first continuity = %+v", report.Batches[0].Continuity)
	}
	continuity := report.Batches[1].Continuity
	if continuity.Status != "contiguous" || continuity.ExpectedBase == nil || *continuity.ExpectedBase != 102 {
		t.Fatalf("second continuity = %+v", continuity)
	}

	firstRecord := report.Batches[0].Records[0]
	if firstRecord.Range.Start != v2FixedHeaderSize {
		t.Fatalf("first record range start = %d, want %d", firstRecord.Range.Start, v2FixedHeaderSize)
	}
	if len(firstRecord.Headers) != 1 || firstRecord.Headers[0].Key != "trace" || string(data[firstRecord.Headers[0].ValueRange.Start:firstRecord.Headers[0].ValueRange.End]) != "a" {
		t.Fatalf("header = %+v", firstRecord.Headers)
	}
	if string(data[firstRecord.ValueRange.Start:firstRecord.ValueRange.End]) != "value-0" {
		t.Fatalf("value range does not point at value-0")
	}
}

func TestV2GzipCompressedRecords(t *testing.T) {
	specs := make([]RecordSpec, 3)
	for i := range specs {
		specs[i] = RecordSpec{
			TimestampDelta: int64(i) * 10,
			OffsetDelta:    int64(i),
			Key:            []byte("compressed-key"),
			Value:          bytes.Repeat([]byte("gz-payload-"), 8+i),
		}
	}
	batchBytes := BuildV2Batch(V2BatchConfig{
		BaseOffset:       70,
		LastOffsetDelta:  2,
		Attributes:       1,
		BaseTimestamp:    5000,
		MaxTimestamp:     5020,
		CompressionCodec: 1,
	}, specs)

	report := parseTestBytes(t, batchBytes)
	batch := report.Batches[0]
	if batch.Status != StatusValid || !batch.Checksum.Valid {
		t.Fatalf("compressed batch status=%s error=%s checksum=%+v", batch.Status, batch.Error, batch.Checksum)
	}
	if batch.Flags.Compression != "gzip" || batch.Flags.CompressionCodec != 1 {
		t.Fatalf("flags = %+v", batch.Flags)
	}
	if batch.ParsedRecordCount != 3 {
		t.Fatalf("parsed records = %d", batch.ParsedRecordCount)
	}
	for i, record := range batch.Records {
		if record.Offset != int64(70+i) || record.Timestamp != int64(5000+i*10) {
			t.Fatalf("record %d offset/timestamp = %d/%d", i, record.Offset, record.Timestamp)
		}
		if !record.CompressedInner || record.Range.Start != int64(0) && i == 0 {
			t.Fatalf("record %d compressed ranges = %+v", i, record)
		}
	}
}

func TestLegacyV0V1AndCompressedV1OffsetMapping(t *testing.T) {
	v0 := BuildLegacyEntry(10, 0, 0, -1, []byte("k0"), []byte("v0"))
	v1 := BuildLegacyEntry(11, 1, 0, 1234, []byte("k1"), []byte("v1"))

	nested := bytes.Buffer{}
	for i := 0; i < 4; i++ {
		entry := BuildLegacyEntry(
			int64(i), 1, 0, int64(2000+i*10),
			[]byte("legacy-compressed-key"),
			[]byte("legacy-compressed-value"),
		)
		_, _ = nested.Write(entry)
	}
	wrappedV1 := BuildLegacyEntry(15, 1, 1, 2000, nil, GzipBytes(nested.Bytes()))

	data := bytes.Join([][]byte{v0, v1, wrappedV1}, nil)
	report := parseTestBytes(t, data)
	if len(report.Batches) != 3 {
		t.Fatalf("batches = %d", len(report.Batches))
	}
	if report.Batches[0].Version != "v0" || !report.Batches[0].Checksum.Valid || report.Batches[0].Checksum.Algorithm != "crc32-ieee" {
		t.Fatalf("v0 batch = %+v", report.Batches[0])
	}
	if report.Batches[1].Version != "v1" || report.Batches[1].Records[0].Timestamp != 1234 {
		t.Fatalf("v1 batch = %+v", report.Batches[1])
	}
	compressed := report.Batches[2]
	if compressed.Version != "v1" || compressed.Flags.Compression != "gzip" || compressed.Status != StatusValid {
		t.Fatalf("legacy compressed batch = %+v error=%s", compressed, compressed.Error)
	}
	wantOffsets := []int64{12, 13, 14, 15}
	for i, record := range compressed.Records {
		if record.Offset != wantOffsets[i] || !record.CompressedInner {
			t.Fatalf("inner record %d = offset %d compressed %v", i, record.Offset, record.CompressedInner)
		}
		if record.Timestamp != int64(2000+i*10) {
			t.Fatalf("inner timestamp %d = %d", i, record.Timestamp)
		}
	}
	if compressed.BaseOffset != 12 || compressed.LastOffset != 15 {
		t.Fatalf("compressed batch range offsets = %d..%d", compressed.BaseOffset, compressed.LastOffset)
	}
	if report.Summary.SubmittedRecords != 6 || report.Summary.SequenceHighWater != 6 {
		t.Fatalf("summary = %+v", report.Summary)
	}
}

func TestDuplicateOffsetsAndTimestampRollback(t *testing.T) {
	first := BuildV2Batch(V2BatchConfig{BaseOffset: 100, LastOffsetDelta: 1, BaseTimestamp: 1000, MaxTimestamp: 1010}, []RecordSpec{
		{OffsetDelta: 0, TimestampDelta: 0, Key: []byte("a"), Value: []byte("1")},
		{OffsetDelta: 1, TimestampDelta: 10, Key: []byte("b"), Value: []byte("2")},
	})
	second := BuildV2Batch(V2BatchConfig{BaseOffset: 101, LastOffsetDelta: 1, BaseTimestamp: 900, MaxTimestamp: 910}, []RecordSpec{
		{OffsetDelta: 0, TimestampDelta: 0, Key: []byte("dup"), Value: []byte("x")},
		{OffsetDelta: 1, TimestampDelta: 10, Key: []byte("new"), Value: []byte("y")},
	})

	report := parseTestBytes(t, bytes.Join([][]byte{first, second}, nil))
	secondBatch := report.Batches[1]
	if secondBatch.Continuity.Status != "offset_rewind" {
		t.Fatalf("continuity = %+v", secondBatch.Continuity)
	}
	duplicate := secondBatch.Records[0]
	newRecord := secondBatch.Records[1]
	if !duplicate.Duplicate || duplicate.Accepted || duplicate.Seq != 0 {
		t.Fatalf("duplicate record = %+v", duplicate)
	}
	if !newRecord.Accepted || newRecord.Seq != 3 || !newRecord.TimestampRollback {
		t.Fatalf("new record = %+v", newRecord)
	}
	if report.Summary.SubmittedRecords != 3 || report.Summary.DuplicateRecords != 1 || report.Summary.TimestampRollbacks != 1 {
		t.Fatalf("summary = %+v", report.Summary)
	}
}

func TestBadChecksumBoundaryDoesNotPolluteNextBatch(t *testing.T) {
	good1 := BuildV2Batch(V2BatchConfig{BaseOffset: 0, LastOffsetDelta: 0}, []RecordSpec{{Key: []byte("g1"), Value: []byte("ok")}})
	bad := BuildV2Batch(V2BatchConfig{BaseOffset: 1, LastOffsetDelta: 0}, []RecordSpec{{Key: []byte("bad"), Value: bytes.Repeat([]byte("x"), 32)}})
	bad[len(bad)-1] ^= 0xff
	good2 := BuildV2Batch(V2BatchConfig{BaseOffset: 2, LastOffsetDelta: 0}, []RecordSpec{{Key: []byte("g2"), Value: []byte("ok")}})

	data := bytes.Join([][]byte{good1, bad, good2}, nil)
	report := parseTestBytes(t, data)
	if len(report.Batches) != 3 {
		t.Fatalf("batches = %d", len(report.Batches))
	}
	if report.Batches[0].Status != StatusValid || report.Batches[2].Status != StatusValid {
		t.Fatalf("valid neighbors statuses = %s, %s", report.Batches[0].Status, report.Batches[2].Status)
	}
	badBatch := report.Batches[1]
	if badBatch.Status != StatusChecksumMismatch || badBatch.Checksum.Valid {
		t.Fatalf("bad batch = %+v", badBatch)
	}
	if badBatch.BadBoundary == nil || badBatch.BadBoundary.Start != int64(len(good1)) || badBatch.BadBoundary.End != int64(len(good1)+len(bad)) {
		t.Fatalf("bad boundary = %+v", badBatch.BadBoundary)
	}
	if report.Summary.BadBatches != 1 || report.Summary.SubmittedRecords != 2 || report.Summary.SequenceHighWater != 2 {
		t.Fatalf("summary = %+v", report.Summary)
	}
	if report.Batches[2].Records[0].Seq != 2 {
		t.Fatalf("recovered sequence restarted: %+v", report.Batches[2].Records[0])
	}
}

func TestTruncatedBodyResynchronizesToNextLegalBatch(t *testing.T) {
	good := BuildV2Batch(V2BatchConfig{BaseOffset: 0, LastOffsetDelta: 0}, []RecordSpec{{Key: []byte("before"), Value: []byte("good")}})
	completeBad := BuildV2Batch(V2BatchConfig{BaseOffset: 1, LastOffsetDelta: 7}, make([]RecordSpec, 8))
	truncated := completeBad[:len(completeBad)-24]
	nextGood := BuildV2Batch(V2BatchConfig{BaseOffset: 9, LastOffsetDelta: 0}, []RecordSpec{{Key: []byte("after"), Value: []byte("good")}})

	data := bytes.Join([][]byte{good, truncated, nextGood}, nil)
	report := parseTestBytes(t, data)

	var validStarts []int64
	var bad *Batch
	for _, batch := range report.Batches {
		if batch.Status == StatusValid {
			validStarts = append(validStarts, batch.Start)
		} else if bad == nil {
			bad = batch
		}
	}
	if len(validStarts) != 2 || validStarts[0] != 0 || validStarts[1] != int64(len(good)+len(truncated)) {
		t.Fatalf("valid batch starts = %v, want [0 %d]", validStarts, len(good)+len(truncated))
	}
	if bad == nil || bad.BadBoundary == nil || bad.BadBoundary.End != int64(len(good)+len(truncated)) {
		t.Fatalf("bad recovery batch = %+v", bad)
	}
	if report.Summary.SubmittedRecords != 2 {
		t.Fatalf("submitted = %d", report.Summary.SubmittedRecords)
	}
}

func TestUnknownMagicResync(t *testing.T) {
	prefix := []byte{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20, 0, 0, 0, 0, 9, 0, 0, 0}
	good := BuildV2Batch(V2BatchConfig{BaseOffset: 5, LastOffsetDelta: 0}, []RecordSpec{{Key: []byte("ok"), Value: []byte("ok")}})
	data := append(prefix, good...)
	report := parseTestBytes(t, data)
	if report.Summary.BadBatches != 1 || report.Summary.ValidBatches != 1 {
		t.Fatalf("summary = %+v", report.Summary)
	}
	if report.Batches[len(report.Batches)-1].Start != int64(len(prefix)) {
		t.Fatalf("recovered batch start = %d", report.Batches[len(report.Batches)-1].Start)
	}
}

func TestCheckpointPreservesSequence(t *testing.T) {
	first := BuildV2Batch(V2BatchConfig{BaseOffset: 0, LastOffsetDelta: 0}, []RecordSpec{{Key: []byte("a"), Value: []byte("b")}})
	processor := NewProcessor()
	Scan(first, processor)
	cp := processor.Checkpoint()

	second := BuildV2Batch(V2BatchConfig{BaseOffset: 1, LastOffsetDelta: 0}, []RecordSpec{{Key: []byte("c"), Value: []byte("d")}})
	restored := NewProcessor(WithCheckpoint(cp))
	Scan(second, restored)
	if restored.Summary().SequenceHighWater != 2 {
		t.Fatalf("restored sequence = %d, want 2", restored.Summary().SequenceHighWater)
	}
	if restored.Summary().SubmittedRecords != 2 {
		t.Fatalf("restored submitted = %d", restored.Summary().SubmittedRecords)
	}
}

func TestParseFrameTruncatedSentinel(t *testing.T) {
	opts := defaultOptions()
	_, _, err := parseFrameAt([]byte{1, 2, 3}, 0, 0, opts)
	if !errors.Is(err, ErrTruncated) {
		t.Fatalf("err = %v, want ErrTruncated", err)
	}
}
