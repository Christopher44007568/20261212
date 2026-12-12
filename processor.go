package kafkabatch

// Processor keeps the small per-partition commit state used by both one-shot
// parsing and chunked streaming.
type Processor struct {
	optionsValue Options
	OnBatch      func(*Batch)

	sequenceHighWater uint64
	lastOffset        int64
	haveLastOffset    bool
	lastBatchLast     int64
	haveLastBatch     bool
	lastTimestamp     int64
	haveLastTimestamp bool

	batchCount        int64
	validBatchCount   int64
	badBatchCount     int64
	parsedRecordCount int64
	duplicateCount    int64
	rollbackCount     int64
	bytesProcessed    int64
}

// NewProcessor creates a processor with default limits and optional state.
func NewProcessor(options ...Option) *Processor {
	opts := defaultOptions()
	for _, option := range options {
		option(&opts)
	}
	p := &Processor{
		optionsValue: opts,
		OnBatch:      opts.OnBatch,
	}
	if opts.Checkpoint != nil {
		cp := *opts.Checkpoint
		p.sequenceHighWater = cp.SequenceHighWater
		p.lastOffset = cp.LastOffset
		p.haveLastOffset = cp.HaveLastOffset
		p.lastBatchLast = cp.LastBatchLast
		p.haveLastBatch = cp.HaveLastBatch
		p.lastTimestamp = cp.LastTimestamp
		p.haveLastTimestamp = cp.HaveLastTimestamp
		p.batchCount = cp.BatchCount
		p.validBatchCount = cp.ValidBatchCount
		p.badBatchCount = cp.BadBatchCount
		p.parsedRecordCount = cp.ParsedRecordCount
		p.duplicateCount = cp.DuplicateCount
		p.rollbackCount = cp.TimestampRollback
	}
	if opts.InitialSequence > p.sequenceHighWater {
		p.sequenceHighWater = opts.InitialSequence
	}
	return p
}

func (p *Processor) options() Options {
	return p.optionsValue
}

func (p *Processor) addBytes(n int64) {
	p.bytesProcessed += n
}

// Checkpoint returns the durable small state needed to resume without
// restarting the record sequence.
func (p *Processor) Checkpoint() Checkpoint {
	return Checkpoint{
		SequenceHighWater: p.sequenceHighWater,
		LastOffset:        p.lastOffset,
		HaveLastOffset:    p.haveLastOffset,
		LastBatchLast:     p.lastBatchLast,
		HaveLastBatch:     p.haveLastBatch,
		LastTimestamp:     p.lastTimestamp,
		HaveLastTimestamp: p.haveLastTimestamp,
		BatchCount:        p.batchCount,
		ValidBatchCount:   p.validBatchCount,
		BadBatchCount:     p.badBatchCount,
		ParsedRecordCount: p.parsedRecordCount,
		DuplicateCount:    p.duplicateCount,
		TimestampRollback: p.rollbackCount,
	}
}

// Summary returns accounting for the current processor lifetime.
func (p *Processor) Summary() Summary {
	return Summary{
		Bytes:              p.bytesProcessed,
		Batches:            p.batchCount,
		ValidBatches:       p.validBatchCount,
		BadBatches:         p.badBatchCount,
		ParsedRecords:      p.parsedRecordCount,
		SubmittedRecords:   p.sequenceHighWater,
		DuplicateRecords:   p.duplicateCount,
		TimestampRollbacks: p.rollbackCount,
		SequenceHighWater:  p.sequenceHighWater,
	}
}

// Handle enriches a parsed batch with sequence, deduplication, timestamp and
// continuity state, then delivers it to the callback.
func (p *Processor) Handle(batch *Batch) {
	if batch == nil {
		return
	}
	p.batchCount++
	batch.BatchSeq = uint64(p.batchCount)

	if batch.Status != StatusValid {
		p.badBatchCount++
		if batch.Continuity.Status == "" {
			batch.Continuity.Status = "bad_batch_skipped"
		}
		if batch.BadBoundary == nil && batch.FrameRange.Len() > 0 {
			boundary := batch.FrameRange
			batch.BadBoundary = &boundary
		}
		p.emit(batch)
		return
	}

	p.validBatchCount++
	p.parsedRecordCount += int64(len(batch.Records))
	p.commitRecords(batch)
	p.buildContinuity(batch)
	p.emit(batch)
}

func (p *Processor) commitRecords(batch *Batch) {
	batchDuplicates := 0
	batchRollbacks := 0
	var batchMaxOffset int64
	haveBatchMax := false

	for _, record := range batch.Records {
		if record == nil {
			continue
		}
		record.BatchSeq = batch.BatchSeq

		duplicate := false
		if p.haveLastOffset && record.Offset <= p.lastOffset {
			duplicate = true
		}
		if haveBatchMax && record.Offset <= batchMaxOffset {
			duplicate = true
		}

		if duplicate {
			record.Accepted = false
			record.Duplicate = true
			record.RejectReasons = append(record.RejectReasons, "duplicate_offset")
			batchDuplicates++
			p.duplicateCount++
			continue
		}

		p.sequenceHighWater++
		record.Seq = p.sequenceHighWater
		record.Accepted = true

		if !p.haveLastOffset || record.Offset > p.lastOffset {
			p.lastOffset = record.Offset
			p.haveLastOffset = true
		}
		if !haveBatchMax || record.Offset > batchMaxOffset {
			batchMaxOffset = record.Offset
			haveBatchMax = true
		}

		if record.Timestamp >= 0 {
			if p.haveLastTimestamp && record.Timestamp < p.lastTimestamp {
				record.TimestampRollback = true
				batchRollbacks++
				p.rollbackCount++
			}
			p.lastTimestamp = record.Timestamp
			p.haveLastTimestamp = true
		}
	}

	batch.Continuity.DuplicateRecords = batchDuplicates
	batch.Continuity.TimestampRollbacks = batchRollbacks
}

func (p *Processor) buildContinuity(batch *Batch) {
	if len(batch.Records) == 0 {
		batch.Continuity.Status = "empty_batch"
		return
	}

	if !p.haveLastBatch {
		batch.Continuity.Status = "initial"
	} else {
		expected := p.lastBatchLast + 1
		previous := p.lastBatchLast
		batch.Continuity.ExpectedBase = &expected
		batch.Continuity.PreviousLastOffset = &previous

		switch {
		case batch.BaseOffset == expected:
			batch.Continuity.Status = "contiguous"
		case batch.BaseOffset <= p.lastBatchLast:
			batch.Continuity.Status = "offset_rewind"
			batch.Continuity.Gap = batch.BaseOffset - expected
		default:
			batch.Continuity.Status = "offset_gap"
			batch.Continuity.Gap = batch.BaseOffset - expected
		}
	}

	p.lastBatchLast = batch.LastOffset
	p.haveLastBatch = true
}

func (p *Processor) emit(batch *Batch) {
	if p.OnBatch != nil {
		p.OnBatch(batch)
	}
}
