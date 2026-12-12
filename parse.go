package kafkabatch

// ParseBytes parses a complete in-memory Kafka log stream. The returned report
// contains valid batches, recovered bad boundaries and exact-once accounting.
func ParseBytes(data []byte, options ...Option) (*Report, error) {
	var batches []*Batch
	options = append(options, WithBatchHandler(func(batch *Batch) {
		batches = append(batches, batch)
	}))
	processor := NewProcessor(options...)
	Scan(data, processor)
	summary := processor.Summary()
	summary.Bytes = int64(len(data))
	return &Report{Batches: batches, Summary: summary}, nil
}
