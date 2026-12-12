package kafkabatch

// Range is a half-open byte interval [Start, End) in the logical input stream.
type Range struct {
	Start int64 `json:"start"`
	End   int64 `json:"end"`
}

func (r Range) Len() int64 {
	return r.End - r.Start
}

// Flags decodes the batch/record attribute bits used by Kafka RecordBatch
// versions 0, 1 and 2.
type Flags struct {
	Raw              uint16 `json:"raw"`
	CompressionCodec int    `json:"compression_codec"`
	Compression      string `json:"compression"`
	TimestampType    string `json:"timestamp_type"`
	LogAppendTime    bool   `json:"log_append_time"`
	Transactional    bool   `json:"transactional"`
	Control          bool   `json:"control"`
	DeleteHorizonSet bool   `json:"delete_horizon"`
}

// Checksum reports both the stored and recomputed checksum.
type Checksum struct {
	Algorithm    string `json:"algorithm"`
	Expected     uint32 `json:"expected"`
	Actual       uint32 `json:"actual"`
	Valid        bool   `json:"valid"`
	Checked      bool   `json:"checked"`
	CoveredRange *Range `json:"covered_range,omitempty"`
}

// Header is one V2 record header.
type Header struct {
	Key         string `json:"key"`
	KeyRange    Range  `json:"key_range"`
	ValueRange  *Range `json:"value_range,omitempty"`
	ValueLength int    `json:"value_length"`
}

// Record is one logical Kafka record. For compressed batches, Range and
// BodyRange describe coordinates inside the decompressed record sequence when
// the individual compressed bytes cannot be addressed directly.
type Record struct {
	Seq               uint64   `json:"seq"`
	BatchSeq          uint64   `json:"batch_seq"`
	Index             int      `json:"index"`
	Offset            int64    `json:"offset"`
	Timestamp         int64    `json:"timestamp"`
	TimestampDelta    int64    `json:"timestamp_delta,omitempty"`
	ProducerSequence  int64    `json:"producer_sequence,omitempty"`
	Attributes        byte     `json:"attributes"`
	Range             Range    `json:"range"`
	BodyRange         Range    `json:"body_range"`
	KeyRange          *Range   `json:"key_range,omitempty"`
	ValueRange        *Range   `json:"value_range,omitempty"`
	KeyLength         int      `json:"key_length"`
	ValueLength       int      `json:"value_length"`
	Headers           []Header `json:"headers,omitempty"`
	CompressedInner   bool     `json:"compressed_inner,omitempty"`
	Accepted          bool     `json:"accepted"`
	Duplicate         bool     `json:"duplicate,omitempty"`
	TimestampRollback bool     `json:"timestamp_rollback,omitempty"`
	RejectReasons     []string `json:"reject_reasons,omitempty"`

	controlType string `json:"-"`
}

// Continuity describes offset and timestamp ordering relative to previously
// committed batches in the same partition stream.
type Continuity struct {
	Status             string `json:"status"`
	ExpectedBase       *int64 `json:"expected_base,omitempty"`
	PreviousLastOffset *int64 `json:"previous_last_offset,omitempty"`
	Gap                int64  `json:"gap,omitempty"`
	DuplicateRecords   int    `json:"duplicate_records,omitempty"`
	TimestampRollbacks int    `json:"timestamp_rollbacks,omitempty"`
}

// Batch is the complete parser result for one physical batch or a recovered
// bad-batch interval.
type Batch struct {
	BatchSeq             uint64     `json:"batch_seq"`
	Start                int64      `json:"start"`
	End                  int64      `json:"end"`
	FrameRange           Range      `json:"frame_range"`
	HeaderRange          Range      `json:"header_range"`
	BodyRange            Range      `json:"body_range"`
	BadBoundary          *Range     `json:"bad_boundary,omitempty"`
	BaseOffset           int64      `json:"base_offset"`
	LastOffset           int64      `json:"last_offset"`
	Magic                int        `json:"magic"`
	Version              string     `json:"version"`
	Flags                Flags      `json:"flags"`
	Checksum             Checksum   `json:"checksum"`
	Status               string     `json:"status"`
	Error                string     `json:"error,omitempty"`
	DeclaredLength       int        `json:"declared_length"`
	DeclaredRecordCount  int        `json:"declared_record_count"`
	ParsedRecordCount    int        `json:"parsed_record_count"`
	PartitionLeaderEpoch int32      `json:"partition_leader_epoch,omitempty"`
	ProducerID           int64      `json:"producer_id,omitempty"`
	ProducerEpoch        int16      `json:"producer_epoch,omitempty"`
	BaseSequence         int32      `json:"base_sequence,omitempty"`
	BaseTimestamp        int64      `json:"base_timestamp,omitempty"`
	MaxTimestamp         int64      `json:"max_timestamp,omitempty"`
	ControlType          string     `json:"control_type,omitempty"`
	Records              []*Record  `json:"records"`
	Continuity           Continuity `json:"continuity"`
}

// Summary contains the exact-once accounting for a parse run.
type Summary struct {
	Bytes              int64  `json:"bytes"`
	Batches            int64  `json:"batches"`
	ValidBatches       int64  `json:"valid_batches"`
	BadBatches         int64  `json:"bad_batches"`
	ParsedRecords      int64  `json:"parsed_records"`
	SubmittedRecords   uint64 `json:"submitted_records"`
	DuplicateRecords   int64  `json:"duplicate_records"`
	TimestampRollbacks int64  `json:"timestamp_rollbacks"`
	SequenceHighWater  uint64 `json:"sequence_high_water"`
}

// Report is returned by ParseBytes.
type Report struct {
	Batches []*Batch `json:"batches"`
	Summary Summary  `json:"summary"`
}

// Checkpoint is the small per-partition state that can be carried across a
// process restart or explicit stream resumption.
type Checkpoint struct {
	SequenceHighWater uint64 `json:"sequence_high_water"`
	LastOffset        int64  `json:"last_offset"`
	HaveLastOffset    bool   `json:"have_last_offset"`
	LastBatchLast     int64  `json:"last_batch_last"`
	HaveLastBatch     bool   `json:"have_last_batch"`
	LastTimestamp     int64  `json:"last_timestamp"`
	HaveLastTimestamp bool   `json:"have_last_timestamp"`
	BatchCount        int64  `json:"batch_count"`
	ValidBatchCount   int64  `json:"valid_batch_count"`
	BadBatchCount     int64  `json:"bad_batch_count"`
	ParsedRecordCount int64  `json:"parsed_record_count"`
	DuplicateCount    int64  `json:"duplicate_count"`
	TimestampRollback int64  `json:"timestamp_rollback"`
}

// Options controls verification and safety limits.
type Options struct {
	VerifyChecksums bool
	MaxFrameBytes   int
	Partition       string
	InitialSequence uint64
	Checkpoint      *Checkpoint
	OnBatch         func(*Batch)
}

// Option configures a Processor or Stream.
type Option func(*Options)

func defaultOptions() Options {
	return Options{
		VerifyChecksums: true,
		MaxFrameBytes:   64 << 20,
		Partition:       "0",
	}
}

// WithChecksums enables or disables checksum verification. Verification is
// enabled by default because checksum state is part of the contract.
func WithChecksums(enabled bool) Option {
	return func(o *Options) { o.VerifyChecksums = enabled }
}

// WithMaxFrameBytes rejects declared frames larger than the limit during
// resynchronization. The limit does not cap the logical stream.
func WithMaxFrameBytes(limit int) Option {
	return func(o *Options) {
		if limit > 0 {
			o.MaxFrameBytes = limit
		}
	}
}

// WithPartition labels the partition state. The parser itself is independent
// of the label, which is useful when one process manages several partitions.
func WithPartition(partition string) Option {
	return func(o *Options) { o.Partition = partition }
}

// WithInitialSequence starts the global submitted-record sequence at a
// caller-provided high-water mark.
func WithInitialSequence(sequence uint64) Option {
	return func(o *Options) { o.InitialSequence = sequence }
}

// WithCheckpoint restores the exact-once and continuity state.
func WithCheckpoint(checkpoint Checkpoint) Option {
	return func(o *Options) { cp := checkpoint; o.Checkpoint = &cp }
}

// WithBatchHandler installs a callback for every emitted batch, including bad
// boundaries.
func WithBatchHandler(handler func(*Batch)) Option {
	return func(o *Options) { o.OnBatch = handler }
}
