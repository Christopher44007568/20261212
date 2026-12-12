package kafkabatch

// Stream accepts arbitrary byte chunks and preserves parser state across
// Feed calls. It keeps only the unconsumed prefix plus one pending frame.
type Stream struct {
	processor *Processor
	buffer    []byte
	base      int64
	highWater int
}

// NewStream creates a chunked parser.
func NewStream(options ...Option) *Stream {
	return &Stream{processor: NewProcessor(options...)}
}

// Processor exposes the stateful processor and checkpoint.
func (s *Stream) Processor() *Processor {
	return s.processor
}

// Feed appends one transport chunk and processes every complete frame.
func (s *Stream) Feed(chunk []byte) error {
	s.processor.addBytes(int64(len(chunk)))
	s.buffer = append(s.buffer, chunk...)
	if len(s.buffer) > s.highWater {
		s.highWater = len(s.buffer)
	}
	return s.process(false)
}

// HighWaterBytes reports the largest unconsumed parser buffer retained by
// this stream. Processor state itself is fixed-size apart from counters.
func (s *Stream) HighWaterBytes() int {
	return s.highWater
}

// Finish flushes a final truncated tail as a bad boundary.
func (s *Stream) Finish() error {
	return s.process(true)
}

func (s *Stream) process(final bool) error {
	for len(s.buffer) > 0 {
		batch, consumed, err := parseFrameAt(s.buffer, 0, s.base, s.processor.options())
		if err == nil {
			nextAbsolute := handleParsedBatch(s.processor, s.buffer, 0, s.base, batch, consumed)
			s.compact(int(nextAbsolute - s.base))
			continue
		}

		if err == ErrTruncated {
			if final {
				candidatePos, candidate, found := findCandidate(s.buffer, 1, s.base, s.processor.options())
				if found {
					s.processor.Handle(badBoundaryBatch(
						s.base, s.base+int64(candidatePos), StatusTruncated,
						"declared batch body is truncated; resynchronized at next valid batch",
					))
					s.processor.Handle(candidate)
					consumed = int(candidate.End - s.base)
					s.compact(consumed)
					continue
				}
				s.processor.Handle(badBoundaryBatch(
					s.base, s.base+int64(len(s.buffer)), StatusTruncated,
					"stream ended before the declared batch was complete",
				))
				s.buffer = nil
			}
			return nil
		}

		var headerError *ParseError
		if asParseError(err, &headerError) {
			candidatePos, candidate, found := findCandidate(s.buffer, 1, s.base, s.processor.options())
			if found {
				s.processor.Handle(badBoundaryBatch(
					s.base, s.base+int64(candidatePos), StatusResyncBoundary, headerError.Reason,
				))
				s.processor.Handle(candidate)
				consumed = int(candidate.End - s.base)
				s.compact(consumed)
				continue
			}
			if final {
				s.processor.Handle(badBoundaryBatch(
					s.base, s.base+int64(len(s.buffer)), StatusInvalidHeader, headerError.Reason,
				))
				s.buffer = nil
			}
			return nil
		}

		if final {
			s.processor.Handle(badBoundaryBatch(
				s.base, s.base+int64(len(s.buffer)), StatusInvalidHeader, err.Error(),
			))
			s.buffer = nil
		}
		return nil
	}
	return nil
}

func (s *Stream) compact(consumed int) {
	if consumed <= 0 {
		return
	}
	if consumed > len(s.buffer) {
		consumed = len(s.buffer)
	}
	s.buffer = s.buffer[consumed:]
	s.base += int64(consumed)
}

func asParseError(err error, target **ParseError) bool {
	for err != nil {
		if parseErr, ok := err.(*ParseError); ok {
			*target = parseErr
			return true
		}
		type unwrapper interface{ Unwrap() error }
		u, ok := err.(unwrapper)
		if !ok {
			return false
		}
		err = u.Unwrap()
	}
	return false
}
