package kafkabatch

import (
	"encoding/binary"
	"errors"
	"fmt"
)

const v2LengthFieldMinimum = 49 // 61-byte V2 header minus the 12-byte log overhead.
const legacyV0MinimumMessageSize = 14
const legacyV1MinimumMessageSize = 22

// parseFrameAt parses one frame starting at data[pos]. A nil batch and
// ErrTruncated means more bytes are needed. A *ParseError means the header
// cannot name a trustworthy frame boundary and the caller should resync.
func parseFrameAt(data []byte, pos int, absoluteBase int64, opts Options) (*Batch, int, error) {
	if pos < 0 || pos > len(data) {
		return nil, 0, newParseError(absoluteBase+int64(pos), "position", "frame position outside buffer")
	}
	remaining := len(data) - pos
	if remaining < 12 {
		return nil, 0, ErrTruncated
	}

	declared := int(binary.BigEndian.Uint32(data[pos+8 : pos+12]))
	if remaining < 17 {
		return nil, 0, ErrTruncated
	}
	magic := data[pos+16]
	start := absoluteBase + int64(pos)

	switch magic {
	case 2:
		if declared < v2LengthFieldMinimum {
			return nil, 0, newParseError(start+16, StatusInvalidHeader,
				fmt.Sprintf("V2 length field %d is smaller than fixed header %d", declared, v2LengthFieldMinimum))
		}
		if declared > opts.MaxFrameBytes {
			return nil, 0, newParseError(start+8, StatusInvalidHeader,
				fmt.Sprintf("V2 declared length %d exceeds limit %d", declared, opts.MaxFrameBytes))
		}
		total := 12 + declared
		if total > remaining {
			return nil, total, ErrTruncated
		}
		batch := parseV2Frame(data[pos:pos+total], start, opts)
		return batch, total, nil

	case 0, 1:
		minimumMessage := legacyV0MinimumMessageSize
		if magic == 1 {
			minimumMessage = legacyV1MinimumMessageSize
		}
		if declared < minimumMessage {
			return nil, 0, newParseError(start+16, StatusInvalidHeader,
				fmt.Sprintf("legacy message size %d is smaller than magic %d overhead %d", declared, magic, minimumMessage))
		}
		if declared > opts.MaxFrameBytes {
			return nil, 0, newParseError(start+8, StatusInvalidHeader,
				fmt.Sprintf("legacy message size %d exceeds limit %d", declared, opts.MaxFrameBytes))
		}
		total := 12 + declared
		if total > remaining {
			return nil, total, ErrTruncated
		}
		batch := parseLegacyFrame(data[pos:pos+total], start, opts)
		return batch, total, nil

	default:
		parseErr := newParseError(start+16, StatusInvalidHeader,
			fmt.Sprintf("unknown Kafka record batch magic %d", magic))
		parseErr.Magic = int(magic)
		return nil, 0, parseErr
	}
}

// findCandidate scans forward for the first frame that passes both structural
// parsing and checksum verification.
func findCandidate(data []byte, from int, absoluteBase int64, opts Options) (int, *Batch, bool) {
	for pos := from; pos+17 <= len(data); pos++ {
		batch, _, err := parseFrameAt(data, pos, absoluteBase, opts)
		if err == nil && batch != nil && batch.Status == StatusValid {
			return pos, batch, true
		}
	}
	return 0, nil, false
}

func badBoundaryBatch(start, end int64, status, reason string) *Batch {
	return &Batch{
		Start:       start,
		End:         end,
		FrameRange:  Range{Start: start, End: end},
		BadBoundary: &Range{Start: start, End: end},
		Status:      status,
		Error:       reason,
		Records:     []*Record{},
	}
}

// Scan parses a complete byte slice and feeds every batch or recovered bad
// boundary to the processor.
func Scan(data []byte, processor *Processor) {
	processor.addBytes(int64(len(data)))
	pos := 0
	for pos < len(data) {
		batch, consumed, err := parseFrameAt(data, pos, 0, processor.options())
		if err == nil {
			pos = int(handleParsedBatch(processor, data, pos, 0, batch, consumed))
			continue
		}

		if errors.Is(err, ErrTruncated) {
			candidatePos, candidate, found := findCandidate(data, pos+1, 0, processor.options())
			if found {
				processor.Handle(badBoundaryBatch(
					int64(pos), int64(candidatePos), StatusTruncated,
					"declared batch body is truncated; resynchronized at next valid batch",
				))
				processor.Handle(candidate)
				pos = int(candidate.End)
				continue
			}
			processor.Handle(badBoundaryBatch(
				int64(pos), int64(len(data)), StatusTruncated,
				"stream ended before the declared batch was complete",
			))
			return
		}

		var headerError *ParseError
		if errors.As(err, &headerError) {
			candidatePos, candidate, found := findCandidate(data, pos+1, 0, processor.options())
			if found {
				processor.Handle(badBoundaryBatch(
					int64(pos), int64(candidatePos), StatusResyncBoundary, headerError.Reason,
				))
				processor.Handle(candidate)
				pos = int(candidate.End)
				continue
			}
			badBatch := badBoundaryBatch(
				int64(pos), int64(len(data)), StatusInvalidHeader, headerError.Reason,
			)
			badBatch.Magic = headerError.Magic
			if badBatch.Magic != 0 {
				badBatch.Version = fmt.Sprintf("unknown-%d", badBatch.Magic)
			}
			processor.Handle(badBatch)
			return
		}

		processor.Handle(badBoundaryBatch(int64(pos), int64(len(data)), StatusInvalidHeader, err.Error()))
		return
	}
}

// handleParsedBatch emits a recognized frame. An invalid frame is allowed to
// yield to the earliest fully verifiable candidate later in the buffer. This
// preserves recovery when a truncated body makes the declared length overlap
// the following legal batch.
func handleParsedBatch(processor *Processor, data []byte, localPos int, absoluteBase int64, batch *Batch, consumed int) int64 {
	if batch.Status == StatusValid {
		processor.Handle(batch)
		return absoluteBase + int64(localPos) + int64(consumed)
	}

	candidatePos, candidate, found := findCandidate(data, localPos+1, absoluteBase, processor.options())
	if found {
		boundaryEnd := absoluteBase + int64(candidatePos)
		batch.BadBoundary = &Range{Start: batch.Start, End: boundaryEnd}
		batch.End = boundaryEnd
		batch.FrameRange.End = boundaryEnd
		if batch.Error == "" {
			batch.Error = "invalid batch; resynchronized at next verifiable batch"
		}
		processor.Handle(batch)
		processor.Handle(candidate)
		return candidate.End
	}

	processor.Handle(batch)
	return absoluteBase + int64(localPos) + int64(consumed)
}
