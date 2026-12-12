package kafkabatch

import "errors"

// ErrTruncated means a complete frame cannot be assembled from the bytes
// currently available. A streaming caller should retain the prefix and feed
// more bytes.
var ErrTruncated = errors.New("kafkabatch: truncated frame")

const (
	StatusValid            = "valid"
	StatusChecksumMismatch = "checksum_mismatch"
	StatusRecordParseError = "record_parse_error"
	StatusTruncated        = "truncated"
	StatusInvalidHeader    = "invalid_header"
	StatusResyncBoundary   = "resync_boundary"
	StatusUnsupportedCodec = "unsupported_codec"
)

// ParseError identifies a frame header that cannot define a trustworthy
// batch boundary.
type ParseError struct {
	At     int64
	Kind   string
	Reason string
	Magic  int
}

func (e *ParseError) Error() string {
	if e == nil {
		return "kafkabatch: parse error"
	}
	return "kafkabatch: " + e.Kind + " at offset " + formatInt64(e.At) + ": " + e.Reason
}

func newParseError(at int64, kind, reason string) *ParseError {
	return &ParseError{At: at, Kind: kind, Reason: reason}
}

func formatInt64(v int64) string {
	if v == 0 {
		return "0"
	}
	negative := v < 0
	if negative {
		v = -v
	}
	var buf [24]byte
	i := len(buf)
	for v > 0 {
		i--
		buf[i] = byte('0' + v%10)
		v /= 10
	}
	if negative {
		i--
		buf[i] = '-'
	}
	return string(buf[i:])
}
