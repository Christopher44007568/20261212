package muxframe

import "errors"

// ErrFrameTooLarge is returned when a frame declares more than
// MaxFramePayload bytes. The limited parser cannot locate a later boundary,
// so FeedEach emits one error record and closes the connection.
var ErrFrameTooLarge = errors.New("muxframe: frame exceeds 16384-byte payload limit")

// ErrClosed is returned after a fatal framing error has closed the parser.
var ErrClosed = errors.New("muxframe: connection parser is closed")

// Option configures NewConn.
type Option func(*Conn)

// WithConnectionID sets the identity emitted on every record.
func WithConnectionID(id string) Option {
	return func(c *Conn) { c.identity.ID = id }
}

// NewConn returns a parser in the initial mux-frame/1 state.
func NewConn(options ...Option) *Conn {
	c := &Conn{
		identity: ConnectionIdentity{
			ID:                 "sample-conn",
			Protocol:           "mux-frame/1",
			FlowControlVersion: FlowControlVersion,
		},
		connWindow: DefaultInitialWindow,
	}
	for _, option := range options {
		option(c)
	}
	return c
}

// Reset clears all stream, window, sequence and partial-frame state while
// retaining the configured connection identity.
func (c *Conn) Reset() {
	id := c.identity
	*c = Conn{identity: id, connWindow: DefaultInitialWindow}
}

// Feed parses contiguous fragments and returns completed records.
func (c *Conn) Feed(p []byte) []Record {
	var out []Record
	c.FeedEach(p, func(r *Record) { out = append(out, *r) })
	return out
}

// FeedEach is Feed with callback emission. The callback receives a pointer
// that is only valid during that callback. Complete frames stay in the
// fixed reassembly buffer, so callers may reuse or release the input slice
// as soon as FeedEach returns.
func (c *Conn) FeedEach(p []byte, emit func(*Record)) error {
	if c.closed {
		return ErrClosed
	}
	for len(p) > 0 {
		n := copy(c.buffer[c.buffered:], p)
		c.buffered += n
		p = p[n:]

		for c.buffered >= HeaderLen {
			payloadLen := framePayloadLen(c.buffer[:HeaderLen])
			if payloadLen > MaxFramePayload {
				rec := c.fatalRecord("frame_too_large", c.base)
				emit(&rec)
				return ErrFrameTooLarge
			}
			frameLen := HeaderLen + payloadLen
			if c.buffered < frameLen {
				break
			}
			rec := c.parseFrame(c.buffer[:frameLen])
			c.base += int64(frameLen)
			emit(&rec)
			remaining := c.buffered - frameLen
			copy(c.buffer[:], c.buffer[frameLen:c.buffered])
			c.buffered = remaining
			if c.closed {
				return ErrFrameTooLarge
			}
		}
	}
	return nil
}

// Finish reports a partial trailing frame. It does not publish it earlier.
func (c *Conn) Finish() []Record {
	if c.buffered == 0 || c.closed {
		return nil
	}
	offset := c.buffered
	rec := c.baseRecord()
	rec.Accepted = false
	rec.FrameTypeCode = 0
	rec.FrameType = "UNKNOWN"
	rec.StreamState = "connection"
	rec.HeaderRange = [2]int64{c.base, c.base + int64(min(offset, HeaderLen))}
	rec.PayloadRange = [2]int64{c.base + int64(HeaderLen), c.base + int64(offset)}
	rec.Error = &ParseError{Kind: "truncated_frame", Offset: c.base + int64(offset)}
	c.buffered = 0
	c.seq++
	return []Record{rec}
}

func (c *Conn) parseFrame(frame []byte) Record {
	rec := c.baseRecord()
	payloadLen := framePayloadLen(frame)
	flags := frame[4]
	typ := frame[3]
	streamID := uint32(frame[5])<<24 | uint32(frame[6])<<16 | uint32(frame[7])<<8 | uint32(frame[8])
	streamID &= 1<<31 - 1

	rec.FrameOffset = c.base
	rec.HeaderRange = [2]int64{c.base, c.base + HeaderLen}
	rec.FrameTypeCode = typ
	rec.FrameType = frameTypeName(typ)
	rec.Flags = flags
	rec.StreamID = streamID
	rec.PayloadRange = [2]int64{c.base + HeaderLen, c.base + HeaderLen + int64(payloadLen)}

	errKind := c.parseFrameByType(frame, &rec, streamID, flags, payloadLen)
	if errKind != "" {
		rec.Accepted = false
		rec.Error = &ParseError{Kind: errKind, Offset: c.errorOffset(errKind, payloadLen)}
	}
	c.seq++
	return rec
}

func (c *Conn) parseFrameByType(frame []byte, rec *Record, streamID uint32, flags byte, payloadLen int) string {
	switch rec.FrameTypeCode {
	case TypeData:
		return c.parseData(frame, rec, streamID, flags, payloadLen)
	case TypeHeaders:
		return c.parseHeaders(frame, rec, streamID, flags, payloadLen)
	case TypeSettings:
		return c.parseSettings(frame, rec, streamID, flags, payloadLen)
	case TypePing:
		return c.parsePing(rec, streamID, flags, payloadLen)
	case TypeWindowUpdate:
		return c.parseWindowUpdate(frame, rec, streamID, flags, payloadLen)
	default:
		return "unknown_frame_type"
	}
}

func (c *Conn) errorOffset(kind string, payloadLen int) int64 {
	if kind == "unknown_frame_type" {
		return c.base + 3
	}
	return c.base + HeaderLen
}

func (c *Conn) parseData(frame []byte, rec *Record, streamID uint32, flags byte, payloadLen int) string {
	if streamID == 0 {
		rec.StreamState = "connection"
		return "data_on_connection"
	}
	if flags&^(FlagEndStream|FlagPadded) != 0 {
		rec.StreamState = "invalid"
		return "unsupported_data_flags"
	}
	payloadStart := c.base + HeaderLen
	payloadEnd := payloadStart + int64(payloadLen)
	dataStart, dataEnd := payloadStart, payloadEnd

	if flags&FlagPadded != 0 {
		if payloadLen == 0 {
			rec.StreamState = "invalid"
			return "padding_length_truncated"
		}
		padding := int(frame[HeaderLen])
		if padding >= payloadLen {
			rec.StreamState = "invalid"
			return "padding_overflow"
		}
		rec.PaddingLength = &padding
		dataStart = payloadStart + 1
		dataEnd = payloadEnd - int64(padding)
	}
	rec.DataRange = &[2]int64{dataStart, dataEnd}

	stream, kind := c.streamForFrame(rec, streamID)
	if kind != "" {
		return kind
	}
	if c.connWindow < int64(payloadLen) || int64(stream.window) < int64(payloadLen) {
		return "flow_control_window_exceeded"
	}
	c.connWindow -= int64(payloadLen)
	stream.window -= int32(payloadLen)

	if flags&FlagEndStream != 0 {
		stream.state = streamClosed
		rec.Closed = true
		rec.StreamState = "closed"
		rec.CloseReason = "end_stream"
	}
	return ""
}

func (c *Conn) parseHeaders(frame []byte, rec *Record, streamID uint32, flags byte, payloadLen int) string {
	if streamID == 0 {
		rec.StreamState = "connection"
		return "headers_on_connection"
	}
	if flags&^(FlagEndStream|FlagEndHeaders|FlagPadded|FlagPriority) != 0 {
		rec.StreamState = "invalid"
		return "unsupported_headers_flags"
	}

	blockStart := HeaderLen
	blockEnd := HeaderLen + payloadLen
	if flags&FlagPadded != 0 {
		if payloadLen == 0 {
			rec.StreamState = "invalid"
			return "padding_length_truncated"
		}
		padding := int(frame[HeaderLen])
		if padding >= payloadLen {
			rec.StreamState = "invalid"
			return "padding_overflow"
		}
		blockStart++
		blockEnd -= padding
	}
	if flags&FlagPriority != 0 {
		if blockEnd-blockStart < 5 {
			rec.StreamState = "invalid"
			return "priority_truncated"
		}
		dependency := uint32(frame[blockStart])<<24 | uint32(frame[blockStart+1])<<16 |
			uint32(frame[blockStart+2])<<8 | uint32(frame[blockStart+3])
		dependency &= 1<<31 - 1
		weight := frame[blockStart+4]
		rec.PriorityStreamID = &dependency
		rec.PriorityWeight = &weight
		blockStart += 5
	}
	if blockEnd < blockStart {
		rec.StreamState = "invalid"
		return "header_block_overflow"
	}

	stream, kind := c.streamForFrame(rec, streamID)
	rangeStart := c.base + int64(blockStart)
	rangeEnd := c.base + int64(blockEnd)
	rec.HeaderBlockRange = &[2]int64{rangeStart, rangeEnd}
	rec.HeaderBlockLength = blockEnd - blockStart
	rec.HeadersEndHeaders = flags&FlagEndHeaders != 0
	if kind != "" {
		return kind
	}
	if flags&FlagEndStream != 0 {
		stream.state = streamClosed
		rec.Closed = true
		rec.StreamState = "closed"
		rec.CloseReason = "end_stream"
	}
	return ""
}

func (c *Conn) parseSettings(frame []byte, rec *Record, streamID uint32, flags byte, payloadLen int) string {
	rec.StreamState = "connection"
	if streamID != 0 {
		return "settings_on_stream"
	}
	if flags&^FlagAck != 0 {
		return "unsupported_settings_flags"
	}
	if flags&FlagAck != 0 && payloadLen != 0 {
		return "settings_ack_with_payload"
	}
	if payloadLen%6 != 0 {
		return "settings_length_invalid"
	}
	count := payloadLen / 6
	rec.SettingsCount = &count
	return ""
}

func (c *Conn) parsePing(rec *Record, streamID uint32, flags byte, payloadLen int) string {
	rec.StreamState = "connection"
	if streamID != 0 {
		return "ping_on_stream"
	}
	if payloadLen != 8 {
		return "ping_length_invalid"
	}
	if flags&^FlagAck != 0 {
		return "unsupported_ping_flags"
	}
	return ""
}

func (c *Conn) parseWindowUpdate(frame []byte, rec *Record, streamID uint32, flags byte, payloadLen int) string {
	if streamID == 0 {
		rec.StreamState = "connection"
	}
	windowEnd := c.base + HeaderLen + int64(min(payloadLen, 4))
	windowRange := [2]int64{c.base + HeaderLen, windowEnd}
	rec.WindowRange = &windowRange
	if payloadLen != 4 {
		return "window_update_length_invalid"
	}
	if flags != 0 {
		return "unsupported_window_update_flags"
	}
	increment := windowIncrement(frame)
	inc := increment
	rec.WindowIncrement = &inc
	if streamID == 0 {
		before := c.connWindow
		rec.WindowBefore = &before
		if increment == 0 {
			return "zero_window_increment"
		}
		if int64(MaxInt31) < before+int64(increment) {
			return "flow_control_window_overflow"
		}
		c.connWindow += int64(increment)
		after := c.connWindow
		rec.WindowAfter = &after
		return ""
	}
	stream, kind := c.streamForFrame(rec, streamID)
	if kind != "" {
		if stream != nil {
			before := int64(stream.window)
			rec.WindowBefore = &before
		}
		return kind
	}
	before := int64(stream.window)
	rec.WindowBefore = &before
	if increment == 0 {
		return "zero_window_increment"
	}
	if int64(MaxInt31) < before+int64(increment) {
		return "flow_control_window_overflow"
	}
	stream.window += int32(increment)
	after := int64(stream.window)
	rec.WindowAfter = &after
	return ""
}

func windowIncrement(frame []byte) uint32 {
	value := uint32(frame[HeaderLen])<<24 | uint32(frame[HeaderLen+1])<<16 |
		uint32(frame[HeaderLen+2])<<8 | uint32(frame[HeaderLen+3])
	return value & (1<<31 - 1)
}

func (c *Conn) streamForFrame(rec *Record, id uint32) (*streamState, string) {
	idx := int(id - 1)
	if id == 0 || idx >= len(c.streams) {
		rec.StreamState = "invalid"
		return nil, "stream_id_out_of_range"
	}
	stream := &c.streams[idx]
	if stream.state == streamUnused {
		if id <= c.lastStreamID {
			rec.StreamState = "invalid"
			return nil, "duplicate_stream_id"
		}
		stream.state = streamActive
		stream.window = DefaultInitialWindow
		c.lastStreamID = id
	}
	if stream.state == streamClosed {
		rec.StreamState = "closed"
		rec.Closed = true
		rec.CloseReason = "end_stream"
		return stream, "closed_stream_frame"
	}
	rec.StreamState = "active"
	return stream, ""
}

func (c *Conn) baseRecord() Record {
	return Record{
		Seq:               c.seq + 1,
		Connection:        c.identity,
		Accepted:          true,
		StreamState:       "connection",
		HeaderBlockLength: 0,
	}
}

func (c *Conn) fatalRecord(kind string, offset int64) Record {
	c.closed = true
	rec := c.baseRecord()
	rec.Accepted = false
	rec.FrameType = "UNKNOWN"
	rec.Error = &ParseError{Kind: kind, Offset: offset}
	c.seq++
	return rec
}

func framePayloadLen(frame []byte) int {
	return int(uint32(frame[0])<<16 | uint32(frame[1])<<8 | uint32(frame[2]))
}

func frameTypeName(typ byte) string {
	switch typ {
	case TypeData:
		return "DATA"
	case TypeHeaders:
		return "HEADERS"
	case TypeSettings:
		return "SETTINGS"
	case TypePing:
		return "PING"
	case TypeWindowUpdate:
		return "WINDOW_UPDATE"
	default:
		return "UNKNOWN"
	}
}
