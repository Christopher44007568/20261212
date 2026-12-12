package muxframe

// Frame types implemented by this parser. Unknown numeric types are retained
// on each record instead of being treated as framing boundaries.
const (
	TypeData         byte = 0
	TypeHeaders      byte = 1
	TypeSettings     byte = 4
	TypePing         byte = 6
	TypeWindowUpdate byte = 8
)

const (
	FlagEndStream  byte = 0x01
	FlagAck        byte = 0x01
	FlagEndHeaders byte = 0x04
	FlagPadded     byte = 0x08
	FlagPriority   byte = 0x20
)

const (
	HeaderLen            = 9
	MaxFramePayload      = 16384
	maxFrameLength       = HeaderLen + MaxFramePayload
	DefaultStreamSlots   = 4096
	DefaultInitialWindow = 65535
	FlowControlVersion   = 1
	MaxInt31             = 1<<31 - 1
)

const (
	streamUnused = iota
	streamActive
	streamClosed
)

// ConnectionIdentity is attached to every emitted record.
type ConnectionIdentity struct {
	ID                 string `json:"id"`
	Protocol           string `json:"protocol"`
	FlowControlVersion int    `json:"flow_control_version"`
}

// ParseError identifies the first invalid part of a complete frame or a
// truncated tail. Offsets are absolute byte positions in the connection byte
// stream.
type ParseError struct {
	Kind   string `json:"kind"`
	Offset int64  `json:"offset"`
}

// Record is one complete frame, or a truncated frame at Finish. A frame is
// emitted only after all of its declared bytes are available.
type Record struct {
	Seq               int                `json:"seq"`
	Connection        ConnectionIdentity `json:"connection"`
	Accepted          bool               `json:"accepted"`
	FrameOffset       int64              `json:"frame_offset"`
	HeaderRange       [2]int64           `json:"header_range"`
	FrameType         string             `json:"frame_type"`
	FrameTypeCode     byte               `json:"frame_type_code"`
	Flags             byte               `json:"flags"`
	StreamID          uint32             `json:"stream_id"`
	StreamState       string             `json:"stream_state"`
	Closed            bool               `json:"closed"`
	PayloadRange      [2]int64           `json:"payload_range"`
	HeaderBlockRange  *[2]int64          `json:"header_block_range,omitempty"`
	HeaderBlockLength int                `json:"header_block_length"`
	DataRange         *[2]int64          `json:"data_range,omitempty"`
	PaddingLength     *int               `json:"padding_length,omitempty"`
	PriorityStreamID  *uint32            `json:"priority_stream_id,omitempty"`
	PriorityWeight    *uint8             `json:"priority_weight,omitempty"`
	HeadersEndHeaders bool               `json:"headers_end_headers,omitempty"`
	CloseReason       string             `json:"close_reason,omitempty"`
	WindowIncrement   *uint32            `json:"window_increment,omitempty"`
	WindowRange       *[2]int64          `json:"window_range,omitempty"`
	WindowBefore      *int64             `json:"window_before,omitempty"`
	WindowAfter       *int64             `json:"window_after,omitempty"`
	SettingsCount     *int               `json:"settings_count,omitempty"`
	Error             *ParseError        `json:"error,omitempty"`
}

type streamState struct {
	window int32
	state  uint8
}

// Conn is a single multiplexed connection. Its fixed-size state is under
// 128 KiB: 4096 stream slots plus one maximum-frame reassembly buffer.
type Conn struct {
	identity     ConnectionIdentity
	buffer       [maxFrameLength]byte
	streams      [DefaultStreamSlots]streamState
	base         int64
	buffered     int
	seq          int
	connWindow   int64
	lastStreamID uint32
	closed       bool
}
