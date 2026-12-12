package bgp

// Peer identifies the session endpoint learned from a valid OPEN message.
type Peer struct {
	Version uint8  `json:"version"`
	ASN     uint16 `json:"asn"`
	ASN4    uint32 `json:"asn4,omitempty"`
	ID      string `json:"id"` // BGP identifier, dotted quad
}

// AttrInfo describes one path attribute in wire order. Ranges are
// message-relative byte offsets, half-open [start, end).
type AttrInfo struct {
	Type       uint8  `json:"type"`
	Flags      uint8  `json:"flags"`
	Known      bool   `json:"known"` // well-known attribute type per RFC 4271
	Range      [2]int `json:"range"`
	ValueRange [2]int `json:"value_range"`
}

// Duplicate reports a prefix repeated within one section of one message.
type Duplicate struct {
	Prefix  string `json:"prefix"`
	Section string `json:"section"` // "withdrawn" or "nlri"
	Offset  int    `json:"offset"`  // message-relative offset of the repeated occurrence
}

// NotificationInfo carries NOTIFICATION code/subcode.
type NotificationInfo struct {
	Code    uint8 `json:"code"`
	SubCode uint8 `json:"subcode"`
}

// PrefixInfo is one decoded prefix with its semantic state and exact wire
// location. The string slices in Record remain the compact IPv4 sections.
type PrefixInfo struct {
	Family    string `json:"family"`  // "ipv4" or "ipv6"
	State     string `json:"state"`   // "reachable" or "withdrawn"
	Section   string `json:"section"` // withdrawn, nlri, mp_reach, mp_unreach
	Prefix    string `json:"prefix"`
	Offset    int    `json:"offset"` // message-relative offset of the prefix-length byte
	AttrType  uint8  `json:"attr_type,omitempty"`
	AttrIndex int    `json:"attr_index,omitempty"`
}

// MPInfo describes a decoded RFC 4760 multiprotocol attribute.
type MPInfo struct {
	AttrIndex  int          `json:"attr_index"`
	Type       uint8        `json:"type"` // 14 = MP_REACH_NLRI, 15 = MP_UNREACH_NLRI
	Flags      uint8        `json:"flags"`
	AFI        uint16       `json:"afi"`
	SAFI       uint8        `json:"safi"`
	Family     string       `json:"family"`
	NextHop    string       `json:"next_hop,omitempty"`
	Range      [2]int       `json:"range"`
	ValueRange [2]int       `json:"value_range"`
	Reach      []PrefixInfo `json:"reach,omitempty"`
	Withdrawn  []PrefixInfo `json:"withdrawn,omitempty"`
}

// Record is the per-message output of the parser.
//
// Withdrawn, NLRI and AttrOrder are always non-nil for UPDATE messages so an
// empty reachable set is distinguishable from a withdrawn-only update and
// from a non-UPDATE record (where the fields stay nil).
type Record struct {
	Seq            uint64            `json:"seq"`
	StreamOffset   uint64            `json:"stream_offset"`
	Length         int               `json:"length"`
	Type           string            `json:"type"` // open, update, keepalive, notification, route_refresh, unknown
	Peer           *Peer             `json:"peer,omitempty"`
	WithdrawnRange *[2]int           `json:"withdrawn_range,omitempty"`
	AttrsRange     *[2]int           `json:"attrs_range,omitempty"`
	NLRIRange      *[2]int           `json:"nlri_range,omitempty"`
	AttrOrder      []AttrInfo        `json:"attr_order"`
	Withdrawn      []string          `json:"withdrawn"`
	NLRI           []string          `json:"nlri"`
	MPAttributes   []MPInfo          `json:"mp_attributes,omitempty"`
	Duplicates     []Duplicate       `json:"duplicates,omitempty"`
	Notification   *NotificationInfo `json:"notification,omitempty"`
	Error          *ParseError       `json:"error,omitempty"`
}
