package bgp

// Error kinds reported in Record.Error. Offset is always relative to the
// start of the offending BGP message (byte 0 = first marker byte).
const (
	ErrBadMarker              = "bad_marker"               // marker byte != 0xff
	ErrBadLength              = "bad_length"               // declared length outside [19, 4096] or mismatched
	ErrUnknownType            = "unknown_type"             // message type not in 1..5
	ErrVersionMismatch        = "version_mismatch"         // OPEN version != 4
	ErrOpenTruncated          = "open_truncated"           // OPEN body shorter than fixed part
	ErrOpenOptionsTruncated   = "open_options_truncated"   // OPEN optional parameters run past body
	ErrOpenParameterTruncated = "open_parameter_truncated" // one OPEN parameter header/value is cut
	ErrKeepaliveBadLength     = "keepalive_bad_length"     // KEEPALIVE length != 19
	ErrWithdrawnLenTruncated  = "withdrawn_len_truncated"  // withdrawn-routes length field cut off
	ErrWithdrawnLenOverflow   = "withdrawn_len_overflow"   // withdrawn section runs past message end
	ErrAttrLenTruncated       = "attr_len_truncated"       // path-attribute length field cut off
	ErrAttrLenOverflow        = "attr_len_overflow"        // attribute section runs past message end
	ErrAttrHeaderTruncated    = "attr_header_truncated"    // attribute flags/type/length cut off
	ErrAttrValueTruncated     = "attr_value_truncated"     // attribute value runs past attribute section
	ErrAttrFlagsInvalid       = "attr_flags_invalid"       // reserved bits set or optional bit inconsistent
	ErrMPTruncated            = "mp_truncated"             // MP_REACH/MP_UNREACH fixed fields or NLRI are cut
	ErrMPFamilyUnsupported    = "mp_family_unsupported"    // MP AFI is not IPv4/IPv6 in this decoder
	ErrPrefixLenInvalid       = "prefix_len_invalid"       // prefix length byte > 32
	ErrPrefixTruncated        = "prefix_truncated"         // prefix bytes run past section end
	ErrTruncatedMessage       = "truncated_message"        // stream ended mid-message
)

// ParseError describes the first error found in a message.
type ParseError struct {
	Kind   string `json:"kind"`
	Offset int    `json:"offset"` // message-relative byte offset
}
