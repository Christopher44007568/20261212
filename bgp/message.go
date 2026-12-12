package bgp

import "net/netip"

const (
	// HeaderLen is the fixed BGP message header size: 16 marker + 2 length + 1 type.
	HeaderLen = 19
	// MaxMessageLen is the RFC 4271 maximum BGP message size.
	MaxMessageLen = 4096
)

// BGP message types.
const (
	msgOpen         = 1
	msgUpdate       = 2
	msgNotification = 3
	msgKeepalive    = 4
	msgRouteRefresh = 5
)

// Path attribute flag bits (RFC 4271 §4.3).
const (
	flagOptional   = 0x80
	flagTransitive = 0x40
	flagPartial    = 0x20
	flagExtLen     = 0x10
)

// wellKnownAttrTypes are the well-known attribute type codes of RFC 4271.
// Type 4 (MULTI_EXIT_DISC) is optional and therefore intentionally absent;
// type 7 (AGGREGATOR) is optional transitive as well.
var wellKnownAttrTypes = [256]bool{1: true, 2: true, 3: true, 5: true, 6: true}

// Shared immutable empty slices keep "empty set" distinct from nil (not an
// update) without allocating per message.
var (
	emptyStrings = []string{}
	emptyAttrs   = []AttrInfo{}
)

func u16(b []byte) int { return int(b[0])<<8 | int(b[1]) }

// ParseMessage parses exactly one complete BGP message. msg must contain the
// whole message and nothing else (Conn slices streams this way). peer is the
// session peer learned from earlier OPEN messages, or nil. It returns the
// record and, when the message is a valid OPEN, the newly established peer.
//
// Parsing stops at the first error; nothing past that offset is reported, so
// a truncated attribute or prefix never takes effect.
func ParseMessage(msg []byte, peer *Peer, seq uint64, streamOff uint64) (Record, *Peer) {
	var rec Record
	est := parseInto(&rec, msg, peer, seq, streamOff)
	return rec, est
}

// parseInto is ParseMessage writing into caller-provided storage.
func parseInto(rec *Record, msg []byte, peer *Peer, seq uint64, streamOff uint64) *Peer {
	*rec = Record{Seq: seq, StreamOffset: streamOff, Length: len(msg), Type: "unknown", Peer: peer}
	if len(msg) < HeaderLen {
		rec.Error = &ParseError{Kind: ErrTruncatedMessage, Offset: len(msg)}
		return nil
	}
	for i := 0; i < 16; i++ {
		if msg[i] != 0xff {
			rec.Error = &ParseError{Kind: ErrBadMarker, Offset: i}
			return nil
		}
	}
	declared := u16(msg[16:18])
	if declared < HeaderLen || declared > MaxMessageLen || declared != len(msg) {
		rec.Error = &ParseError{Kind: ErrBadLength, Offset: 16}
		return nil
	}
	switch msg[18] {
	case msgOpen:
		rec.Type = "open"
		return parseOpen(msg, rec)
	case msgUpdate:
		rec.Type = "update"
		parseUpdate(msg, rec)
		return nil
	case msgNotification:
		rec.Type = "notification"
		if len(msg) >= 21 {
			rec.Notification = &NotificationInfo{Code: msg[19], SubCode: msg[20]}
		}
		return nil
	case msgKeepalive:
		rec.Type = "keepalive"
		if len(msg) != HeaderLen {
			rec.Error = &ParseError{Kind: ErrKeepaliveBadLength, Offset: 16}
		}
		return nil
	case msgRouteRefresh:
		rec.Type = "route_refresh"
		return nil
	default:
		// Boundary is still honored: the declared length frames the message.
		rec.Error = &ParseError{Kind: ErrUnknownType, Offset: 18}
		return nil
	}
}

func parseOpen(msg []byte, rec *Record) *Peer {
	body := msg[HeaderLen:]
	if len(body) < 10 {
		rec.Error = &ParseError{Kind: ErrOpenTruncated, Offset: HeaderLen + len(body)}
		return nil
	}
	if body[0] != 4 {
		rec.Error = &ParseError{Kind: ErrVersionMismatch, Offset: HeaderLen}
		return nil
	}
	asn16 := uint16(body[1])<<8 | uint16(body[2])
	p := &Peer{
		Version: body[0],
		ASN:     asn16,
		ASN4:    uint32(asn16),
		ID:      netip.AddrFrom4([4]byte{body[5], body[6], body[7], body[8]}).String(),
	}
	// The 2-octet OPEN ASN is AS_TRANS when an AS4 capability is present.
	// Parse optional parameters only for boundary and AS4 identity.
	optLen := int(body[9])
	if len(body) < 10+optLen {
		rec.Error = &ParseError{Kind: ErrOpenOptionsTruncated, Offset: HeaderLen + len(body)}
		return nil
	}
	options := body[10 : 10+optLen]
	optionsBase := HeaderLen + 10
	for len(options) > 0 {
		if len(options) < 2 {
			rec.Error = &ParseError{Kind: ErrOpenParameterTruncated, Offset: optionsBase + (optLen - len(options))}
			return nil
		}
		parameterType := options[0]
		parameterLength := int(options[1])
		if len(options) < 2+parameterLength {
			rec.Error = &ParseError{Kind: ErrOpenParameterTruncated, Offset: optionsBase + (optLen - len(options))}
			return nil
		}
		parameterValue := options[2 : 2+parameterLength]
		if parameterType == 2 {
			caps := parameterValue
			capsBase := optionsBase + 2 + (optLen - len(options))
			for len(caps) > 0 {
				if len(caps) < 2 {
					rec.Error = &ParseError{Kind: ErrOpenParameterTruncated, Offset: capsBase + (parameterLength - len(caps))}
					return nil
				}
				capCode := caps[0]
				capLength := int(caps[1])
				if len(caps) < 2+capLength {
					rec.Error = &ParseError{Kind: ErrOpenParameterTruncated, Offset: capsBase + (parameterLength - len(caps))}
					return nil
				}
				if capCode == 65 && capLength == 4 {
					p.ASN4 = uint32(caps[2])<<24 | uint32(caps[3])<<16 | uint32(caps[4])<<8 | uint32(caps[5])
				}
				caps = caps[2+capLength:]
			}
		}
		options = options[2+parameterLength:]
	}
	rec.Peer = p
	return p
}

func parseUpdate(msg []byte, rec *Record) {
	body := msg[HeaderLen:]
	// Non-nil empty slices keep "empty set" distinct from "not an update".
	rec.Withdrawn = emptyStrings
	rec.NLRI = emptyStrings
	rec.AttrOrder = emptyAttrs

	if len(body) < 2 {
		rec.Error = &ParseError{Kind: ErrWithdrawnLenTruncated, Offset: HeaderLen + len(body)}
		return
	}
	wlen := u16(body[0:2])
	if 2+wlen > len(body) {
		rec.Error = &ParseError{Kind: ErrWithdrawnLenOverflow, Offset: HeaderLen}
		return
	}
	wbase := HeaderLen + 2
	rec.WithdrawnRange = &[2]int{wbase, wbase + wlen}
	var dups []Duplicate
	w, dw, perr := parsePrefixSection(body[2:2+wlen], wbase, "withdrawn")
	rec.Withdrawn = w
	dups = append(dups, dw...)
	if perr != nil {
		rec.Error = perr
		rec.Duplicates = dups
		return
	}

	apos := 2 + wlen
	if len(body)-apos < 2 {
		rec.Error = &ParseError{Kind: ErrAttrLenTruncated, Offset: HeaderLen + apos}
		rec.Duplicates = dups
		return
	}
	alen := u16(body[apos : apos+2])
	if apos+2+alen > len(body) {
		rec.Error = &ParseError{Kind: ErrAttrLenOverflow, Offset: HeaderLen + apos}
		rec.Duplicates = dups
		return
	}
	abase := HeaderLen + apos + 2
	rec.AttrsRange = &[2]int{abase, abase + alen}
	attrs, mps, mpDups, perr := parseAttrs(body[apos+2:apos+2+alen], abase)
	rec.AttrOrder = attrs
	rec.MPAttributes = mps
	dups = append(dups, mpDups...)
	if perr != nil {
		rec.Error = perr
		rec.Duplicates = dups
		return
	}

	nbase := abase + alen
	rec.NLRIRange = &[2]int{nbase, len(msg)}
	n, dn, perr := parsePrefixSection(body[apos+2+alen:], nbase, "nlri")
	rec.NLRI = n
	dups = append(dups, dn...)
	if perr != nil {
		rec.Error = perr
	}
	rec.Duplicates = dups
}

func classicPrefixInfos(texts []string, offsets []int, state, section string) []PrefixInfo {
	prefixes := make([]PrefixInfo, 0, len(texts))
	for i, text := range texts {
		offset := 0
		if i < len(offsets) {
			offset = offsets[i]
		}
		prefixes = append(prefixes, prefixInfo(text, "ipv4", state, section, offset, 0, -1))
	}
	return prefixes
}

// parseAttrs decodes the path-attribute section in wire order. Unknown
// optional attributes are skipped by their declared length (extended length
// honored), so they can never swallow the next attribute or message boundary.
// MP_REACH/MP_UNREACH values are decoded in the same order for attribution.
func parseAttrs(section []byte, base int) ([]AttrInfo, []MPInfo, []Duplicate, *ParseError) {
	out := emptyAttrs
	var mps []MPInfo
	var duplicates []Duplicate
	if len(section) > 0 {
		out = make([]AttrInfo, 0, 4)
	}
	pos := 0
	for pos < len(section) {
		if len(section)-pos < 3 {
			return out, mps, duplicates, &ParseError{Kind: ErrAttrHeaderTruncated, Offset: base + pos}
		}
		flags := section[pos]
		typ := section[pos+1]
		known := wellKnownAttrTypes[typ]
		if flags&0x0f != 0 || (known && flags&flagOptional != 0) || (!known && flags&flagOptional == 0) {
			return out, mps, duplicates, &ParseError{Kind: ErrAttrFlagsInvalid, Offset: base + pos}
		}
		hdr := 3
		var vlen int
		if flags&flagExtLen != 0 {
			if len(section)-pos < 4 {
				return out, mps, duplicates, &ParseError{Kind: ErrAttrHeaderTruncated, Offset: base + pos}
			}
			vlen = u16(section[pos+2 : pos+4])
			hdr = 4
		} else {
			vlen = int(section[pos+2])
		}
		if len(section)-pos-hdr < vlen {
			return out, mps, duplicates, &ParseError{Kind: ErrAttrValueTruncated, Offset: base + pos}
		}
		info := AttrInfo{
			Type:       typ,
			Flags:      flags,
			Known:      known,
			Range:      [2]int{base + pos, base + pos + hdr + vlen},
			ValueRange: [2]int{base + pos + hdr, base + pos + hdr + vlen},
		}
		out = append(out, info)
		if typ == 14 || typ == 15 {
			valueRelative := pos + hdr
			value := section[valueRelative : valueRelative+vlen]
			mp, _, mpDuplicates, mpErr := parseMPAttribute(
				value, base+valueRelative, info, len(out)-1,
			)
			if mpErr != nil {
				return out, mps, append(duplicates, mpDuplicates...), mpErr
			}
			if mps == nil {
				mps = make([]MPInfo, 0, 2)
			}
			mps = append(mps, mp)
			duplicates = append(duplicates, mpDuplicates...)
		}
		pos += hdr + vlen
	}
	return out, mps, duplicates, nil
}
