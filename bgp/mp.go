package bgp

import (
	"encoding/binary"
	"net/netip"
)

type prefix6Key struct {
	addr [16]byte
	bits uint8
}

func maskIPv6(addr [16]byte, bits int) [16]byte {
	for i := range addr {
		start := i * 8
		switch {
		case start+8 <= bits:
		case start < bits:
			addr[i] &= 0xff << (8 - (bits - start))
		default:
			addr[i] = 0
		}
	}
	return addr
}

// parseIPv6PrefixSection decodes a sequence of IPv6 prefixes using the same
// length-byte-plus-minimal-address-bytes wire encoding as BGP NLRI.
func parseIPv6PrefixSection(section []byte, base int, sectionName string) ([]string, []int, []Duplicate, *ParseError) {
	if len(section) == 0 {
		return emptyStrings, nil, nil, nil
	}
	texts := make([]string, 0, 4)
	offsets := make([]int, 0, 4)
	duplicates := make([]Duplicate, 0)
	seen := make(map[prefix6Key]struct{}, 16)
	pos := 0
	for pos < len(section) {
		prefixBits := section[pos]
		if prefixBits > 128 {
			return emptyStrings, nil, duplicates, &ParseError{Kind: ErrPrefixLenInvalid, Offset: base + pos}
		}
		addressBytes := (int(prefixBits) + 7) / 8
		if len(section)-pos < 1+addressBytes {
			return emptyStrings, nil, duplicates, &ParseError{Kind: ErrPrefixTruncated, Offset: base + pos}
		}
		var address [16]byte
		copy(address[:], section[pos+1:pos+1+addressBytes])
		address = maskIPv6(address, int(prefixBits))
		prefix := netip.PrefixFrom(netip.AddrFrom16(address), int(prefixBits)).Masked()
		key := prefix6Key{addr: address, bits: prefixBits}
		if _, exists := seen[key]; exists {
			duplicates = append(duplicates, Duplicate{
				Prefix:  prefix.String(),
				Section: sectionName,
				Offset:  base + pos,
			})
		} else {
			seen[key] = struct{}{}
		}
		texts = append(texts, prefix.String())
		offsets = append(offsets, base+pos)
		pos += 1 + addressBytes
	}
	return texts, offsets, duplicates, nil
}

func familyName(afi uint16) (string, bool) {
	switch afi {
	case 1:
		return "ipv4", true
	case 2:
		return "ipv6", true
	default:
		return "unknown", false
	}
}

func prefixInfo(text, family, state, section string, offset, attrType, attrIndex int) PrefixInfo {
	return PrefixInfo{
		Family:    family,
		State:     state,
		Section:   section,
		Prefix:    text,
		Offset:    offset,
		AttrType:  uint8(attrType),
		AttrIndex: attrIndex,
	}
}

var _ = binary.BigEndian

func formatNextHop(afi uint16, nextHop []byte) string {
	if afi == 1 && len(nextHop) == 4 {
		var address [4]byte
		copy(address[:], nextHop)
		return netip.AddrFrom4(address).String()
	}
	if afi == 2 && len(nextHop) >= 16 {
		var address [16]byte
		copy(address[:], nextHop[:16])
		return netip.AddrFrom16(address).String()
	}
	return ""
}

// parseMPAttribute decodes one RFC 4760 attribute value. Offsets are
// message-relative and point at the start of the offending nested field.
func parseMPAttribute(value []byte, valueBase int, attr AttrInfo, attrIndex int) (MPInfo, []PrefixInfo, []Duplicate, *ParseError) {
	mp := MPInfo{
		AttrIndex:  attrIndex,
		Type:       attr.Type,
		Flags:      attr.Flags,
		Range:      attr.Range,
		ValueRange: attr.ValueRange,
		Family:     "unknown",
	}
	if len(value) < 3 {
		return mp, nil, nil, &ParseError{Kind: ErrMPTruncated, Offset: valueBase}
	}
	afi := binary.BigEndian.Uint16(value[0:2])
	safi := value[2]
	mp.AFI = afi
	mp.SAFI = safi
	family, supported := familyName(afi)
	mp.Family = family
	if !supported {
		return mp, nil, nil, &ParseError{Kind: ErrMPFamilyUnsupported, Offset: valueBase}
	}

	var texts []string
	var offsets []int
	var duplicates []Duplicate
	var err *ParseError
	if attr.Type == 15 {
		sectionBase := valueBase + 3
		if afi == 1 {
			texts, offsets, duplicates, err = parsePrefixSectionDetailed(value[3:], sectionBase, "mp_unreach")
		} else {
			texts, offsets, duplicates, err = parseIPv6PrefixSection(value[3:], sectionBase, "mp_unreach")
		}
		if err != nil {
			return mp, nil, duplicates, err
		}
		prefixes := make([]PrefixInfo, 0, len(texts))
		for i, text := range texts {
			offset := 0
			if i < len(offsets) {
				offset = offsets[i]
			}
			prefixes = append(prefixes, prefixInfo(text, family, "withdrawn", "mp_unreach", offset, int(attr.Type), attrIndex))
		}
		mp.Withdrawn = prefixes
		return mp, prefixes, duplicates, nil
	}

	if len(value) < 4 {
		return mp, nil, nil, &ParseError{Kind: ErrMPTruncated, Offset: valueBase}
	}
	nextHopLength := int(value[3])
	if len(value) < 4+nextHopLength+1 {
		return mp, nil, nil, &ParseError{Kind: ErrMPTruncated, Offset: valueBase + 3}
	}
	mp.NextHop = formatNextHop(afi, value[4:4+nextHopLength])
	nlriRelative := 5 + nextHopLength
	nlriBase := valueBase + nlriRelative
	section := value[nlriRelative:]
	if afi == 1 {
		texts, offsets, duplicates, err = parsePrefixSectionDetailed(section, nlriBase, "mp_reach")
	} else {
		texts, offsets, duplicates, err = parseIPv6PrefixSection(section, nlriBase, "mp_reach")
	}
	if err != nil {
		return mp, nil, duplicates, err
	}
	prefixes := make([]PrefixInfo, 0, len(texts))
	for i, text := range texts {
		offset := 0
		if i < len(offsets) {
			offset = offsets[i]
		}
		prefixes = append(prefixes, prefixInfo(text, family, "reachable", "mp_reach", offset, int(attr.Type), attrIndex))
	}
	mp.Reach = prefixes
	return mp, prefixes, duplicates, nil
}
