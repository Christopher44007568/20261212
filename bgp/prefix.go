package bgp

import "unsafe"

// prefixKey is the canonical form of one decoded IPv4 NLRI/withdrawn entry:
// address with host bits masked, plus prefix length.
type prefixKey struct {
	addr [4]byte
	plen uint8
}

// decU32 packs the decimal digits of 0-255 little-endian into a uint32 so
// formatting is a single 4-byte store; decLen holds the digit count.
var decU32 [256]uint32
var decLen [256]uint8

// plenMask[p] keeps exactly the leading p bits of a 4-byte address. It
// canonicalizes both host bits and bytes beyond the prefix length.
var plenMask [33][4]byte

func init() {
	for i := range decU32 {
		var b [3]byte
		n := 0
		v := i
		if v >= 100 {
			b[n] = '0' + byte(v/100)
			n++
			v %= 100
		}
		if v >= 10 || i >= 100 {
			b[n] = '0' + byte(v/10)
			n++
			v %= 10
		}
		b[n] = '0' + byte(v)
		n++
		decU32[i] = uint32(b[0]) | uint32(b[1])<<8 | uint32(b[2])<<16
		decLen[i] = uint8(n)
	}
	for p := 0; p <= 32; p++ {
		for i := 0; i < 4; i++ {
			switch bit := i * 8; {
			case bit+8 <= p:
				plenMask[p][i] = 0xff
			case bit < p:
				plenMask[p][i] = 0xff << (8 - (p - bit))
			}
		}
	}
}

// writeAt writes the canonical "a.b.c.d/plen" form at s[pos] and returns the
// number of bytes written. s must have 3 spare bytes past the written form.
func (k prefixKey) writeAt(s []byte, pos int) int {
	start := pos
	for i := 0; i < 4; i++ {
		v := k.addr[i]
		*(*uint32)(unsafe.Pointer(&s[pos])) = decU32[v]
		pos += int(decLen[v])
		if i < 3 {
			s[pos] = '.'
			pos++
		}
	}
	s[pos] = '/'
	pos++
	*(*uint32)(unsafe.Pointer(&s[pos])) = decU32[k.plen]
	pos += int(decLen[k.plen])
	return pos - start
}

// strLen returns the length of the canonical string form.
func (k prefixKey) strLen() int {
	return int(decLen[k.addr[0]]+decLen[k.addr[1]]+decLen[k.addr[2]]+decLen[k.addr[3]]+decLen[k.plen]) + 4
}

func (k prefixKey) String() string {
	// 18 bytes for the longest form plus 3 spare for the fixed-width
	// digit store in writeAt.
	var b [21]byte
	n := k.writeAt(b[:], 0)
	return string(b[:n])
}

// parsePrefixSection decodes every IPv4 prefix in a withdrawn or NLRI
// section. Duplicates within the section are reported but do not stop
// parsing; a malformed prefix does, and its offset is the first error
// position. The returned strings share one backing allocation per section.
func parsePrefixSection(section []byte, base int, name string) ([]string, []Duplicate, *ParseError) {
	return parseIPv4PrefixSection(section, base, name, nil)
}

func parsePrefixSectionDetailed(section []byte, base int, name string) ([]string, []int, []Duplicate, *ParseError) {
	var offsets []int
	texts, duplicates, err := parseIPv4PrefixSection(section, base, name, &offsets)
	return texts, offsets, duplicates, err
}

func parseIPv4PrefixSection(section []byte, base int, name string, offsetSink *[]int) ([]string, []Duplicate, *ParseError) {
	if len(section) == 0 {
		return emptyStrings, nil, nil
	}
	// Pass 1: validate, detect duplicates, measure the rendered size.
	var stk [64]prefixKey
	keys := stk[:0]
	var big map[prefixKey]struct{}
	var dups []Duplicate
	total := 0
	pos := 0
	for pos < len(section) {
		b := section[pos:]
		plen := b[0]
		if plen > 32 {
			return emptyStrings, dups, &ParseError{Kind: ErrPrefixLenInvalid, Offset: base + pos}
		}
		nbytes := (int(plen) + 7) / 8
		if len(b) < 1+nbytes {
			return emptyStrings, dups, &ParseError{Kind: ErrPrefixTruncated, Offset: base + pos}
		}
		k := prefixKey{plen: plen}
		if len(b) >= 5 {
			k.addr = *(*[4]byte)(unsafe.Pointer(&b[1]))
		} else {
			copy(k.addr[:], b[1:1+nbytes])
		}
		m := &plenMask[plen]
		k.addr[0] &= m[0]
		k.addr[1] &= m[1]
		k.addr[2] &= m[2]
		k.addr[3] &= m[3]
		dup := false
		if big != nil {
			_, dup = big[k]
			if !dup {
				big[k] = struct{}{}
			}
		} else {
			for _, prev := range keys {
				if prev == k {
					dup = true
					break
				}
			}
			if !dup && len(keys) >= 32 {
				big = make(map[prefixKey]struct{}, 64)
				for _, prev := range keys {
					big[prev] = struct{}{}
				}
				big[k] = struct{}{}
			}
		}
		if dup {
			dups = append(dups, Duplicate{Prefix: k.String(), Section: name, Offset: base + pos})
		}
		if offsetSink != nil {
			*offsetSink = append(*offsetSink, base+pos)
		}
		if len(keys) < cap(keys) {
			keys = keys[:len(keys)+1]
			keys[len(keys)-1] = k
		} else {
			spill := make([]prefixKey, len(keys)+1, 2*len(keys)+2)
			copy(spill, keys)
			spill[len(keys)] = k
			keys = spill
		}
		total += k.strLen()
		pos += 1 + nbytes
	}
	// Pass 2: render into one backing string, with 3 spare bytes for the
	// fixed-width digit stores in writeAt.
	s := make([]byte, total+3)[:total]
	out := make([]string, len(keys))
	pos = 0
	for i, k := range keys {
		start := pos
		pos += k.writeAt(s, pos)
		out[i] = unsafe.String(&s[start], pos-start)
	}
	return out, dups, nil
}
