package bgp

import (
	"math/rand"
	"net/netip"
)

// EncodePrefix encodes "a.b.c.d/plen" into wire form (length byte + minimal
// address bytes, host bits masked).
func EncodePrefix(p string) []byte {
	pfx, err := netip.ParsePrefix(p)
	if err != nil {
		panic(err)
	}
	pfx = pfx.Masked()
	a := pfx.Addr().As4()
	n := (pfx.Bits() + 7) / 8
	out := make([]byte, 1+n)
	out[0] = byte(pfx.Bits())
	copy(out[1:], a[:n])
	return out
}

// AttrSpec describes one path attribute for BuildUpdate.
type AttrSpec struct {
	Flags uint8
	Type  uint8
	Value []byte
}

// Well-known attribute flags commonly used in tests and synthesis.
const (
	FlagWellKnown           = 0x40
	FlagOptional            = 0x80
	FlagOptionalTransitive  = 0xc0
	FlagExtendedLength      = 0x10
	FlagOptionalExtLen      = 0x90
	FlagOptionalTransExtLen = 0xd0
)

func attrBytes(a AttrSpec) []byte {
	if a.Flags&flagExtLen != 0 {
		out := make([]byte, 4+len(a.Value))
		out[0], out[1] = a.Flags, a.Type
		out[2] = byte(len(a.Value) >> 8)
		out[3] = byte(len(a.Value))
		copy(out[4:], a.Value)
		return out
	}
	out := make([]byte, 3+len(a.Value))
	out[0], out[1], out[2] = a.Flags, a.Type, byte(len(a.Value))
	copy(out[3:], a.Value)
	return out
}

// RawMessage frames body with a BGP header of the given type.
func RawMessage(typ byte, body []byte) []byte {
	out := make([]byte, HeaderLen+len(body))
	for i := 0; i < 16; i++ {
		out[i] = 0xff
	}
	l := HeaderLen + len(body)
	out[16], out[17] = byte(l>>8), byte(l)
	out[18] = typ
	copy(out[HeaderLen:], body)
	return out
}

// BuildUpdate builds a well-formed UPDATE message.
func BuildUpdate(withdrawn, nlri []string, attrs ...AttrSpec) []byte {
	body := []byte{0, 0}
	wlen := 0
	for _, p := range withdrawn {
		e := EncodePrefix(p)
		body = append(body, e...)
		wlen += len(e)
	}
	body[0], body[1] = byte(wlen>>8), byte(wlen)
	alenPos := len(body)
	body = append(body, 0, 0)
	alen := 0
	for _, a := range attrs {
		e := attrBytes(a)
		body = append(body, e...)
		alen += len(e)
	}
	body[alenPos], body[alenPos+1] = byte(alen>>8), byte(alen)
	for _, p := range nlri {
		body = append(body, EncodePrefix(p)...)
	}
	return RawMessage(msgUpdate, body)
}

// BuildOpen builds an OPEN message with a 180 s hold time and no optional
// parameters.
func BuildOpen(version byte, asn uint16, id [4]byte) []byte {
	body := make([]byte, 10)
	body[0] = version
	body[1], body[2] = byte(asn>>8), byte(asn)
	body[3], body[4] = 0, 180
	copy(body[5:9], id[:])
	body[9] = 0
	return RawMessage(msgOpen, body)
}

// BuildKeepalive builds a KEEPALIVE message.
func BuildKeepalive() []byte { return RawMessage(msgKeepalive, nil) }

// BuildNotification builds a NOTIFICATION message.
func BuildNotification(code, sub byte) []byte {
	return RawMessage(msgNotification, []byte{code, sub})
}

// SynthStream returns a deterministic random stream of well-formed BGP
// messages (one OPEN followed by UPDATEs) of at least targetBytes. UPDATEs
// exercise withdrawn routes, unknown optional attributes and extended-length
// values.
func SynthStream(rng *rand.Rand, targetBytes int) []byte {
	out := BuildOpen(4, 65001, [4]byte{192, 0, 2, 1})
	for len(out) < targetBytes {
		out = append(out, synthUpdate(rng)...)
	}
	return out
}

func synthUpdate(rng *rand.Rand) []byte {
	nlri := make([]string, 1+rng.Intn(8))
	for i := range nlri {
		nlri[i] = randPrefix(rng)
	}
	var withdrawn []string
	if rng.Intn(2) == 0 {
		withdrawn = make([]string, rng.Intn(4))
		for i := range withdrawn {
			withdrawn[i] = randPrefix(rng)
		}
	}
	attrs := []AttrSpec{
		{Flags: FlagWellKnown, Type: 1, Value: []byte{byte(rng.Intn(3))}},
		{Flags: FlagWellKnown, Type: 2, Value: []byte{2, 1, 0x64, 0x5b}}, // AS_SEQUENCE: 25707
		{Flags: FlagWellKnown, Type: 3, Value: []byte{203, 0, 113, 1}},
	}
	if rng.Intn(3) == 0 {
		v := make([]byte, 1+rng.Intn(200))
		rng.Read(v)
		attrs = append(attrs, AttrSpec{Flags: FlagOptionalTransExtLen, Type: 200, Value: v})
	}
	return BuildUpdate(withdrawn, nlri, attrs...)
}

func randPrefix(rng *rand.Rand) string {
	bits := 8 + rng.Intn(25)
	a := [4]byte{byte(1 + rng.Intn(223)), byte(rng.Intn(256)), byte(rng.Intn(256)), byte(rng.Intn(256))}
	return netip.PrefixFrom(netip.AddrFrom4(a), bits).Masked().String()
}
