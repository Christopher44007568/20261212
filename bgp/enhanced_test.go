package bgp_test

import (
	"net/netip"
	"reflect"
	"testing"

	"bgpstream/bgp"
)

func TestOpenUsesRFC4271IdentifierAndOptionOffsets(t *testing.T) {
	msg := bgp.BuildOpen(4, 65001, [4]byte{192, 0, 2, 1})
	if len(msg) != 29 {
		t.Fatalf("OPEN length = %d, want 29", len(msg))
	}
	if got := [4]byte{msg[24], msg[25], msg[26], msg[27]}; got != [4]byte{192, 0, 2, 1} {
		t.Fatalf("BGP identifier wire bytes = %v", got)
	}
	if msg[28] != 0 {
		t.Fatalf("optional parameter length = %d, want 0", msg[28])
	}
	rec, peer := bgp.ParseMessage(msg, nil, 0, 0)
	mustNoError(t, rec)
	if peer == nil || peer.ID != "192.0.2.1" || peer.ASN != 65001 || peer.ASN4 != 65001 {
		t.Fatalf("peer = %+v", peer)
	}

	// OPEN with one capabilities parameter carrying RFC 6793 AS4.
	body := []byte{
		4, 0xfd, 0xe9, 0, 180,
		192, 0, 2, 1,
		8,    // optional parameters length
		2, 6, // parameter type=capabilities, length=6
		65, 4, // AS4 capability code and length
		0xff, 0xff, 0xff, 0xff,
	}
	as4Msg := bgp.RawMessage(1, body)
	rec, peer = bgp.ParseMessage(as4Msg, nil, 1, 0)
	mustNoError(t, rec)
	if peer == nil || peer.ASN != 65001 || peer.ASN4 != 4294967295 {
		t.Fatalf("AS4 peer = %+v", peer)
	}

	truncated := bgp.RawMessage(1, []byte{4, 0xfd, 0xe9, 0, 180, 192, 0, 2, 1, 4})
	rec, peer = bgp.ParseMessage(truncated, nil, 2, 0)
	if rec.Error == nil || rec.Error.Kind != bgp.ErrOpenOptionsTruncated || rec.Error.Offset != 29 {
		t.Fatalf("truncated OPEN options error = %+v", rec.Error)
	}
	if peer != nil {
		t.Fatal("truncated OPEN must not establish peer")
	}
}

func TestDefinedOptionalAttributesUseCorrectFlags(t *testing.T) {
	msg := bgp.BuildUpdate(nil, nil,
		bgp.AttrSpec{Flags: bgp.FlagOptional, Type: 4, Value: []byte{0, 0, 0, 100}},
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 6},
		bgp.AttrSpec{Flags: bgp.FlagOptionalTransitive, Type: 7, Value: []byte{0, 65, 192, 0, 2, 1}},
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}},
	)
	rec := parseOne(t, msg)
	mustNoError(t, rec)
	types := []uint8{4, 6, 7, 1}
	for i, want := range types {
		if rec.AttrOrder[i].Type != want {
			t.Fatalf("attr %d type = %d, want %d; order=%+v", i, rec.AttrOrder[i].Type, want, rec.AttrOrder)
		}
	}
	if rec.AttrOrder[0].Known {
		t.Fatal("MED (type 4) is optional, not a well-known attribute")
	}
	if !rec.AttrOrder[1].Known || !rec.AttrOrder[3].Known {
		t.Fatalf("ATOMIC_AGGREGATE and ORIGIN must be known: %+v", rec.AttrOrder)
	}
	if rec.AttrOrder[2].Known {
		t.Fatal("AGGREGATOR (type 7) is optional transitive")
	}
}

func TestDefaultRoutePrefixIsNotEmptySection(t *testing.T) {
	msg := bgp.BuildUpdate(
		[]string{"0.0.0.0/0"},
		[]string{"0.0.0.0/0"},
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}},
	)
	rec := parseOne(t, msg)
	mustNoError(t, rec)
	if len(rec.Withdrawn) != 1 || rec.Withdrawn[0] != "0.0.0.0/0" {
		t.Fatalf("withdrawn default route = %v", rec.Withdrawn)
	}
	if len(rec.NLRI) != 1 || rec.NLRI[0] != "0.0.0.0/0" {
		t.Fatalf("reachable default route = %v", rec.NLRI)
	}
	if *rec.WithdrawnRange != [2]int{21, 22} {
		t.Fatalf("default withdrawn range = %v", *rec.WithdrawnRange)
	}
	if got := netip.MustParsePrefix("0.0.0.0/0").String(); got != "0.0.0.0/0" {
		t.Fatal(got)
	}
}

func ipv6PrefixWire(prefix string) []byte {
	p := netip.MustParsePrefix(prefix).Masked()
	a := p.Addr().As16()
	n := (p.Bits() + 7) / 8
	out := []byte{byte(p.Bits())}
	return append(out, a[:n]...)
}

func TestMPReachIPv6AttributionAndRanges(t *testing.T) {
	nextHop := netip.MustParseAddr("2001:db8::1").As16()
	value := []byte{0x00, 0x02, 0x01, 16}
	value = append(value, nextHop[:]...)
	value = append(value, 0) // reserved
	value = append(value, ipv6PrefixWire("2001:db8::/32")...)
	value = append(value, ipv6PrefixWire("2001:db8:1::/64")...)

	msg := bgp.BuildUpdate(nil, nil,
		bgp.AttrSpec{Flags: 0x80, Type: 14, Value: value},
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}},
	)
	rec := parseOne(t, msg)
	mustNoError(t, rec)
	if len(rec.MPAttributes) != 1 {
		t.Fatalf("MP attributes = %+v", rec.MPAttributes)
	}
	mp := rec.MPAttributes[0]
	if mp.AFI != 2 || mp.SAFI != 1 || mp.Family != "ipv6" || mp.NextHop != "2001:db8::1" {
		t.Fatalf("MP header = %+v", mp)
	}
	wantPrefixes := []string{"2001:db8::/32", "2001:db8:1::/64"}
	if len(mp.Reach) != len(wantPrefixes) {
		t.Fatalf("MP reach = %+v", mp.Reach)
	}
	for i, want := range wantPrefixes {
		if mp.Reach[i].Prefix != want || mp.Reach[i].Family != "ipv6" || mp.Reach[i].State != "reachable" {
			t.Fatalf("MP prefix %d = %+v", i, mp.Reach[i])
		}
		if msg[mp.Reach[i].Offset] != byte(netip.MustParsePrefix(want).Bits()) {
			t.Fatalf("MP offset %d does not point at prefix length", mp.Reach[i].Offset)
		}
	}
	if rec.AttrOrder[0].Type != 14 || rec.AttrOrder[1].Type != 1 {
		t.Fatalf("attribute order lost: %+v", rec.AttrOrder)
	}

	stream := append(msg, bgp.BuildKeepalive()...)
	conn := bgp.NewConn()
	records := conn.Feed(stream)
	if len(records) != 2 || records[1].Type != "keepalive" || records[1].StreamOffset != uint64(len(msg)) {
		t.Fatalf("MP attribute changed boundary: %+v", records)
	}
}

func TestMPUnreachIPv6AndMalformedMPError(t *testing.T) {
	value := append([]byte{0x00, 0x02, 0x01}, ipv6PrefixWire("2001:db8::/32")...)
	msg := bgp.BuildUpdate(nil, nil,
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}},
		bgp.AttrSpec{Flags: 0x80, Type: 15, Value: value},
	)
	rec := parseOne(t, msg)
	mustNoError(t, rec)
	if len(rec.MPAttributes) != 1 || len(rec.MPAttributes[0].Withdrawn) != 1 {
		t.Fatalf("MP unreach = %+v", rec.MPAttributes)
	}
	if got := rec.MPAttributes[0].Withdrawn[0].Prefix; got != "2001:db8::/32" {
		t.Fatalf("MP withdrawn prefix = %q", got)
	}

	bad := bgp.BuildUpdate(nil, nil,
		bgp.AttrSpec{Flags: 0x80, Type: 14, Value: []byte{0, 2, 1, 16, 1, 2, 3}},
	)
	rec = parseOne(t, bad)
	if rec.Error == nil || rec.Error.Kind != bgp.ErrMPTruncated {
		t.Fatalf("malformed MP error = %+v", rec.Error)
	}
}

func TestIndependentConnectionsDoNotSharePeerOrPrefixState(t *testing.T) {
	openA := bgp.BuildOpen(4, 65001, [4]byte{192, 0, 2, 1})
	updateA := bgp.BuildUpdate(
		[]string{"10.0.0.0/8"}, nil,
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}},
	)
	openB := bgp.BuildOpen(4, 65002, [4]byte{198, 51, 100, 1})
	updateB := bgp.BuildUpdate(
		nil, []string{"10.0.0.0/8"},
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}},
	)

	connA := bgp.NewConn()
	connB := bgp.NewConn()
	recsA1 := connA.Feed(append(append([]byte{}, openA...), updateA...))
	recsB1 := connB.Feed(append(append([]byte{}, openB...), updateB...))
	if len(recsA1) != 2 || len(recsB1) != 2 {
		t.Fatalf("records A=%d B=%d", len(recsA1), len(recsB1))
	}
	if recsA1[1].Peer == nil || recsA1[1].Peer.ASN != 65001 || recsA1[1].Withdrawn[0] != "10.0.0.0/8" {
		t.Fatalf("A cross-session state leaked: %+v", recsA1[1])
	}
	if recsB1[1].Peer == nil || recsB1[1].Peer.ASN != 65002 || recsB1[1].NLRI[0] != "10.0.0.0/8" {
		t.Fatalf("B cross-session state leaked: %+v", recsB1[1])
	}

	connA.Reset()
	connB.Reset()
	recsA2 := connA.Feed(updateB)
	recsB2 := connB.Feed(updateA)
	if len(recsA2) != 1 || recsA2[0].Peer != nil || len(recsA2[0].NLRI) != 1 {
		t.Fatalf("reset A must be independent and peerless: %+v", recsA2)
	}
	if len(recsB2) != 1 || recsB2[0].Peer != nil || len(recsB2[0].Withdrawn) != 1 {
		t.Fatalf("reset B must be independent and peerless: %+v", recsB2)
	}
}

func TestEveryTruncationPointWaitsForCompleteMessage(t *testing.T) {
	msg := bgp.BuildUpdate(
		[]string{"203.0.113.0/24"},
		[]string{"198.51.100.0/25", "192.0.2.0/24"},
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}},
		bgp.AttrSpec{Flags: bgp.FlagOptionalTransExtLen, Type: 200, Value: make([]byte, 80)},
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 3, Value: []byte{192, 0, 2, 1}},
	)
	for cut := 1; cut < len(msg); cut++ {
		conn := bgp.NewConn()
		if records := conn.Feed(msg[:cut]); len(records) != 0 {
			t.Fatalf("cut %d emitted %d records before full message", cut, len(records))
		}
		finished := conn.Finish()
		if len(finished) != 1 {
			t.Fatalf("cut %d finish records = %d", cut, len(finished))
		}
		err := finished[0].Error
		if err == nil || err.Kind != bgp.ErrTruncatedMessage || err.Offset != cut {
			t.Fatalf("cut %d finish error = %+v", cut, err)
		}
	}
}

func TestChunkedStreamMatchesCompleteReferenceForRichCorpus(t *testing.T) {
	mpReachValue := []byte{0, 2, 1, 16}
	nh := netip.MustParseAddr("2001:db8::1").As16()
	mpReachValue = append(mpReachValue, nh[:]...)
	mpReachValue = append(mpReachValue, 0)
	mpReachValue = append(mpReachValue, ipv6PrefixWire("2001:db8::/32")...)
	mpUnreachValue := append([]byte{0, 2, 1}, ipv6PrefixWire("2001:db8:1::/64")...)
	unknownExtended := make([]byte, 250)
	for i := range unknownExtended {
		unknownExtended[i] = byte(i)
	}

	messages := [][]byte{
		bgp.BuildOpen(4, 65001, [4]byte{192, 0, 2, 1}),
		bgp.BuildUpdate(
			[]string{"10.0.0.0/8", "10.0.0.0/8", "0.0.0.0/0"},
			[]string{"198.51.100.0/24", "198.51.100.0/24"},
			bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}},
			bgp.AttrSpec{Flags: bgp.FlagOptional, Type: 4, Value: []byte{0, 0, 0, 10}},
			bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 6},
			bgp.AttrSpec{Flags: bgp.FlagOptionalTransitive, Type: 7, Value: []byte{0, 65, 192, 0, 2, 1}},
			bgp.AttrSpec{Flags: bgp.FlagOptionalTransExtLen, Type: 200, Value: unknownExtended},
		),
		bgp.BuildUpdate(nil, nil,
			bgp.AttrSpec{Flags: 0x80, Type: 14, Value: mpReachValue},
			bgp.AttrSpec{Flags: 0x80, Type: 15, Value: mpUnreachValue},
		),
		bgp.BuildKeepalive(),
		bgp.BuildNotification(3, 1),
		bgp.BuildUpdate(nil, nil),
	}
	want := referenceRecords(messages)
	var stream []byte
	for _, message := range messages {
		stream = append(stream, message...)
	}

	for chunkSize := 1; chunkSize <= 64; chunkSize++ {
		conn := bgp.NewConn()
		var got []bgp.Record
		for offset := 0; offset < len(stream); offset += chunkSize {
			end := offset + chunkSize
			if end > len(stream) {
				end = len(stream)
			}
			got = append(got, conn.Feed(stream[offset:end])...)
		}
		got = append(got, conn.Finish()...)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("chunk size %d does not match complete-message reference", chunkSize)
		}
	}
}
