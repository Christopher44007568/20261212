package bgp_test

import (
	"reflect"
	"testing"

	"bgpstream/bgp"
)

func parseOne(t *testing.T, msg []byte) bgp.Record {
	t.Helper()
	rec, _ := bgp.ParseMessage(msg, nil, 0, 0)
	return rec
}

func mustNoError(t *testing.T, rec bgp.Record) {
	t.Helper()
	if rec.Error != nil {
		t.Fatalf("unexpected error %+v", rec.Error)
	}
}

func TestBasicUpdateRangesAndOrder(t *testing.T) {
	msg := bgp.BuildUpdate(
		[]string{"203.0.113.0/24"},
		[]string{"198.51.100.0/25"},
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}},
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 3, Value: []byte{192, 0, 2, 1}},
	)
	rec := parseOne(t, msg)
	mustNoError(t, rec)

	// Layout: 19 header | 2 wlen | 4 withdrawn | 2 alen | 4+7 attrs | 5 nlri = 43
	if rec.Length != 43 {
		t.Fatalf("length = %d, want 43", rec.Length)
	}
	if got, want := *rec.WithdrawnRange, [2]int{21, 25}; got != want {
		t.Fatalf("withdrawn range = %v, want %v", got, want)
	}
	if got, want := *rec.AttrsRange, [2]int{27, 38}; got != want {
		t.Fatalf("attrs range = %v, want %v", got, want)
	}
	if got, want := *rec.NLRIRange, [2]int{38, 43}; got != want {
		t.Fatalf("nlri range = %v, want %v", got, want)
	}
	if !reflect.DeepEqual(rec.Withdrawn, []string{"203.0.113.0/24"}) {
		t.Fatalf("withdrawn = %v", rec.Withdrawn)
	}
	if !reflect.DeepEqual(rec.NLRI, []string{"198.51.100.0/25"}) {
		t.Fatalf("nlri = %v", rec.NLRI)
	}
	var types []uint8
	for _, a := range rec.AttrOrder {
		types = append(types, a.Type)
	}
	if !reflect.DeepEqual(types, []uint8{1, 3}) {
		t.Fatalf("attr order = %v, want [1 3]", types)
	}
	if got, want := rec.AttrOrder[0].Range, [2]int{27, 31}; got != want {
		t.Fatalf("attr0 range = %v, want %v", got, want)
	}
	if got, want := rec.AttrOrder[1].ValueRange, [2]int{34, 38}; got != want {
		t.Fatalf("attr1 value range = %v, want %v", got, want)
	}
}

func TestUnknownExtendedLengthAttrKeepsBoundaries(t *testing.T) {
	unknown := make([]byte, 300)
	for i := range unknown {
		unknown[i] = byte(i)
	}
	msg := bgp.BuildUpdate(
		nil,
		[]string{"203.0.113.0/24"},
		bgp.AttrSpec{Flags: bgp.FlagOptionalTransExtLen, Type: 200, Value: unknown},
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{2}},
		bgp.AttrSpec{Flags: bgp.FlagOptional, Type: 255, Value: []byte{1, 2, 3}},
	)
	rec := parseOne(t, msg)
	mustNoError(t, rec)

	var types []uint8
	for _, a := range rec.AttrOrder {
		types = append(types, a.Type)
	}
	if !reflect.DeepEqual(types, []uint8{200, 1, 255}) {
		t.Fatalf("attr order = %v, want [200 1 255]", types)
	}
	// The unknown attribute must be skipped by its declared extended length:
	// 4-byte header + 300 value, then ORIGIN at the exact next offset.
	if got, want := rec.AttrOrder[0].Range, [2]int{23, 327}; got != want {
		t.Fatalf("unknown attr range = %v, want %v", got, want)
	}
	if got, want := rec.AttrOrder[1].Range, [2]int{327, 331}; got != want {
		t.Fatalf("origin attr range = %v, want %v", got, want)
	}
	if rec.AttrOrder[0].Known {
		t.Fatal("type 200 must be reported as unknown")
	}
	if !rec.AttrOrder[1].Known {
		t.Fatal("ORIGIN must be reported as known")
	}
	if !reflect.DeepEqual(rec.NLRI, []string{"203.0.113.0/24"}) {
		t.Fatalf("nlri = %v", rec.NLRI)
	}

	// The next message in the stream starts exactly at the declared length.
	conn := bgp.NewConn()
	recs := conn.Feed(append(msg, bgp.BuildKeepalive()...))
	if len(recs) != 2 || recs[1].Type != "keepalive" || recs[1].StreamOffset != uint64(len(msg)) {
		t.Fatalf("boundary after unknown attr lost: %+v", recs)
	}
}

func TestWithdrawnNeverReportedAsReachable(t *testing.T) {
	msg := bgp.BuildUpdate([]string{"203.0.113.0/24", "198.51.100.0/24"}, nil,
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}})
	rec := parseOne(t, msg)
	mustNoError(t, rec)
	if !reflect.DeepEqual(rec.Withdrawn, []string{"203.0.113.0/24", "198.51.100.0/24"}) {
		t.Fatalf("withdrawn = %v", rec.Withdrawn)
	}
	if len(rec.NLRI) != 0 {
		t.Fatalf("withdrawn prefixes leaked into nlri: %v", rec.NLRI)
	}
}

func TestEmptyPrefixSetsAreDistinctStates(t *testing.T) {
	empty := parseOne(t, bgp.BuildUpdate(nil, nil))
	mustNoError(t, empty)
	if empty.Withdrawn == nil || empty.NLRI == nil || empty.AttrOrder == nil {
		t.Fatal("empty update must carry non-nil empty sets")
	}
	if len(empty.Withdrawn) != 0 || len(empty.NLRI) != 0 || len(empty.AttrOrder) != 0 {
		t.Fatalf("empty update not empty: %+v", empty)
	}
	if got, want := *empty.NLRIRange, [2]int{23, 23}; got != want {
		t.Fatalf("empty nlri range = %v, want %v", got, want)
	}

	withdrawnOnly := parseOne(t, bgp.BuildUpdate([]string{"10.0.0.0/8"}, nil))
	if len(withdrawnOnly.Withdrawn) != 1 || len(withdrawnOnly.NLRI) != 0 {
		t.Fatalf("withdrawn-only update misclassified: %+v", withdrawnOnly)
	}
	if reflect.DeepEqual(empty.Withdrawn, withdrawnOnly.Withdrawn) {
		t.Fatal("empty withdrawn set conflated with non-empty withdrawn set")
	}
}

func TestDuplicatePrefixesReported(t *testing.T) {
	msg := bgp.BuildUpdate(nil,
		[]string{"10.0.0.0/8", "192.0.2.0/24", "10.0.0.0/8"},
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}})
	rec := parseOne(t, msg)
	mustNoError(t, rec)
	if len(rec.NLRI) != 3 {
		t.Fatalf("nlri = %v", rec.NLRI)
	}
	if len(rec.Duplicates) != 1 {
		t.Fatalf("duplicates = %v", rec.Duplicates)
	}
	d := rec.Duplicates[0]
	if d.Prefix != "10.0.0.0/8" || d.Section != "nlri" {
		t.Fatalf("duplicate = %+v", d)
	}
	// The repeated /8 is the third NLRI entry: 27 (NLRI start) + 2 + 4.
	if d.Offset != 33 {
		t.Fatalf("duplicate offset = %d, want 33", d.Offset)
	}

	// Same prefix in withdrawn and NLRI is not a duplicate: separate scopes.
	cross := parseOne(t, bgp.BuildUpdate([]string{"10.0.0.0/8"}, []string{"10.0.0.0/8"},
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}}))
	mustNoError(t, cross)
	if len(cross.Duplicates) != 0 {
		t.Fatalf("cross-section duplicate false positive: %v", cross.Duplicates)
	}
}

func TestTruncatedAttrValueErrorOffset(t *testing.T) {
	// UPDATE, no withdrawn, attr section of 5 bytes, single attribute whose
	// declared value length (10) overruns the section.
	body := []byte{0, 0, 0, 5, 0x40, 1, 10, 0xaa, 0xbb}
	rec := parseOne(t, bgp.RawMessage(2, body))
	if rec.Error == nil || rec.Error.Kind != bgp.ErrAttrValueTruncated {
		t.Fatalf("error = %+v", rec.Error)
	}
	if rec.Error.Offset != 23 {
		t.Fatalf("error offset = %d, want 23", rec.Error.Offset)
	}
	// Nothing past the error may take effect.
	if len(rec.NLRI) != 0 || len(rec.AttrOrder) != 0 {
		t.Fatalf("partial attribute took effect: %+v", rec)
	}
}

func TestTruncatedPrefixErrorOffset(t *testing.T) {
	// NLRI claims /25 (4 address bytes) but only 2 remain in the message.
	body := []byte{0, 0, 0, 0, 25, 203, 0}
	rec := parseOne(t, bgp.RawMessage(2, body))
	if rec.Error == nil || rec.Error.Kind != bgp.ErrPrefixTruncated {
		t.Fatalf("error = %+v", rec.Error)
	}
	if rec.Error.Offset != 23 {
		t.Fatalf("error offset = %d, want 23", rec.Error.Offset)
	}
}

func TestInvalidPrefixLength(t *testing.T) {
	body := []byte{0, 0, 0, 0, 33, 203, 0, 113, 0, 0}
	rec := parseOne(t, bgp.RawMessage(2, body))
	if rec.Error == nil || rec.Error.Kind != bgp.ErrPrefixLenInvalid || rec.Error.Offset != 23 {
		t.Fatalf("error = %+v", rec.Error)
	}
}

func TestAttrFlagsValidation(t *testing.T) {
	// Well-known attribute with the optional bit set.
	body := []byte{0, 0, 0, 4, 0xc0, 1, 1, 0}
	rec := parseOne(t, bgp.RawMessage(2, body))
	if rec.Error == nil || rec.Error.Kind != bgp.ErrAttrFlagsInvalid || rec.Error.Offset != 23 {
		t.Fatalf("error = %+v", rec.Error)
	}
	// Unknown type without the optional bit (unrecognized well-known).
	body = []byte{0, 0, 0, 4, 0x40, 99, 1, 0}
	rec = parseOne(t, bgp.RawMessage(2, body))
	if rec.Error == nil || rec.Error.Kind != bgp.ErrAttrFlagsInvalid {
		t.Fatalf("error = %+v", rec.Error)
	}
}

func TestBadMarkerOffset(t *testing.T) {
	msg := bgp.BuildKeepalive()
	msg[3] = 0x00
	rec := parseOne(t, msg)
	if rec.Error == nil || rec.Error.Kind != bgp.ErrBadMarker || rec.Error.Offset != 3 {
		t.Fatalf("error = %+v", rec.Error)
	}
}

func TestOpenVersionMismatch(t *testing.T) {
	rec, est := bgp.ParseMessage(bgp.BuildOpen(5, 65001, [4]byte{192, 0, 2, 1}), nil, 0, 0)
	if rec.Error == nil || rec.Error.Kind != bgp.ErrVersionMismatch || rec.Error.Offset != 19 {
		t.Fatalf("error = %+v", rec.Error)
	}
	if est != nil {
		t.Fatal("peer must not be established from a version-mismatched OPEN")
	}
}

func TestOpenEstablishesPeer(t *testing.T) {
	rec, est := bgp.ParseMessage(bgp.BuildOpen(4, 65001, [4]byte{192, 0, 2, 1}), nil, 0, 0)
	mustNoError(t, rec)
	if est == nil || est.ASN != 65001 || est.ID != "192.0.2.1" || est.Version != 4 {
		t.Fatalf("peer = %+v", est)
	}
	if rec.Peer == nil || rec.Peer.ASN != 65001 {
		t.Fatalf("record peer = %+v", rec.Peer)
	}
}

func TestAttrAttributionChangeDetected(t *testing.T) {
	nlri := []string{"203.0.113.0/24"}
	a := parseOne(t, bgp.BuildUpdate(nil, nlri,
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}},
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 3, Value: []byte{192, 0, 2, 1}}))
	b := parseOne(t, bgp.BuildUpdate(nil, nlri,
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 3, Value: []byte{192, 0, 2, 1}},
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}}))
	if !reflect.DeepEqual(a.NLRI, b.NLRI) {
		t.Fatal("prefix sets should be identical")
	}
	if reflect.DeepEqual(a.AttrOrder, b.AttrOrder) {
		t.Fatal("attribute attribution change not visible in records")
	}
}
