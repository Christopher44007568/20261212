package bgp_test

import (
	"math/rand"
	"testing"
	"unsafe"

	"bgpstream/bgp"
)

func concat(msgs ...[]byte) []byte {
	var out []byte
	for _, m := range msgs {
		out = append(out, m...)
	}
	return out
}

func TestPartialAttributeNeverEmittedEarly(t *testing.T) {
	msg := bgp.BuildUpdate(nil, []string{"203.0.113.0/24"},
		bgp.AttrSpec{Flags: bgp.FlagOptionalTransExtLen, Type: 200, Value: make([]byte, 300)},
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}})
	conn := bgp.NewConn()
	// Feed byte by byte up to the middle of the unknown attribute value.
	mid := 23 + 4 + 150
	for i := 0; i < mid; i++ {
		if recs := conn.Feed(msg[i : i+1]); len(recs) != 0 {
			t.Fatalf("record emitted from partial message at byte %d", i)
		}
	}
	recs := conn.Feed(msg[mid:])
	if len(recs) != 1 {
		t.Fatalf("got %d records, want 1", len(recs))
	}
	if recs[0].Error != nil || len(recs[0].AttrOrder) != 2 || len(recs[0].NLRI) != 1 {
		t.Fatalf("bad record: %+v", recs[0])
	}
}

func TestReconnectResetsSessionState(t *testing.T) {
	conn := bgp.NewConn()
	s1 := conn.Feed(concat(
		bgp.BuildOpen(4, 65001, [4]byte{192, 0, 2, 1}),
		bgp.BuildUpdate([]string{"203.0.113.0/24"}, nil,
			bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}}),
	))
	if len(s1) != 2 || len(s1[1].Withdrawn) != 1 || len(s1[1].NLRI) != 0 {
		t.Fatalf("session 1: %+v", s1)
	}

	// Reconnect: same connection object, new session.
	conn.Reset()
	s2 := conn.Feed(concat(
		bgp.BuildOpen(4, 65002, [4]byte{198, 51, 100, 1}),
		bgp.BuildUpdate(nil, []string{"203.0.113.0/24"},
			bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}}),
	))
	if len(s2) != 2 {
		t.Fatalf("session 2: %+v", s2)
	}
	if s2[0].Peer == nil || s2[0].Peer.ASN != 65002 {
		t.Fatalf("session 2 peer leaked or missing: %+v", s2[0].Peer)
	}
	// The prefix withdrawn in session 1 is reachable in session 2 and must
	// not be conflated with the old withdrawn state.
	if len(s2[1].NLRI) != 1 || s2[1].NLRI[0] != "203.0.113.0/24" || len(s2[1].Withdrawn) != 0 {
		t.Fatalf("session 2 update: %+v", s2[1])
	}
	if s2[1].Seq != 1 {
		t.Fatalf("sequence not reset: %d", s2[1].Seq)
	}
}

func TestPeerIdentityAttachesToUpdates(t *testing.T) {
	conn := bgp.NewConn()
	recs := conn.Feed(concat(
		bgp.BuildUpdate(nil, []string{"203.0.113.0/24"},
			bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}}),
		bgp.BuildOpen(4, 65001, [4]byte{192, 0, 2, 1}),
		bgp.BuildUpdate(nil, []string{"198.51.100.0/24"},
			bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}}),
	))
	if len(recs) != 3 {
		t.Fatalf("records: %d", len(recs))
	}
	if recs[0].Peer != nil {
		t.Fatal("update before OPEN must have no peer")
	}
	if recs[2].Peer == nil || recs[2].Peer.ASN != 65001 {
		t.Fatalf("update after OPEN missing peer: %+v", recs[2].Peer)
	}
}

func TestFragmentReassemblyOutOfOrder(t *testing.T) {
	msgs := [][]byte{
		bgp.BuildOpen(4, 65001, [4]byte{192, 0, 2, 1}),
		bgp.BuildUpdate([]string{"203.0.113.0/24"}, []string{"198.51.100.0/24"},
			bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}}),
		bgp.BuildKeepalive(),
		bgp.BuildUpdate(nil, nil),
		bgp.BuildNotification(6, 4),
	}
	stream := concat(msgs...)

	// Split into irregular fragments and deliver them out of order.
	type seg struct {
		off  uint64
		data []byte
	}
	var segs []seg
	cuts := []int{0, 7, 19, 20, 33, 60, 61, 90, 120, len(stream)}
	for i := 0; i+1 < len(cuts); i++ {
		segs = append(segs, seg{uint64(cuts[i]), stream[cuts[i]:cuts[i+1]]})
	}
	rng := rand.New(rand.NewSource(42))
	rng.Shuffle(len(segs), func(i, j int) { segs[i], segs[j] = segs[j], segs[i] })

	conn := bgp.NewConn()
	var got []bgp.Record
	for _, s := range segs {
		recs, err := conn.FeedSegment(s.off, s.data)
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, recs...)
	}
	got = append(got, conn.Finish()...)

	if len(got) != len(msgs) {
		t.Fatalf("got %d records, want %d", len(got), len(msgs))
	}
	for i, m := range msgs {
		want, _ := bgp.ParseMessage(m, got[i].Peer, uint64(i), 0)
		want.StreamOffset = got[i].StreamOffset
		if got[i].Type != want.Type || got[i].Length != want.Length {
			t.Fatalf("record %d: got %s/%d want %s/%d", i, got[i].Type, got[i].Length, want.Type, want.Length)
		}
	}
	if got[1].Withdrawn[0] != "203.0.113.0/24" || got[1].NLRI[0] != "198.51.100.0/24" {
		t.Fatalf("reassembled update wrong: %+v", got[1])
	}
	if got[4].Notification == nil || got[4].Notification.Code != 6 {
		t.Fatalf("notification: %+v", got[4])
	}
}

func TestTruncatedTailAtStreamEnd(t *testing.T) {
	msg := bgp.BuildUpdate(nil, []string{"203.0.113.0/24"},
		bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{0}})
	cut := len(msg) - 3
	conn := bgp.NewConn()
	recs := conn.Feed(msg[:cut])
	if len(recs) != 0 {
		t.Fatalf("partial message emitted: %+v", recs)
	}
	fin := conn.Finish()
	if len(fin) != 1 {
		t.Fatalf("finish records: %d", len(fin))
	}
	if fin[0].Error == nil || fin[0].Error.Kind != bgp.ErrTruncatedMessage || fin[0].Error.Offset != cut {
		t.Fatalf("finish error: %+v", fin[0].Error)
	}
}

func TestBadLengthClosesConnection(t *testing.T) {
	msg := bgp.BuildKeepalive()
	msg[16] = 0x20 // declared length 0x2013 = 8211 > 4096
	conn := bgp.NewConn()
	recs := conn.Feed(msg)
	if len(recs) != 1 || recs[0].Error == nil || recs[0].Error.Kind != bgp.ErrBadLength || recs[0].Error.Offset != 16 {
		t.Fatalf("records: %+v", recs)
	}
	if more := conn.Feed(bgp.BuildKeepalive()); len(more) != 0 {
		t.Fatal("connection must stay closed after fatal framing error")
	}
}

func TestUnknownMessageTypeKeepsBoundary(t *testing.T) {
	stream := concat(bgp.RawMessage(9, []byte{1, 2, 3, 4}), bgp.BuildKeepalive())
	conn := bgp.NewConn()
	recs := conn.Feed(stream)
	if len(recs) != 2 {
		t.Fatalf("records: %d", len(recs))
	}
	if recs[0].Error == nil || recs[0].Error.Kind != bgp.ErrUnknownType || recs[0].Error.Offset != 18 {
		t.Fatalf("record 0: %+v", recs[0])
	}
	if recs[1].Type != "keepalive" || recs[1].StreamOffset != 23 {
		t.Fatalf("record 1: %+v", recs[1])
	}
}

func TestOOOBufferCap(t *testing.T) {
	conn := bgp.NewConn()
	big := make([]byte, bgp.DefaultOOOCap)
	if _, err := conn.FeedSegment(1<<20, big); err != nil {
		t.Fatalf("first segment within cap: %v", err)
	}
	if _, err := conn.FeedSegment(2<<20, []byte{1}); err != bgp.ErrOOOOverflow {
		t.Fatalf("want ErrOOOOverflow, got %v", err)
	}
}

func TestConnStateSize(t *testing.T) {
	if sz := unsafe.Sizeof(bgp.Conn{}); sz >= 128*1024 {
		t.Fatalf("Conn struct = %d bytes, must be < 128 KiB", sz)
	}
	// Static struct plus the runtime out-of-order cap is the total state.
	if total := unsafe.Sizeof(bgp.Conn{}) + bgp.DefaultOOOCap; total >= 128*1024 {
		t.Fatalf("total per-connection state %d bytes >= 128 KiB", total)
	}
}
