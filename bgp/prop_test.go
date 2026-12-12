package bgp_test

import (
	"encoding/json"
	"math/rand"
	"net/netip"
	"reflect"
	"testing"
	"time"

	"bgpstream/bgp"
)

// referenceRecords parses each complete message on its own, tracking the
// session peer exactly as Conn does. It is the complete-message reference
// that stream parsing must match under any fragmentation.
func referenceRecords(msgs [][]byte) []bgp.Record {
	var out []bgp.Record
	var peer *bgp.Peer
	off := uint64(0)
	for i, m := range msgs {
		rec, est := bgp.ParseMessage(m, peer, uint64(i), off)
		if est != nil {
			peer = est
		}
		out = append(out, rec)
		off += uint64(len(m))
	}
	return out
}

func randomMessage(rng *rand.Rand) []byte {
	switch rng.Intn(10) {
	case 0:
		return bgp.BuildKeepalive()
	case 1:
		return bgp.BuildNotification(byte(1+rng.Intn(6)), byte(rng.Intn(11)))
	case 2:
		ver := byte(4)
		if rng.Intn(4) == 0 {
			ver = 5 // version mismatch must be caught identically
		}
		return bgp.BuildOpen(ver, uint16(1+rng.Intn(65534)),
			[4]byte{byte(1 + rng.Intn(223)), byte(rng.Intn(256)), byte(rng.Intn(256)), byte(rng.Intn(256))})
	case 3:
		// Truncated attribute value: declared value length overruns the
		// attribute section.
		vlen := 5 + rng.Intn(40)
		body := []byte{0, 0, 0, 3, 0x40, 1, byte(vlen)}
		return bgp.RawMessage(2, body)
	case 4:
		// Invalid prefix length byte in NLRI.
		body := []byte{0, 0, 0, 0, byte(33 + rng.Intn(100)), 10, 0, 0, 0, 0}
		return bgp.RawMessage(2, body)
	default:
		nlri := make([]string, rng.Intn(6))
		for i := range nlri {
			nlri[i] = propPrefix(rng)
		}
		if len(nlri) > 1 && rng.Intn(3) == 0 {
			nlri = append(nlri, nlri[rng.Intn(len(nlri))]) // duplicate
		}
		var withdrawn []string
		if rng.Intn(2) == 0 {
			withdrawn = make([]string, rng.Intn(4))
			for i := range withdrawn {
				withdrawn[i] = propPrefix(rng)
			}
		}
		var attrs []bgp.AttrSpec
		if len(nlri) > 0 || rng.Intn(2) == 0 {
			attrs = append(attrs,
				bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 1, Value: []byte{byte(rng.Intn(3))}},
				bgp.AttrSpec{Flags: bgp.FlagWellKnown, Type: 3, Value: []byte{192, 0, 2, byte(rng.Intn(256))}})
		}
		if rng.Intn(3) == 0 {
			v := make([]byte, rng.Intn(300))
			rng.Read(v)
			attrs = append(attrs, bgp.AttrSpec{Flags: bgp.FlagOptionalTransExtLen, Type: 128 + uint8(rng.Intn(128)), Value: v})
		}
		return bgp.BuildUpdate(withdrawn, nlri, attrs...)
	}
}

func propPrefix(rng *rand.Rand) string {
	bits := 8 + rng.Intn(25)
	a := [4]byte{byte(1 + rng.Intn(223)), byte(rng.Intn(256)), byte(rng.Intn(256)), byte(rng.Intn(256))}
	return netip.PrefixFrom(netip.AddrFrom4(a), bits).Masked().String()
}

func TestStreamMatchesCompleteMessageReference(t *testing.T) {
	rng := rand.New(rand.NewSource(20261212))
	for trial := 0; trial < 300; trial++ {
		nmsg := 1 + rng.Intn(15)
		var msgs [][]byte
		var stream []byte
		for i := 0; i < nmsg; i++ {
			m := randomMessage(rng)
			msgs = append(msgs, m)
			stream = append(stream, m...)
		}

		// Occasionally truncate the stream tail mid-message.
		want := referenceRecords(msgs)
		if rng.Intn(4) == 0 && len(stream) > 1 {
			cut := 1 + rng.Intn(len(stream)-1)
			full := 0
			off := 0
			for _, m := range msgs {
				if off+len(m) > cut {
					break // messages are contiguous; nothing later fits either
				}
				full++
				off += len(m)
			}
			want = want[:full]
			if rem := cut - off; rem > 0 {
				want = append(want, bgp.Record{
					Seq:          uint64(full),
					StreamOffset: uint64(off),
					Length:       rem,
					Type:         "unknown",
					Error:        &bgp.ParseError{Kind: bgp.ErrTruncatedMessage, Offset: rem},
				})
			}
			stream = stream[:cut]
		}

		// Fragment randomly and deliver out of order.
		type seg struct {
			off  uint64
			data []byte
		}
		var segs []seg
		for pos := 0; pos < len(stream); {
			n := 1 + rng.Intn(97)
			if pos+n > len(stream) {
				n = len(stream) - pos
			}
			segs = append(segs, seg{uint64(pos), stream[pos : pos+n]})
			pos += n
		}
		rng.Shuffle(len(segs), func(i, j int) { segs[i], segs[j] = segs[j], segs[i] })

		conn := bgp.NewConn()
		var got []bgp.Record
		for _, s := range segs {
			recs, err := conn.FeedSegment(s.off, s.data)
			if err != nil {
				t.Fatalf("trial %d: %v", trial, err)
			}
			got = append(got, recs...)
		}
		got = append(got, conn.Finish()...)

		if !reflect.DeepEqual(got, want) {
			gj, _ := json.MarshalIndent(got, "", "  ")
			wj, _ := json.MarshalIndent(want, "", "  ")
			t.Fatalf("trial %d mismatch\n got: %s\nwant: %s", trial, gj, wj)
		}
	}
}

func TestThroughputAtLeast300MBps(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping throughput test in -short mode")
	}
	rng := rand.New(rand.NewSource(7))
	stream := bgp.SynthStream(rng, 256<<20)
	conn := bgp.NewConn()
	start := time.Now()
	msgs := 0
	count := func(*bgp.Record) { msgs++ }
	for off := 0; off < len(stream); off += 4 << 20 {
		end := off + 4<<20
		if end > len(stream) {
			end = len(stream)
		}
		conn.FeedEach(stream[off:end], count)
	}
	msgs += len(conn.Finish())
	el := time.Since(start)
	mbs := float64(len(stream)) / el.Seconds() / 1e6
	t.Logf("parsed %d messages, %d bytes in %s: %.1f MB/s", msgs, len(stream), el.Round(time.Millisecond), mbs)
	if bgp.RaceEnabled {
		t.Skip("throughput threshold not asserted under the race detector")
	}
	if mbs < 300 {
		t.Fatalf("throughput %.1f MB/s below 300 MB/s requirement", mbs)
	}
}

func BenchmarkParseStream(b *testing.B) {
	rng := rand.New(rand.NewSource(7))
	stream := bgp.SynthStream(rng, 64<<20)
	conn := bgp.NewConn()
	b.SetBytes(int64(len(stream)))
	b.ResetTimer()
	n := 0
	count := func(*bgp.Record) { n++ }
	for i := 0; i < b.N; i++ {
		conn.Reset()
		conn.FeedEach(stream, count)
		conn.Finish()
	}
}
