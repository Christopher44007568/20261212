package bgp

import "errors"

// DefaultOOOCap bounds the bytes held for out-of-order stream segments per
// connection. Together with the fixed 4 KiB assembly buffer this keeps total
// per-connection state far below 128 KiB.
const DefaultOOOCap = 32 * 1024

// ErrOOOOverflow is returned by FeedSegment when buffering one more
// out-of-order segment would exceed the per-connection cap. The connection
// stays usable; already-delivered in-order data is unaffected.
var ErrOOOOverflow = errors.New("bgp: out-of-order buffer cap exceeded")

// Conn is the per-connection parser state. It reassembles a byte stream
// (including reordered fragments) into BGP messages and emits one Record per
// complete message. A record is emitted only when its message is fully
// buffered, so a partially arrived attribute or prefix never takes effect.
//
// The struct itself is ~4.2 KiB; out-of-order buffering is capped at
// DefaultOOOCap bytes, keeping total state well under 128 KiB.
type Conn struct {
	buf      [MaxMessageLen]byte // assembly buffer for one in-flight message
	bufLen   int
	base     uint64 // absolute stream offset of buf[0]
	ooo      map[uint64][]byte
	oooBytes int
	oooCap   int
	// peerPtr points at the peer established by the most recent valid OPEN.
	// Each OPEN allocates a fresh, immutable Peer so records already emitted
	// keep the identity that was current when they were parsed.
	peerPtr *Peer
	closed  bool // set after a fatal framing error (bad length)
	seq     uint64
}

// NewConn returns a connection parser in its initial state.
func NewConn() *Conn {
	c := &Conn{}
	c.Reset()
	return c
}

// Reset returns the connection to its initial state, as after a session
// reconnect: buffered bytes, out-of-order fragments, peer identity and
// message counters are all cleared, so nothing leaks across sessions.
func (c *Conn) Reset() {
	c.bufLen = 0
	c.base = 0
	c.ooo = make(map[uint64][]byte)
	c.oooBytes = 0
	c.oooCap = DefaultOOOCap
	c.peerPtr = nil
	c.closed = false
	c.seq = 0
}

// Feed appends in-order stream data and returns records for every message
// completed by it.
func (c *Conn) Feed(p []byte) []Record {
	var out []Record
	c.FeedEach(p, func(r *Record) { out = append(out, *r) })
	return out
}

// FeedEach is Feed with callback emission, avoiding the record slice. The
// record pointer is valid only for the duration of the call.
func (c *Conn) FeedEach(p []byte, emit func(*Record)) {
	_ = c.FeedEachSegment(c.base+uint64(c.bufLen), p, emit)
}

// FeedSegment delivers a stream fragment at absolute offset off. Fragments
// may arrive out of order; they are buffered (up to the per-connection cap)
// and applied once the gap before them is filled.
func (c *Conn) FeedSegment(off uint64, p []byte) ([]Record, error) {
	var out []Record
	err := c.FeedEachSegment(off, p, func(r *Record) { out = append(out, *r) })
	return out, err
}

// FeedEachSegment is FeedSegment with callback emission. The record pointer
// is valid only for the duration of the call.
func (c *Conn) FeedEachSegment(off uint64, p []byte, emit func(*Record)) error {
	if c.closed || len(p) == 0 {
		return nil
	}
	end := c.base + uint64(c.bufLen)
	if off+uint64(len(p)) <= end {
		return nil // fully consumed retransmit
	}
	if off < end {
		p = p[end-off:]
		off = end
	}
	if off > end {
		if c.oooBytes+len(p) > c.oooCap {
			return ErrOOOOverflow
		}
		if _, dup := c.ooo[off]; !dup {
			cp := make([]byte, len(p))
			copy(cp, p)
			c.ooo[off] = cp
			c.oooBytes += len(cp)
		}
		return nil
	}
	c.consume(p, emit)
	c.drain(emit)
	return nil
}

// drain applies buffered out-of-order segments that have become contiguous.
func (c *Conn) drain(emit func(*Record)) {
	for {
		end := c.base + uint64(c.bufLen)
		var key uint64
		var seg []byte
		found := false
		for k, s := range c.ooo {
			if k <= end && (!found || k < key) {
				key, seg, found = k, s, true
			}
		}
		if !found {
			return
		}
		delete(c.ooo, key)
		c.oooBytes -= len(seg)
		if key+uint64(len(seg)) <= end {
			continue // fully redundant
		}
		if key < end {
			seg = seg[end-key:]
		}
		c.consume(seg, emit)
	}
}

// consume parses as many complete messages as possible from p, buffering any
// trailing partial message.
func (c *Conn) consume(p []byte, emit func(*Record)) {
	var rec Record
	for len(p) > 0 && !c.closed {
		if c.bufLen == 0 && len(p) >= HeaderLen {
			// Fast path: parse directly from the caller's slice.
			d := u16(p[16:18])
			if d < HeaderLen || d > MaxMessageLen {
				rec := c.fatal(ErrBadLength, 16)
				emit(&rec)
				return
			}
			if len(p) >= d {
				est := parseInto(&rec, p[:d], c.peerPtr, c.seq, c.base)
				c.apply(est)
				emit(&rec)
				p = p[d:]
				c.base += uint64(d)
				continue
			}
		}
		n := len(p)
		if free := MaxMessageLen - c.bufLen; n > free {
			n = free
		}
		copy(c.buf[c.bufLen:], p[:n])
		c.bufLen += n
		p = p[n:]
		for c.bufLen >= HeaderLen {
			d := u16(c.buf[16:18])
			if d < HeaderLen || d > MaxMessageLen {
				rec := c.fatal(ErrBadLength, 16)
				emit(&rec)
				return
			}
			if c.bufLen < d {
				break
			}
			est := parseInto(&rec, c.buf[:d], c.peerPtr, c.seq, c.base)
			c.apply(est)
			emit(&rec)
			copy(c.buf[:], c.buf[d:c.bufLen])
			c.bufLen -= d
			c.base += uint64(d)
		}
	}
}

// apply adopts a peer established by an OPEN message and advances the
// record sequence.
func (c *Conn) apply(established *Peer) {
	if established != nil {
		c.peerPtr = established
	}
	c.seq++
}

// fatal records an unrecoverable framing error and closes the connection.
func (c *Conn) fatal(kind string, offset int) Record {
	c.closed = true
	rec := Record{
		Seq:          c.seq,
		StreamOffset: c.base,
		Type:         "unknown",
		Error:        &ParseError{Kind: kind, Offset: offset},
	}
	c.seq++
	return rec
}

// Finish flushes end-of-stream state. If the stream ended mid-message it
// returns one record carrying ErrTruncatedMessage at the offset where the
// data ran out.
func (c *Conn) Finish() []Record {
	if c.closed || c.bufLen == 0 {
		return nil
	}
	rec := Record{
		Seq:          c.seq,
		StreamOffset: c.base,
		Length:       c.bufLen,
		Type:         "unknown",
		Error:        &ParseError{Kind: ErrTruncatedMessage, Offset: c.bufLen},
	}
	c.bufLen = 0
	c.seq++
	return []Record{rec}
}
