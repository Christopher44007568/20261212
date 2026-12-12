package muxframe_test

import (
	"math/rand"
	"reflect"
	"testing"
	"time"
	"unsafe"

	"muxframe/muxframe"
)

func frame(typ byte, flags byte, streamID uint32, payload []byte) []byte {
	out := make([]byte, muxframe.HeaderLen, muxframe.HeaderLen+len(payload))
	out[0], out[1], out[2] = byte(len(payload)>>16), byte(len(payload)>>8), byte(len(payload))
	out[3], out[4] = typ, flags
	out[5], out[6], out[7], out[8] = byte(streamID>>24), byte(streamID>>16), byte(streamID>>8), byte(streamID)
	return append(out, payload...)
}

func headers(streamID uint32, flags byte, payload []byte) []byte {
	return frame(muxframe.TypeHeaders, flags, streamID, payload)
}

func data(streamID uint32, flags byte, payload []byte) []byte {
	return frame(muxframe.TypeData, flags, streamID, payload)
}

func windowUpdate(streamID, increment uint32) []byte {
	payload := []byte{byte(increment >> 24), byte(increment >> 16), byte(increment >> 8), byte(increment)}
	return frame(muxframe.TypeWindowUpdate, 0, streamID, payload)
}

func ping(payload []byte) []byte { return frame(muxframe.TypePing, 0, 0, payload) }

func TestZeroLengthFramesAndFragmentEquivalence(t *testing.T) {
	stream := append(headers(1, muxframe.FlagEndHeaders, []byte("same-header-value")),
		data(1, 0, nil)...)
	stream = append(stream, data(3, muxframe.FlagEndStream, nil)...)
	stream = append(stream, ping(make([]byte, 8))...)

	whole := muxframe.NewConn().Feed(stream)
	rng := rand.New(rand.NewSource(20261212))
	for trial := 0; trial < 80; trial++ {
		conn := muxframe.NewConn()
		var got []muxframe.Record
		for pos := 0; pos < len(stream); {
			n := 1 + rng.Intn(7)
			if pos+n > len(stream) {
				n = len(stream) - pos
			}
			got = append(got, conn.Feed(stream[pos:pos+n])...)
			pos += n
		}
		got = append(got, conn.Finish()...)
		if !reflect.DeepEqual(got, whole) {
			t.Fatalf("trial %d mismatch\n got: %+v\nwant: %+v", trial, got, whole)
		}
	}
	if len(whole) != 4 || !whole[1].Accepted || whole[1].DataRange == nil || *whole[1].DataRange != [2]int64{35, 35} {
		t.Fatalf("zero-length DATA record: %+v", whole[1])
	}
}

func TestHalfFrameIsNotPublished(t *testing.T) {
	full := data(1, 0, []byte("payload"))
	conn := muxframe.NewConn()
	if recs := conn.Feed(full[:len(full)-2]); len(recs) != 0 {
		t.Fatalf("partial frame emitted: %+v", recs)
	}
	recs := conn.Feed(full[len(full)-2:])
	if len(recs) != 1 || !recs[0].Accepted || *recs[0].DataRange != [2]int64{9, 16} {
		t.Fatalf("complete frame mismatch: %+v", recs)
	}
	if tail := conn.Finish(); len(tail) != 0 {
		t.Fatalf("unexpected tail: %+v", tail)
	}
}

func TestTruncatedTailReportsAbsoluteErrorPosition(t *testing.T) {
	full := append(headers(1, muxframe.FlagEndHeaders, []byte("abc")), data(1, 0, []byte("xy"))...)
	cut := len(full) - 3
	conn := muxframe.NewConn()
	recs := conn.Feed(full[:cut])
	if len(recs) != 1 {
		t.Fatalf("complete records: %+v", recs)
	}
	tail := conn.Finish()
	if len(tail) != 1 || tail[0].Accepted || tail[0].Error == nil {
		t.Fatalf("tail: %+v", tail)
	}
	if tail[0].Error.Kind != "truncated_frame" || tail[0].Error.Offset != int64(len(full)-3) {
		t.Fatalf("error position: %+v", tail[0].Error)
	}
}

func TestClosedStreamRejectsLateFramesAndWindowCannotRevive(t *testing.T) {
	conn := muxframe.NewConn()
	recs := conn.Feed(append(data(1, muxframe.FlagEndStream, nil), windowUpdate(1, 4096)...))
	if len(recs) != 2 || !recs[0].Accepted || recs[1].Accepted {
		t.Fatalf("close/late window update: %+v", recs)
	}
	if recs[1].StreamState != "closed" || !recs[1].Closed || recs[1].Error.Kind != "closed_stream_frame" {
		t.Fatalf("late update did not preserve closed state: %+v", recs[1])
	}
	if recs[1].WindowIncrement == nil || recs[1].WindowBefore == nil || *recs[1].WindowBefore != 65535 || recs[1].WindowAfter != nil {
		t.Fatalf("rejected update must report parsed increment but not change windows: %+v", recs[1])
	}
	late := conn.Feed(data(1, 0, []byte("late")))
	if len(late) != 1 || late[0].Accepted || late[0].Error.Kind != "closed_stream_frame" {
		t.Fatalf("late DATA: %+v", late)
	}
}

func TestStreamsRemainIsolatedWithSameHeaderValuesAndEmptyData(t *testing.T) {
	stream := []byte{}
	stream = append(stream, headers(1, muxframe.FlagEndHeaders, []byte("same"))...)
	stream = append(stream, headers(3, muxframe.FlagEndHeaders, []byte("same"))...)
	stream = append(stream, data(1, 0, make([]byte, 10))...)
	stream = append(stream, data(3, 0, nil)...)
	stream = append(stream, windowUpdate(1, 10)...)
	stream = append(stream, data(3, 0, make([]byte, 20))...)
	recs := muxframe.NewConn().Feed(stream)
	if len(recs) != 6 || recs[3].HeaderBlockLength != 0 || recs[3].StreamID != 3 {
		t.Fatalf("records: %+v", recs)
	}
	if *recs[4].WindowBefore != 65525 || *recs[4].WindowAfter != 65535 {
		t.Fatalf("stream 1 window leaked: %+v", recs[4])
	}
	if recs[5].Accepted == false || recs[5].StreamID != 3 {
		t.Fatalf("stream 3 affected by stream 1: %+v", recs[5])
	}
}

func TestPaddingAndPriorityRangesAndFlowCost(t *testing.T) {
	paddedDataPayload := append([]byte{2}, append([]byte("abc"), 0, 0)...)
	paddedData := data(1, muxframe.FlagPadded, paddedDataPayload)
	paddedHeaderPayload := append([]byte{1, 0, 0, 0, 7, 16}, []byte("block")...)
	paddedHeaderPayload = append(paddedHeaderPayload, 0)
	paddedHeader := headers(3, muxframe.FlagPadded|muxframe.FlagPriority|muxframe.FlagEndHeaders, paddedHeaderPayload)
	recs := muxframe.NewConn().Feed(append(paddedData, paddedHeader...))
	if len(recs) != 2 || !recs[0].Accepted || !recs[1].Accepted {
		t.Fatalf("records: %+v", recs)
	}
	if *recs[0].PaddingLength != 2 || *recs[0].DataRange != [2]int64{10, 13} {
		t.Fatalf("DATA range: %+v", recs[0])
	}
	if *recs[1].PriorityStreamID != 7 || *recs[1].PriorityWeight != 16 || *recs[1].HeaderBlockRange != [2]int64{30, 35} {
		t.Fatalf("HEADERS range: %+v", recs[1])
	}
	conn := muxframe.NewConn()
	first := conn.Feed(append(headers(5, muxframe.FlagEndHeaders, nil), data(5, 0, make([]byte, muxframe.MaxFramePayload))...))
	second := conn.Feed(data(5, 0, make([]byte, muxframe.MaxFramePayload)))
	third := conn.Feed(data(5, 0, make([]byte, muxframe.MaxFramePayload)))
	fourth := conn.Feed(data(5, 0, make([]byte, muxframe.MaxFramePayload)))
	exhausted := append(append(append(first, second...), third...), fourth...)
	if len(exhausted) != 5 || !exhausted[0].Accepted || !exhausted[1].Accepted || !exhausted[2].Accepted || !exhausted[3].Accepted || exhausted[4].Accepted || exhausted[4].Error.Kind != "flow_control_window_exceeded" {
		t.Fatalf("window enforcement: %+v", exhausted)
	}
}

func TestRejectedWindowUpdateDoesNotChangeWindow(t *testing.T) {
	recs := muxframe.NewConn().Feed(append(headers(1, muxframe.FlagEndHeaders, nil), windowUpdate(1, 0)...))
	if len(recs) != 2 || recs[1].Accepted || recs[1].Error.Kind != "zero_window_increment" {
		t.Fatalf("zero increment: %+v", recs)
	}
	if recs[1].WindowBefore == nil || *recs[1].WindowBefore != 65535 || recs[1].WindowAfter != nil {
		t.Fatalf("zero increment changed state: %+v", recs[1])
	}
}

func TestConnectionStateBudget(t *testing.T) {
	size := unsafe.Sizeof(muxframe.Conn{})
	if size >= 128*1024 {
		t.Fatalf("Conn size %d exceeds 128 KiB", size)
	}
}

func TestThroughputAtLeast300MBps(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping throughput test in -short mode")
	}
	stream := make([]byte, 0, 64<<20)
	stream = append(stream, frame(muxframe.TypeSettings, 0, 0, make([]byte, 6))...)
	for id := uint32(1); id <= 8; id += 2 {
		stream = append(stream, headers(id, muxframe.FlagEndHeaders, make([]byte, 32))...)
	}
	for len(stream) < 64<<20 {
		payload := make([]byte, 1024)
		stream = append(stream, data(1+uint32(len(stream)/4096%4)*2, 0, payload)...)
	}
	conn := muxframe.NewConn()
	start := time.Now()
	count := 0
	if err := conn.FeedEach(stream, func(*muxframe.Record) { count++ }); err != nil {
		t.Fatal(err)
	}
	elapsed := time.Since(start)
	mbps := float64(len(stream)) / elapsed.Seconds() / 1e6
	t.Logf("parsed %d bytes into %d records in %s: %.1f MB/s", len(stream), count, elapsed.Round(time.Microsecond), mbps)
	if muxframe.RaceEnabled {
		t.Skip("throughput threshold is not asserted under the race detector")
	}
	if mbps < 300 {
		t.Fatalf("throughput %.1f MB/s below requirement", mbps)
	}
}

func TestErrorPositionsAndRejectedFramesDoNotMutateState(t *testing.T) {
	conn := muxframe.NewConn()
	zeroWU := frame(muxframe.TypeWindowUpdate, 0, 0, []byte{0, 0, 0, 0})
	badLength := frame(muxframe.TypePing, 0, 0, make([]byte, 7))
	unknown := frame(99, 0, 1, []byte{1, 2, 3})
	recs := conn.Feed(append(append(zeroWU, badLength...), unknown...))
	if len(recs) != 3 {
		t.Fatalf("records: %+v", recs)
	}
	if recs[0].Accepted || recs[0].Error.Kind != "zero_window_increment" || recs[0].Error.Offset != 9 {
		t.Fatalf("zero WINDOW_UPDATE: %+v", recs[0])
	}
	if recs[1].Accepted || recs[1].Error.Kind != "ping_length_invalid" || recs[1].Error.Offset != 22 {
		t.Fatalf("bad PING: %+v", recs[1])
	}
	if recs[2].Accepted || recs[2].Error.Kind != "unknown_frame_type" || recs[2].Error.Offset != 32 {
		t.Fatalf("unknown frame: %+v", recs[2])
	}
	if *recs[0].WindowBefore != 65535 || recs[0].WindowAfter != nil {
		t.Fatalf("invalid connection update changed state: %+v", recs[0])
	}

	closed := conn.Feed(data(3, muxframe.FlagEndStream, nil))
	lateHeader := conn.Feed(headers(3, muxframe.FlagEndHeaders, []byte("late")))
	if len(closed) != 1 || !closed[0].Accepted || len(lateHeader) != 1 || lateHeader[0].Accepted {
		t.Fatalf("closed stream handling: closed=%+v late=%+v", closed, lateHeader)
	}
	if lateHeader[0].StreamState != "closed" || lateHeader[0].Error.Kind != "closed_stream_frame" {
		t.Fatalf("late header state: %+v", lateHeader[0])
	}
}

func TestMaxSizedFrameSurvivesArbitraryFragmentation(t *testing.T) {
	stream := append(headers(7, muxframe.FlagEndHeaders, nil), data(7, 0, make([]byte, muxframe.MaxFramePayload))...)
	reference := muxframe.NewConn().Feed(stream)
	rng := rand.New(rand.NewSource(99))
	conn := muxframe.NewConn()
	var got []muxframe.Record
	for pos := 0; pos < len(stream); {
		n := 1 + rng.Intn(137)
		if pos+n > len(stream) {
			n = len(stream) - pos
		}
		got = append(got, conn.Feed(stream[pos:pos+n])...)
		pos += n
	}
	got = append(got, conn.Finish()...)
	if !reflect.DeepEqual(got, reference) || len(got) != 2 || !got[1].Accepted {
		t.Fatalf("fragmented max frame mismatch: %+v", got)
	}
}

func TestWindowUpdateRejectsMalformedAndOverflowingFrames(t *testing.T) {
	conn := muxframe.NewConn()
	short := frame(muxframe.TypeWindowUpdate, 0, 0, []byte{1, 2, 3})
	maxIncrement := uint32(muxframe.MaxInt31 - muxframe.DefaultInitialWindow)
	good := windowUpdate(0, maxIncrement)
	overflow := windowUpdate(0, 1)
	recs := conn.Feed(append(append(short, good...), overflow...))
	if len(recs) != 3 {
		t.Fatalf("records: %+v", recs)
	}
	if recs[0].Accepted || recs[0].Error.Kind != "window_update_length_invalid" {
		t.Fatalf("short WINDOW_UPDATE: %+v", recs[0])
	}
	if !recs[1].Accepted || *recs[1].WindowAfter != int64(muxframe.MaxInt31) {
		t.Fatalf("maximum increment: %+v", recs[1])
	}
	if recs[2].Accepted || recs[2].Error.Kind != "flow_control_window_overflow" || recs[2].WindowAfter != nil {
		t.Fatalf("overflow increment: %+v", recs[2])
	}
}

func TestLateWindowUpdateOnClosedStreamIsParsedButNotApplied(t *testing.T) {
	conn := muxframe.NewConn()
	openFrame := headers(1, muxframe.FlagEndHeaders, []byte("value"))
	closeFrame := data(1, muxframe.FlagEndStream, nil)
	lateFrame := windowUpdate(1, 123)
	if recs := conn.Feed(append(append(openFrame, closeFrame...), lateFrame...)); len(recs) != 3 {
		t.Fatalf("records: %+v", recs)
	}
	late := conn.Feed(windowUpdate(1, 456))
	if len(late) != 1 || late[0].Accepted || late[0].Error.Kind != "closed_stream_frame" {
		t.Fatalf("late frame: %+v", late)
	}
	if *late[0].WindowIncrement != 456 || late[0].WindowBefore == nil || *late[0].WindowBefore != 65535 || late[0].WindowAfter != nil {
		t.Fatalf("closed stream window was mutated: %+v", late[0])
	}
}

func TestOutOfOrderNewStreamIDIsRejected(t *testing.T) {
	stream := append(headers(1, muxframe.FlagEndHeaders, []byte("first")),
		headers(5, muxframe.FlagEndHeaders, []byte("second"))...)
	stream = append(stream, headers(3, muxframe.FlagEndHeaders, []byte("late-number"))...)
	recs := muxframe.NewConn().Feed(stream)
	if len(recs) != 3 || recs[2].Accepted || recs[2].Error.Kind != "duplicate_stream_id" {
		t.Fatalf("out-of-order stream id: %+v", recs)
	}
}

func TestEveryFragmentBoundaryMatchesWholeStream(t *testing.T) {
	stream := append(buildTestSettings(),
		headers(1, muxframe.FlagEndHeaders, []byte("same"))...)
	stream = append(stream, headers(3, muxframe.FlagEndHeaders, []byte("same"))...)
	stream = append(stream, data(1, 0, make([]byte, 40))...)
	stream = append(stream, data(3, muxframe.FlagEndStream, nil)...)
	stream = append(stream, windowUpdate(1, 40)...)
	reference := muxframe.NewConn().Feed(stream)
	for cut := 1; cut < len(stream); cut++ {
		conn := muxframe.NewConn()
		got := append(conn.Feed(stream[:cut]), conn.Feed(stream[cut:])...)
		got = append(got, conn.Finish()...)
		if !reflect.DeepEqual(got, reference) {
			t.Fatalf("cut %d mismatch\n got: %+v\nwant: %+v", cut, got, reference)
		}
	}
}

func buildTestSettings() []byte {
	payload := make([]byte, 24)
	for id := uint32(1); id <= 4; id++ {
		pos := int(id-1) * 6
		payload[pos+1] = byte(id)
		payload[pos+5] = byte(id)
	}
	return frame(muxframe.TypeSettings, 0, 0, payload)
}

func TestSettingsAckMustBeEmpty(t *testing.T) {
	ack := frame(muxframe.TypeSettings, muxframe.FlagAck, 0, nil)
	nonEmptyAck := frame(muxframe.TypeSettings, muxframe.FlagAck, 0, make([]byte, 6))
	recs := muxframe.NewConn().Feed(append(ack, nonEmptyAck...))
	if len(recs) != 2 || !recs[0].Accepted || recs[1].Accepted || recs[1].Error.Kind != "settings_ack_with_payload" {
		t.Fatalf("SETTINGS ACK records: %+v", recs)
	}
	if recs[0].SettingsCount == nil || *recs[0].SettingsCount != 0 {
		t.Fatalf("empty ACK settings count: %+v", recs[0])
	}
}

func TestOversizedFrameClosesAtHeaderBoundary(t *testing.T) {
	oversized := make([]byte, muxframe.HeaderLen+1)
	oversized[0] = 0x40
	oversized[3] = muxframe.TypeData
	oversized[8] = 1
	conn := muxframe.NewConn()
	recs := conn.Feed(oversized)
	if len(recs) != 1 || recs[0].Accepted || recs[0].Error.Kind != "frame_too_large" || recs[0].Error.Offset != 0 {
		t.Fatalf("oversized frame: %+v", recs)
	}
	if more := conn.Feed(ping(make([]byte, 8))); len(more) != 0 {
		t.Fatalf("parser accepted bytes after fatal framing error: %+v", more)
	}
	if err := conn.FeedEach(ping(make([]byte, 8)), func(*muxframe.Record) {}); err != muxframe.ErrClosed {
		t.Fatalf("closed parser error = %v, want ErrClosed", err)
	}
}

func TestPaddingAndStreamIDValidation(t *testing.T) {
	emptyPadded := data(1, muxframe.FlagPadded, nil)
	overflowPadded := data(1, muxframe.FlagPadded, []byte{1})
	outOfRange := frame(muxframe.TypeData, 0, muxframe.DefaultStreamSlots*2+1, []byte("x"))
	recs := muxframe.NewConn().Feed(append(append(emptyPadded, overflowPadded...), outOfRange...))
	if len(recs) != 3 {
		t.Fatalf("records: %+v", recs)
	}
	if recs[0].Accepted || recs[0].Error.Kind != "padding_length_truncated" {
		t.Fatalf("empty padded DATA: %+v", recs[0])
	}
	if recs[1].Accepted || recs[1].Error.Kind != "padding_overflow" {
		t.Fatalf("padding overflow: %+v", recs[1])
	}
	if recs[2].Accepted || recs[2].Error.Kind != "stream_id_out_of_range" || recs[2].StreamState != "invalid" {
		t.Fatalf("stream ID range: %+v", recs[2])
	}
}

func TestConnectionFramesCannotUseStreamIdentifiers(t *testing.T) {
	stream := append(frame(muxframe.TypePing, 0, 3, make([]byte, 8)),
		frame(muxframe.TypeSettings, 0, 1, make([]byte, 6))...)
	recs := muxframe.NewConn().Feed(stream)
	if len(recs) != 2 || recs[0].Accepted || recs[0].Error.Kind != "ping_on_stream" {
		t.Fatalf("PING stream identifier: %+v", recs[0])
	}
	if recs[1].Accepted || recs[1].Error.Kind != "settings_on_stream" {
		t.Fatalf("SETTINGS stream identifier: %+v", recs[1])
	}
}
