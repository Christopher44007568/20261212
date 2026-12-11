package audiomix

import (
	"math/rand"
	"reflect"
	"testing"
)

func mustMix(t *testing.T, blocks []Block) *Result {
	t.Helper()
	result, err := Mix(blocks)
	if err != nil {
		t.Fatalf("Mix returned error: %v", err)
	}
	return result
}

func mustReference(t *testing.T, blocks []Block) *ReferenceResult {
	t.Helper()
	result, err := ReferenceMix(blocks)
	if err != nil {
		t.Fatalf("ReferenceMix returned error: %v", err)
	}
	return result
}

func assertMaskMatchesRecords(t *testing.T, result *Result, records []SampleRecord, mask []byte, count int) {
	t.Helper()
	if len(mask) != (len(records)+7)/8 {
		t.Fatalf("mask length = %d, want %d", len(mask), (len(records)+7)/8)
	}
	gotCount := 0
	for i, record := range records {
		got := bitSet(mask, i)
		if got != record.Clipped && mask == result.ClipMask {
			t.Fatalf("clip bit %d = %v, reference = %v", i, got, record.Clipped)
		}
		if got {
			gotCount++
		}
	}
	if gotCount != count {
		t.Fatalf("mask count = %d, reported count = %d", gotCount, count)
	}
}

func assertResultMatchesReference(t *testing.T, got *Result, want *ReferenceResult) {
	t.Helper()
	if got.FrameCount != want.FrameCount || got.SampleCount != want.SampleCount {
		t.Fatalf("counts got (%d,%d), want (%d,%d)",
			got.FrameCount, got.SampleCount, want.FrameCount, want.SampleCount)
	}
	if len(got.PCM) != len(want.Samples) || len(got.ChannelIdentity) != len(want.Samples) {
		t.Fatalf("output lengths pcm=%d identity=%d records=%d",
			len(got.PCM), len(got.ChannelIdentity), len(want.Samples))
	}

	for i, record := range want.Samples {
		if got.PCM[i] != record.Sample {
			t.Fatalf("sample %d (frame %d %s): got %d, want %d",
				i, record.Frame, record.Channel, got.PCM[i], record.Sample)
		}
		if got.ChannelIdentity[i] != record.Channel {
			t.Fatalf("identity %d: got %s, want %s",
				i, got.ChannelIdentity[i], record.Channel)
		}
		if got.Clipped(i) != record.Clipped {
			t.Fatalf("clip %d (frame %d %s): got %v, want %v",
				i, record.Frame, record.Channel, got.Clipped(i), record.Clipped)
		}
		if got.AtRail(i) != record.AtRail {
			t.Fatalf("rail %d (frame %d %s): got %v, want %v",
				i, record.Frame, record.Channel, got.AtRail(i), record.AtRail)
		}
	}

	assertMaskMatchesRecords(t, got, want.Samples, got.ClipMask, got.ClipSampleCount)
	assertMaskMatchesRecords(t, got, want.Samples, got.RailMask, got.RailSampleCount)
	if !reflect.DeepEqual(got.Blocks, want.Blocks) {
		t.Fatalf("block reports differ\n got: %#v\nwant: %#v", got.Blocks, want.Blocks)
	}
}

func TestEmptyBatch(t *testing.T) {
	for _, blocks := range [][]Block{nil, {}, {{ID: "empty-mono", Channels: 1}}, {{ID: "empty-stereo", Channels: 2}}} {
		got := mustMix(t, blocks)
		want := mustReference(t, blocks)
		assertResultMatchesReference(t, got, want)

		if got.FrameCount != 0 || got.SampleCount != 0 {
			t.Fatalf("empty batch counts = %d/%d", got.FrameCount, got.SampleCount)
		}
		if len(got.PCM) != 0 || len(got.ChannelIdentity) != 0 || len(got.ClipMask) != 0 || len(got.RailMask) != 0 {
			t.Fatalf("empty outputs must be zero-length, got pcm=%d identity=%d clip=%d rail=%d",
				len(got.PCM), len(got.ChannelIdentity), len(got.ClipMask), len(got.RailMask))
		}
		if got.ScratchBytes != 0 {
			t.Fatalf("empty batch scratch = %d bytes, want 0", got.ScratchBytes)
		}
	}
}

func TestMonoStereoIdentityAndOddTail(t *testing.T) {
	blocks := []Block{
		{ID: "mono", Channels: 1, Samples: []int16{10, 20, 30}},
		{ID: "stereo-odd", Channels: 2, Samples: []int16{100, -100, 200, -200, 300}},
	}

	got := mustMix(t, blocks)
	want := mustReference(t, blocks)
	assertResultMatchesReference(t, got, want)

	wantPCM := []int16{
		110, -90, // frame 0: mono 10 plus [100, -100]
		220, -180, // frame 1: mono 20 plus [200, -200]
		330, 30, // frame 2: mono 30 plus odd left tail 300; right is absent silence
	}
	if !reflect.DeepEqual(got.PCM, wantPCM) {
		t.Fatalf("PCM = %v, want %v", got.PCM, wantPCM)
	}
	if got.FrameCount != 3 {
		t.Fatalf("FrameCount = %d, want 3", got.FrameCount)
	}
	if got.ClippedAtFrame(2, Right) || got.ClippedAtFrame(2, Left) {
		t.Fatalf("unexpected clipping: %v %v", got.ClipMask, got.ClipSampleCount)
	}

	stereoReport := got.Blocks[1]
	if stereoReport.SourceFrameCount != 3 || stereoReport.TailKind != "stereo_odd_left_tail" {
		t.Fatalf("unexpected stereo report: %#v", stereoReport)
	}
	if len(stereoReport.MissingChannels) != 1 || stereoReport.MissingChannels[0].Frame != 2 ||
		stereoReport.MissingChannels[0].Channel != Right {
		t.Fatalf("missing channel report wrong: %#v", stereoReport.MissingChannels)
	}

	rightTailSources, err := ReferenceSampleSources(blocks, 2, Right)
	if err != nil {
		t.Fatal(err)
	}
	if len(rightTailSources) != 2 {
		t.Fatalf("right tail sources = %#v", rightTailSources)
	}
	if rightTailSources[0].SourceChannel != SourceMono || rightTailSources[0].SourceSampleIndex != 2 {
		t.Fatalf("mono right mapping wrong: %#v", rightTailSources[0])
	}
	if rightTailSources[1].SourceChannel != SourceMissingRight || rightTailSources[1].SourceSampleIndex != -1 {
		t.Fatalf("missing right mapping wrong: %#v", rightTailSources[1])
	}

	leftTailSources, err := ReferenceSampleSources(blocks, 2, Left)
	if err != nil {
		t.Fatal(err)
	}
	if len(leftTailSources) != 2 || leftTailSources[1].SourceChannel != SourceLeft ||
		leftTailSources[1].SourceSampleIndex != 4 {
		t.Fatalf("left tail sources wrong: %#v", leftTailSources)
	}
}

func TestSilentBlockDoesNotExtendValueState(t *testing.T) {
	blocks := []Block{
		{ID: "silent-stereo", Channels: 2, Samples: []int16{0, 0, 0, 0}},
		{ID: "one-mono", Channels: 1, Samples: []int16{1000}},
	}
	got := mustMix(t, blocks)
	want := mustReference(t, blocks)
	assertResultMatchesReference(t, got, want)

	if got.FrameCount != 2 {
		t.Fatalf("FrameCount = %d, want 2", got.FrameCount)
	}
	if !reflect.DeepEqual(got.PCM, []int16{1000, 1000, 0, 0}) {
		t.Fatalf("PCM = %v", got.PCM)
	}
}

func TestExtremesBoundariesAndClipping(t *testing.T) {
	extremeStereo := []Block{{
		ID:       "rails",
		Channels: 2,
		Samples:  []int16{32767, -32768, 32767, -32768},
	}}
	got := mustMix(t, extremeStereo)
	want := mustReference(t, extremeStereo)
	assertResultMatchesReference(t, got, want)
	if got.ClipSampleCount != 0 {
		t.Fatalf("exact rails must not clip, count=%d mask=%v", got.ClipSampleCount, got.ClipMask)
	}
	if got.RailSampleCount != 4 {
		t.Fatalf("rail count = %d, want 4", got.RailSampleCount)
	}
	if got.PCM[1] != -32768 || got.PCM[3] != -32768 {
		t.Fatalf("maximum negative changed: %v", got.PCM)
	}

	overflowCases := []struct {
		name   string
		blocks []Block
		wantPCM []int16
		clips  []bool
	}{
		{
			name: "positive overflow",
			blocks: []Block{
				{ID: "a", Channels: 1, Samples: []int16{32767}},
				{ID: "b", Channels: 1, Samples: []int16{1}},
			},
			wantPCM: []int16{32767, 32767},
			clips:   []bool{true, true},
		},
		{
			name: "negative overflow preserves min clamp",
			blocks: []Block{
				{ID: "a", Channels: 1, Samples: []int16{-32768}},
				{ID: "b", Channels: 1, Samples: []int16{-1}},
			},
			wantPCM: []int16{-32768, -32768},
			clips:   []bool{true, true},
		},
		{
			name: "exact boundaries are valid",
			blocks: []Block{
				{ID: "positive", Channels: 1, Samples: []int16{32767}},
				{ID: "negative", Channels: 1, Samples: []int16{-32768}},
			},
			// Two separate one-frame mono blocks are on the same frame and
			// sum to -1 because block order does not create separate frames.
			wantPCM: []int16{-1, -1},
			clips:   []bool{false, false},
		},
	}

	for _, tc := range overflowCases {
		t.Run(tc.name, func(t *testing.T) {
			got := mustMix(t, tc.blocks)
			want := mustReference(t, tc.blocks)
			assertResultMatchesReference(t, got, want)
			if !reflect.DeepEqual(got.PCM, tc.wantPCM) {
				t.Fatalf("PCM = %v, want %v", got.PCM, tc.wantPCM)
			}
			for i, wantClip := range tc.clips {
				if got.Clipped(i) != wantClip {
					t.Fatalf("sample %d clip = %v, want %v", i, got.Clipped(i), wantClip)
				}
			}
		})
	}
}

func TestOddTailAndLargeBlocksAcrossTiles(t *testing.T) {
	const stereoSamples = 200001 // 100000 complete pairs plus one left tail
	const monoSamples = 100000
	stereo := make([]int16, stereoSamples)
	mono := make([]int16, monoSamples)
	for i := range stereo {
		stereo[i] = int16((i*2654435761) >> 16)
	}
	for i := range mono {
		mono[i] = int16((i * 40503) % 65536)
	}
	stereo[stereoSamples-1] = -12345
	blocks := []Block{
		{ID: "large-stereo-odd", Channels: 2, Samples: stereo},
		{ID: "large-mono", Channels: 1, Samples: mono},
	}
	reference := mustReference(t, blocks)
	if reference.FrameCount != 100001 {
		t.Fatalf("reference frames = %d, want 100001", reference.FrameCount)
	}

	for _, tile := range []int{1, 2, 3, 7, 64, 2048, 4096} {
		got, err := MixWithTileFrames(blocks, tile)
		if err != nil {
			t.Fatalf("tile %d: %v", tile, err)
		}
		assertResultMatchesReference(t, got, reference)
		if got.PCM[2*100000] != -12345 {
			t.Fatalf("tile %d omitted or moved final odd left tail: %d", tile, got.PCM[2*100000])
		}
		if got.PCM[2*100000+1] != 0 {
			t.Fatalf("tile %d final missing right must be silence, got %d", tile, got.PCM[2*100000+1])
		}
	}
}

func TestOffsetsAndSourceRanges(t *testing.T) {
	blocks := []Block{
		{ID: "delayed-mono", Channels: 1, StartFrame: 2, Samples: []int16{1, 2}},
		{ID: "early-stereo", Channels: 2, StartFrame: 0, Samples: []int16{10, 20, 30}},
	}
	got := mustMix(t, blocks)
	want := mustReference(t, blocks)
	assertResultMatchesReference(t, got, want)

	if got.FrameCount != 4 { // stereo odd tail reaches frame 1; mono ends at 4
		t.Fatalf("FrameCount = %d, want 4", got.FrameCount)
	}
	if !reflect.DeepEqual(got.PCM, []int16{
		10, 20, // f0 stereo
		30, 0, // f1 odd stereo left tail, missing right
		1, 1, // f2 delayed mono first sample
		2, 2, // f3 delayed mono second sample
	}) {
		t.Fatalf("offset PCM = %v", got.PCM)
	}

	delayed := got.Blocks[0]
	if delayed.OutputFrameRange != [2]int{2, 4} || delayed.SourceFrameRange != [2]int{0, 2} ||
		delayed.SourceByteRange != [2]int{0, 4} {
		t.Fatalf("delayed ranges wrong: %#v", delayed)
	}
	sources, err := ReferenceSampleSources(blocks, 3, Right)
	if err != nil {
		t.Fatal(err)
	}
	if len(sources) != 1 || sources[0].BlockID != "delayed-mono" || sources[0].SourceSampleIndex != 1 {
		t.Fatalf("frame 3 right sources wrong: %#v", sources)
	}
}

func TestCrossBatchCallsDoNotReuseState(t *testing.T) {
	clippingBatch := []Block{{ID: "hot", Channels: 1, Samples: []int16{32767, -32768, 32767}}}
	normalBatch := []Block{
		{ID: "a", Channels: 2, Samples: []int16{1, 2, 3, 4}},
		{ID: "b", Channels: 1, Samples: []int16{5, 6}},
	}

	firstHot := mustMix(t, clippingBatch)
	firstNormal := mustMix(t, normalBatch)
	empty := mustMix(t, nil)
	secondHot := mustMix(t, clippingBatch)
	secondNormal := mustMix(t, normalBatch)

	if !reflect.DeepEqual(firstHot.PCM, secondHot.PCM) ||
		!reflect.DeepEqual(firstHot.ClipMask, secondHot.ClipMask) {
		t.Fatal("clipping batch changed on repeated call")
	}
	if !reflect.DeepEqual(firstNormal.PCM, secondNormal.PCM) ||
		!reflect.DeepEqual(firstNormal.ClipMask, secondNormal.ClipMask) {
		t.Fatal("normal batch changed after intervening calls")
	}
	if empty.FrameCount != 0 || empty.ClipSampleCount != 0 {
		t.Fatalf("empty batch inherited state: %#v", empty)
	}
	assertResultMatchesReference(t, secondNormal, mustReference(t, normalBatch))
}

func TestInvalidBlockDescriptions(t *testing.T) {
	cases := [][]Block{
		{{ID: "zero", Channels: 0, Samples: []int16{1}}},
		{{ID: "three", Channels: 3, Samples: []int16{1, 2, 3}}},
		{{ID: "negative", Channels: 1, StartFrame: -1, Samples: []int16{1}}},
	}
	for i, blocks := range cases {
		if _, err := Mix(blocks); err == nil {
			t.Fatalf("case %d expected error", i)
		}
		if _, err := ReferenceMix(blocks); err == nil {
			t.Fatalf("reference case %d expected error", i)
		}
	}
}

func TestRandomDifferential(t *testing.T) {
	rng := rand.New(rand.NewSource(20261212))
	for caseIndex := 0; caseIndex < 250; caseIndex++ {
		blockCount := 1 + rng.Intn(7)
		blocks := make([]Block, blockCount)
		for i := range blocks {
			channels := 1 + rng.Intn(2)
			length := rng.Intn(18)
			if rng.Intn(5) == 0 {
				length = rng.Intn(4097) // exercise tile and odd boundaries
			}
			samples := make([]int16, length)
			for j := range samples {
				switch rng.Intn(8) {
				case 0:
					samples[j] = 32767
				case 1:
					samples[j] = -32768
				case 2:
					samples[j] = 0
				default:
					samples[j] = int16(rng.Intn(65536) - 32768)
				}
			}
			start := rng.Intn(5)
			blocks[i] = Block{
				ID:       formatBlockID(caseIndex, i),
				Channels: channels,
				StartFrame: start,
				Samples:  samples,
			}
		}

		want := mustReference(t, blocks)
		for _, tile := range []int{0, 1, 5, 64} {
			got, err := MixWithTileFrames(blocks, tile)
			if err != nil {
				t.Fatalf("case %d tile %d: %v", caseIndex, tile, err)
			}
			assertResultMatchesReference(t, got, want)
		}
	}
}

func formatBlockID(caseIndex, blockIndex int) string {
	return "random-" + string(rune('a'+caseIndex%26)) + "-" + string(rune('a'+blockIndex))
}
