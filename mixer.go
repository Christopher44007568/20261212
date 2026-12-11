// Package audiomix mixes a batch of mono and interleaved stereo PCM16 blocks
// onto one stereo output timeline.
//
// Every call is independent. Clip state, accumulators and tail handling are
// initialized for that call and never carried into another batch.
package audiomix

import (
	"errors"
	"fmt"
	"math"
)

const (
	// PCM16Min is the inclusive lower PCM16 boundary.
	PCM16Min int64 = -32768
	// PCM16Max is the inclusive upper PCM16 boundary.
	PCM16Max int64 = 32767

	// DefaultTileFrames bounds the int64 accumulation scratch used by Mix.
	// A tile has two channels, so the default scratch is 32 KiB.
	DefaultTileFrames = 2048
)

// Channel is the identity of one interleaved output sample.
type Channel uint8

const (
	// Left is even interleaved position 2*frame.
	Left Channel = 0
	// Right is odd interleaved position 2*frame+1.
	Right Channel = 1
)

// String returns the stable channel name used in reports and diagnostics.
func (c Channel) String() string {
	switch c {
	case Left:
		return "L"
	case Right:
		return "R"
	default:
		return fmt.Sprintf("Channel(%d)", uint8(c))
	}
}

// Valid reports whether c is one of the two output channels.
func (c Channel) Valid() bool {
	return c == Left || c == Right
}

// SourceChannel identifies the position or layout role of a source sample.
type SourceChannel uint8

const (
	// SourceMono is a mono sample routed to both output channels.
	SourceMono SourceChannel = 0
	// SourceLeft is the even sample of an interleaved stereo block.
	SourceLeft SourceChannel = 1
	// SourceRight is the odd sample of an interleaved stereo block.
	SourceRight SourceChannel = 2
	// SourceMissingRight is the absent right sample in an odd stereo tail.
	SourceMissingRight SourceChannel = 3
)

// String returns the stable source-channel name.
func (c SourceChannel) String() string {
	switch c {
	case SourceMono:
		return "mono"
	case SourceLeft:
		return "source-left"
	case SourceRight:
		return "source-right"
	case SourceMissingRight:
		return "missing-right"
	default:
		return fmt.Sprintf("SourceChannel(%d)", uint8(c))
	}
}

// Block is one mono or interleaved stereo PCM16 audio block.
//
// Samples uses ordinary interleaving for stereo:
//
//	[L0, R0, L1, R1, ...]
//
// An odd stereo length contains one final left-only tail sample. The absent
// right sample is silence and still advances the output frame count.
type Block struct {
	// ID is an optional stable source identity. Empty IDs are reported by index.
	ID string

	// Channels is 1 for mono and 2 for interleaved stereo.
	Channels int

	// StartFrame places the block on the common output timeline. Zero is the
	// default for blocks that begin at the same frame.
	StartFrame int

	// Samples contains signed little-endian-independent int16 values already
	// decoded by the caller. The package operates on PCM sample values.
	Samples []int16
}

// AudioBlock is the descriptive alias for callers that prefer that name.
type AudioBlock = Block

// MissingChannel describes a channel that has no source sample in a tail frame.
type MissingChannel struct {
	Frame   int     `json:"frame"`
	Channel Channel `json:"channel"`
	Reason  string  `json:"reason"`
}

// BlockReport contains the valid-frame count and exact source/output ranges
// for one input block. All ranges are zero-based and half-open.
type BlockReport struct {
	Index int    `json:"index"`
	ID    string `json:"id"`

	Channels   int `json:"channels"`
	StartFrame int `json:"start_frame"`

	SourceSampleCount int `json:"source_sample_count"`
	SourceFrameCount  int `json:"source_frame_count"`

	// SourceSampleRange is [0, len(Block.Samples)) in interleaved sample indices.
	SourceSampleRange [2]int `json:"source_sample_range"`
	// SourceByteRange is the corresponding PCM16 byte range [0, 2*n).
	SourceByteRange [2]int `json:"source_byte_range"`
	// SourceFrameRange is the block-local frame interval [0, SourceFrameCount).
	SourceFrameRange [2]int `json:"source_frame_range"`
	// OutputFrameRange is the block interval on the common timeline.
	OutputFrameRange [2]int `json:"output_frame_range"`

	TailKind        string           `json:"tail_kind"`
	TrailingSamples int              `json:"trailing_samples"`
	MissingChannels []MissingChannel `json:"missing_channels"`
}

// Result is the columnar output of Mix.
//
// PCM is interleaved signed PCM16 with length 2*FrameCount. ChannelIdentity
// has the same length and explicitly records Left/Right for every sample.
// ClipMask and RailMask are packed one bit per output sample, in the same
// order as PCM. Bit i is byte i/8 and bit i%8.
type Result struct {
	FrameCount  int `json:"frame_count"`
	SampleCount int `json:"sample_count"`

	PCM             []int16       `json:"pcm"`
	ChannelIdentity []Channel     `json:"channel_identity"`
	ClipMask        []byte        `json:"clip_mask"`
	RailMask        []byte        `json:"rail_mask"`
	ClipSampleCount int           `json:"clip_sample_count"`
	RailSampleCount int           `json:"rail_sample_count"`
	Blocks          []BlockReport `json:"blocks"`

	// TileFrames is the accumulation tile width used by the fast path.
	TileFrames int `json:"tile_frames"`
	// ScratchBytes is the maximum bounded int64 accumulation scratch. It does
	// not include the requested PCM, identity and marker output arrays.
	ScratchBytes int `json:"scratch_bytes"`
}

// Sentinel errors returned for invalid batch descriptions.
var (
	ErrInvalidChannelCount = errors.New("audiomix: block Channels must be 1 (mono) or 2 (interleaved stereo)")
	ErrNegativeStartFrame  = errors.New("audiomix: Block.StartFrame must not be negative")
	ErrFrameRangeOverflow  = errors.New("audiomix: block frame range overflows int")
)

type blockPlan struct {
	block      Block
	frameCount int
	report     BlockReport
}

// ClampPCM16 returns the PCM16 saturation value and whether the exact sum was
// outside the inclusive PCM16 range. -32768 and 32767 are valid rails and do
// not themselves count as overflow clipping.
func ClampPCM16(sum int64) (int16, bool) {
	if sum < PCM16Min {
		return int16(PCM16Min), true
	}
	if sum > PCM16Max {
		return int16(PCM16Max), true
	}
	return int16(sum), false
}

func setBit(mask []byte, sampleIndex int) {
	mask[sampleIndex>>3] |= 1 << uint(sampleIndex&7)
}

func bitSet(mask []byte, sampleIndex int) bool {
	return mask[sampleIndex>>3]&(1<<uint(sampleIndex&7)) != 0
}

func planBlocks(blocks []Block) ([]blockPlan, int, error) {
	plans := make([]blockPlan, 0, len(blocks))
	frameCount := 0

	for index, block := range blocks {
		if block.Channels != 1 && block.Channels != 2 {
			return nil, 0, fmt.Errorf("%w: block %d (%q) has %d channels",
				ErrInvalidChannelCount, index, block.ID, block.Channels)
		}
		if block.StartFrame < 0 {
			return nil, 0, fmt.Errorf("%w: block %d (%q)",
				ErrNegativeStartFrame, index, block.ID)
		}

		sampleCount := len(block.Samples)
		frames := sampleCount
		tailKind := "mono_samples"
		trailingSamples := 0
		var missing []MissingChannel

		if block.Channels == 2 {
			frames = (sampleCount + 1) / 2
			switch {
			case sampleCount == 0:
				tailKind = "empty"
			case sampleCount%2 == 1:
				tailKind = "stereo_odd_left_tail"
				trailingSamples = 1
				tailFrame := block.StartFrame + frames - 1
				missing = []MissingChannel{{
					Frame:   tailFrame,
					Channel: Right,
					Reason:  "odd interleaved sample count leaves the right tail sample absent",
				}}
			default:
				tailKind = "stereo_complete_pairs"
			}
		} else if sampleCount == 0 {
			tailKind = "empty"
		}

		if frames > math.MaxInt-block.StartFrame {
			return nil, 0, fmt.Errorf("%w: block %d (%q)",
				ErrFrameRangeOverflow, index, block.ID)
		}
		endFrame := block.StartFrame + frames
		if endFrame > frameCount {
			frameCount = endFrame
		}

		report := BlockReport{
			Index:             index,
			ID:                block.ID,
			Channels:          block.Channels,
			StartFrame:        block.StartFrame,
			SourceSampleCount: sampleCount,
			SourceFrameCount:  frames,
			SourceSampleRange: [2]int{0, sampleCount},
			SourceByteRange:   [2]int{0, sampleCount * 2},
			SourceFrameRange:  [2]int{0, frames},
			OutputFrameRange:  [2]int{block.StartFrame, endFrame},
			TailKind:          tailKind,
			TrailingSamples:   trailingSamples,
			MissingChannels:   missing,
		}
		plans = append(plans, blockPlan{
			block:      block,
			frameCount: frames,
			report:     report,
		})
	}

	return plans, frameCount, nil
}

// Mix mixes one complete batch using bounded tiled int64 accumulation.
// It is the optimized path and returns columnar outputs plus compact masks.
func Mix(blocks []Block) (*Result, error) {
	return MixWithTileFrames(blocks, DefaultTileFrames)
}

// MixBatch is an explicit alias for Mix.
func MixBatch(blocks []Block) (*Result, error) {
	return Mix(blocks)
}

// MixWithTileFrames uses the supplied accumulation tile width. A non-positive
// width selects DefaultTileFrames. The tile only bounds temporary accumulator
// storage and does not change the result.
func MixWithTileFrames(blocks []Block, tileFrames int) (*Result, error) {
	if tileFrames <= 0 {
		tileFrames = DefaultTileFrames
	}

	plans, frames, err := planBlocks(blocks)
	if err != nil {
		return nil, err
	}

	sampleCount := frames * 2
	pcm := make([]int16, sampleCount)
	identity := make([]Channel, sampleCount)
	for sampleIndex := range identity {
		identity[sampleIndex] = Channel(sampleIndex & 1)
	}

	maskBytes := (sampleCount + 7) / 8
	clipMask := make([]byte, maskBytes)
	railMask := make([]byte, maskBytes)
	clipCount := 0
	railCount := 0

	scratchBytes := 0
	var accumulators []int64
	if frames > 0 {
		tileCapacity := min(tileFrames, frames)
		accumulators = make([]int64, 2*tileCapacity)
		scratchBytes = len(accumulators) * 8
	}

	for tileStart := 0; tileStart < frames; tileStart += tileFrames {
		tileLength := min(tileFrames, frames-tileStart)
		clear(accumulators[:2*tileLength])

		for _, plan := range plans {
			block := plan.block
			blockEnd := block.StartFrame + plan.frameCount
			firstFrame := max(tileStart, block.StartFrame)
			lastFrame := min(tileStart+tileLength, blockEnd)
			if firstFrame >= lastFrame {
				continue
			}

			for frame := firstFrame; frame < lastFrame; frame++ {
				localFrame := frame - block.StartFrame
				accumulatorBase := 2 * (frame - tileStart)

				if block.Channels == 1 {
					value := int64(block.Samples[localFrame])
					accumulators[accumulatorBase] += value
					accumulators[accumulatorBase+1] += value
					continue
				}

				leftIndex := 2 * localFrame
				if leftIndex < len(block.Samples) {
					accumulators[accumulatorBase] += int64(block.Samples[leftIndex])
				}
				rightIndex := leftIndex + 1
				if rightIndex < len(block.Samples) {
					accumulators[accumulatorBase+1] += int64(block.Samples[rightIndex])
				}
			}
		}

		for tileFrame := 0; tileFrame < tileLength; tileFrame++ {
			frame := tileStart + tileFrame
			accumulatorBase := 2 * tileFrame
			for channel := Left; channel <= Right; channel++ {
				sum := accumulators[accumulatorBase+int(channel)]
				value, clipped := ClampPCM16(sum)
				sampleIndex := 2*frame + int(channel)
				pcm[sampleIndex] = value

				if clipped {
					setBit(clipMask, sampleIndex)
					clipCount++
				}
				if value == int16(PCM16Min) || value == int16(PCM16Max) {
					setBit(railMask, sampleIndex)
					railCount++
				}
			}
		}
	}

	reports := make([]BlockReport, len(plans))
	for index, plan := range plans {
		reports[index] = plan.report
	}

	return &Result{
		FrameCount:      frames,
		SampleCount:     sampleCount,
		PCM:             pcm,
		ChannelIdentity: identity,
		ClipMask:        clipMask,
		RailMask:        railMask,
		ClipSampleCount: clipCount,
		RailSampleCount: railCount,
		Blocks:          reports,
		TileFrames:      tileFrames,
		ScratchBytes:    scratchBytes,
	}, nil
}

// Clipped reports the packed clipping marker for one interleaved sample index.
func (r *Result) Clipped(sampleIndex int) bool {
	return bitSet(r.ClipMask, sampleIndex)
}

// ClippedAtFrame reports the clipping marker for frame and output channel.
func (r *Result) ClippedAtFrame(frame int, channel Channel) bool {
	return r.Clipped(2*frame + int(channel))
}

// AtRail reports whether the final PCM value is one of the two rails.
func (r *Result) AtRail(sampleIndex int) bool {
	return bitSet(r.RailMask, sampleIndex)
}

// AtRailAtFrame reports the rail/saturation marker for frame and channel.
func (r *Result) AtRailAtFrame(frame int, channel Channel) bool {
	return r.AtRail(2*frame + int(channel))
}

// Sample returns the output PCM value for frame and channel.
func (r *Result) Sample(frame int, channel Channel) int16 {
	return r.PCM[2*frame+int(channel)]
}
