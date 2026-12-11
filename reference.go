package audiomix

// SampleRecord is one output sample in the readable per-sample reference
// representation. The reference deliberately walks frame, channel and block
// in that order and is the differential oracle for Mix.
type SampleRecord struct {
	Frame   int     `json:"frame"`
	Channel Channel `json:"channel"`
	Sample  int16   `json:"sample"`
	Clipped bool    `json:"clipped"`
	AtRail  bool    `json:"at_rail"`
}

// ReferenceResult contains one record for every output sample plus the same
// block range reports as the fast path.
type ReferenceResult struct {
	FrameCount  int            `json:"frame_count"`
	SampleCount int            `json:"sample_count"`
	Samples     []SampleRecord `json:"samples"`
	Blocks      []BlockReport  `json:"blocks"`
}

// ReferenceMix is the straightforward sample-by-sample reference path.
//
// For every output frame and channel it visits every block, maps the source
// sample with the block's mono/stereo layout, sums exact int64 values, clamps
// once and records the overflow and rail state. It has no mutable package-level
// state, so repeated calls and calls separated by empty batches are identical.
func ReferenceMix(blocks []Block) (*ReferenceResult, error) {
	plans, frames, err := planBlocks(blocks)
	if err != nil {
		return nil, err
	}

	sampleCount := frames * 2
	records := make([]SampleRecord, 0, sampleCount)

	for frame := 0; frame < frames; frame++ {
		for channel := Left; channel <= Right; channel++ {
			var sum int64

			for _, plan := range plans {
				block := plan.block
				blockEnd := block.StartFrame + plan.frameCount
				if frame < block.StartFrame || frame >= blockEnd {
					continue
				}

				localFrame := frame - block.StartFrame
				if block.Channels == 1 {
					sum += int64(block.Samples[localFrame])
					continue
				}

				sourceIndex := 2*localFrame + int(channel)
				if sourceIndex < len(block.Samples) {
					sum += int64(block.Samples[sourceIndex])
				}
			}

			value, clipped := ClampPCM16(sum)
			records = append(records, SampleRecord{
				Frame:   frame,
				Channel: channel,
				Sample:  value,
				Clipped: clipped,
				AtRail:  value == int16(PCM16Min) || value == int16(PCM16Max),
			})
		}
	}

	reports := make([]BlockReport, len(plans))
	for index, plan := range plans {
		reports[index] = plan.report
	}

	return &ReferenceResult{
		FrameCount:  frames,
		SampleCount: sampleCount,
		Samples:     records,
		Blocks:      reports,
	}, nil
}

// ReferenceSampleSources returns the exact source coordinates contributing to
// one output sample. It is useful in tests and callers that need a per-sample
// source range audit beyond the block-level ranges.
func ReferenceSampleSources(blocks []Block, frame int, channel Channel) ([]SourceRef, error) {
	plans, frames, err := planBlocks(blocks)
	if err != nil {
		return nil, err
	}
	if frame < 0 || frame >= frames || !channel.Valid() {
		return nil, ErrFrameRangeOverflow
	}

	refs := make([]SourceRef, 0, len(plans))
	for blockIndex, plan := range plans {
		block := plan.block
		blockEnd := block.StartFrame + plan.frameCount
		if frame < block.StartFrame || frame >= blockEnd {
			continue
		}

		localFrame := frame - block.StartFrame
		if block.Channels == 1 {
			sourceIndex := localFrame
			if sourceIndex >= len(block.Samples) {
				continue
			}
			refs = append(refs, SourceRef{
				BlockIndex:        blockIndex,
				BlockID:           block.ID,
				OutputFrame:       frame,
				OutputChannel:     channel,
				SourceChannel:     SourceMono,
				SourceSampleIndex: sourceIndex,
				SourceFrame:       localFrame,
				SourceSampleRange: [2]int{sourceIndex, sourceIndex + 1},
			})
			continue
		}

		sourceChannel := SourceLeft
		sourceIndex := 2 * localFrame
		if channel == Right {
			sourceChannel = SourceRight
			sourceIndex++
		}
		if sourceIndex >= len(block.Samples) {
			// Odd stereo tail: the left sample exists, the right source is
			// absent and the mixer contributes digital silence.
			if channel == Right && localFrame == plan.frameCount-1 && len(block.Samples)%2 == 1 {
				refs = append(refs, SourceRef{
					BlockIndex:        blockIndex,
					BlockID:           block.ID,
					OutputFrame:       frame,
					OutputChannel:     channel,
					SourceChannel:     SourceMissingRight,
					SourceSampleIndex: -1,
					SourceFrame:       localFrame,
					SourceSampleRange: [2]int{-1, -1},
				})
			}
			continue
		}

		refs = append(refs, SourceRef{
			BlockIndex:        blockIndex,
			BlockID:           block.ID,
			OutputFrame:       frame,
			OutputChannel:     channel,
			SourceChannel:     sourceChannel,
			SourceSampleIndex: sourceIndex,
			SourceFrame:       localFrame,
			SourceSampleRange: [2]int{sourceIndex, sourceIndex + 1},
		})
	}

	return refs, nil
}

// SourceRef is one source-to-output sample mapping with a half-open source
// sample range of length one.
type SourceRef struct {
	BlockIndex        int           `json:"block_index"`
	BlockID           string        `json:"block_id"`
	OutputFrame       int           `json:"output_frame"`
	OutputChannel     Channel       `json:"output_channel"`
	SourceChannel     SourceChannel `json:"source_channel"`
	SourceSampleIndex int           `json:"source_sample_index"`
	SourceFrame       int           `json:"source_frame"`
	SourceSampleRange [2]int        `json:"source_sample_range"`
}
