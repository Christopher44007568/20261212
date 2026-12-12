package intervalcoverage

type GlobalReport struct {
	ValidOutcomeCount        int64    `json:"valid_outcome_count"`
	EffectiveOutcomeCount    int64    `json:"effective_outcome_count"`
	HitCount                 int64    `json:"hit_count"`
	MissCount                int64    `json:"miss_count"`
	Coverage                 *float64 `json:"coverage"`
	CoverageRate             *float64 `json:"coverage_rate"`
	CoverageGap              *float64 `json:"coverage_gap"`
	MeetsTarget              *bool    `json:"meets_target"`
	Direction                string   `json:"direction"`
	DirectionLabel           string   `json:"direction_label"`
	MeanWidth                *float64 `json:"mean_width"`
	AverageWidth             *float64 `json:"average_width"`
	UndercoveredSegmentCount int64    `json:"undercovered_segment_count"`
}

type SegmentReport struct {
	SchemaVersion  string  `json:"schema_version"`
	GroupKey       string  `json:"group_key"`
	ModelVersion   string  `json:"model_version"`
	SegmentID      string  `json:"segment_id"`
	TargetCoverage float64 `json:"target_coverage"`
	Status         string  `json:"status"`

	Direction              string  `json:"direction"`
	DirectionLabel         string  `json:"direction_label"`
	CoverageDirection      string  `json:"coverage_direction"`
	UndercoverageDirection *string `json:"undercoverage_direction"`
	MissDirection          string  `json:"miss_direction"`

	PredictionCount       int64 `json:"prediction_count"`
	ValidOutcomeCount     int64 `json:"valid_outcome_count"`
	EffectiveOutcomeCount int64 `json:"effective_outcome_count"`
	MissingOutcomeCount   int64 `json:"missing_outcome_count"`
	HitCount              int64 `json:"hit_count"`
	MissCount             int64 `json:"miss_count"`
	BelowLowerCount       int64 `json:"below_lower_count"`
	AboveUpperCount       int64 `json:"above_upper_count"`

	Coverage     *float64 `json:"coverage"`
	CoverageRate *float64 `json:"coverage_rate"`
	CoverageGap  *float64 `json:"coverage_gap"`
	MeetsTarget  *bool    `json:"meets_target"`

	MeanWidth            *float64 `json:"mean_width"`
	AverageWidth         *float64 `json:"average_width"`
	WidthSum             *float64 `json:"width_sum"`
	MinimumWidth         *float64 `json:"minimum_width"`
	MaximumWidth         *float64 `json:"maximum_width"`
	ZeroWidthCount       int64    `json:"zero_width_count"`
	VeryNarrowCount      int64    `json:"very_narrow_interval_count"`
	NarrowWidthThreshold float64  `json:"narrow_width_threshold"`

	DuplicateSampleCount int64 `json:"duplicate_sample_count"`
	DuplicateLabelCount  int64 `json:"duplicate_label_count"`
	TargetVariationCount int64 `json:"target_variation_count"`

	FirstAnomaly *Anomaly `json:"first_anomaly"`
	FirstMiss    *Anomaly `json:"first_miss"`
}

type VersionReport struct {
	ModelVersion             string   `json:"model_version"`
	SegmentCount             int64    `json:"segment_count"`
	PredictionCount          int64    `json:"prediction_count"`
	ValidOutcomeCount        int64    `json:"valid_outcome_count"`
	HitCount                 int64    `json:"hit_count"`
	BelowLowerCount          int64    `json:"below_lower_count"`
	AboveUpperCount          int64    `json:"above_upper_count"`
	WidthSum                 *float64 `json:"width_sum"`
	widthSum                 float64
	Coverage                 *float64         `json:"coverage"`
	MeanWidth                *float64         `json:"mean_width"`
	UndercoveredSegmentCount int64            `json:"undercovered_segment_count"`
	Directions               map[string]int64 `json:"directions"`
}

type UndercoveredGroup struct {
	GroupKey          string   `json:"group_key"`
	ModelVersion      string   `json:"model_version"`
	SegmentID         string   `json:"segment_id"`
	ValidOutcomeCount int64    `json:"valid_outcome_count"`
	Coverage          float64  `json:"coverage"`
	MeanWidth         *float64 `json:"mean_width"`
	MissDirection     string   `json:"miss_direction"`
	FirstAnomaly      *Anomaly `json:"first_anomaly"`
}

type Report struct {
	SchemaVersion      string              `json:"schema_version"`
	TargetCoverage     float64             `json:"target_coverage"`
	ClosedIntervals    bool                `json:"closed_intervals"`
	AuditVerdict       string              `json:"audit_verdict"`
	AuditPassed        bool                `json:"audit_passed"`
	Global             GlobalReport        `json:"global"`
	Segments           []SegmentReport     `json:"segments"`
	Versions           []VersionReport     `json:"versions"`
	UndercoveredGroups []UndercoveredGroup `json:"undercovered_groups"`
	FirstAnomaly       *Anomaly            `json:"first_anomaly"`
	Diagnostics        Diagnostics         `json:"diagnostics"`
}

func directionLabel(direction string) string {
	switch direction {
	case DirectionOver:
		return "过覆盖"
	case DirectionUnder:
		return "欠覆盖"
	case DirectionAtTarget:
		return "覆盖达标"
	case DirectionNoOutcomes:
		return "有预测但无有效结局"
	default:
		return "空段"
	}
}

func classify(hit, effective int64, target float64) (coverage, gap *float64, meets *bool, direction string) {
	if effective == 0 {
		return nil, nil, nil, DirectionEmpty
	}
	coverageValue := float64(hit) / float64(effective)
	gapValue := coverageValue - target
	coverage = &coverageValue
	gap = &gapValue
	meetsValue := coverageValue >= target
	meets = &meetsValue
	switch {
	case coverageValue < target:
		direction = DirectionUnder
	case coverageValue > target:
		direction = DirectionOver
	default:
		direction = DirectionAtTarget
	}
	return coverage, gap, meets, direction
}

func floatPointer(value float64) *float64 { return &value }

func missDirection(group *Group, direction string) string {
	if direction != DirectionUnder && group.HitCount == group.ValidOutcomeCount {
		return MissNone
	}
	if group.BelowLowerCount > 0 && group.AboveUpperCount > 0 {
		return MissMixed
	}
	if group.BelowLowerCount > 0 {
		return MissBelowLower
	}
	if group.AboveUpperCount > 0 {
		return MissAboveUpper
	}
	return MissNone
}

func (a *Auditor) Report() *Report {
	keys := a.SortedGroupKeys()
	segments := make([]SegmentReport, 0, len(keys))
	undercovered := make([]UndercoveredGroup, 0)

	var totalValid, totalHit, totalBelow, totalAbove, totalPrediction int64
	var totalWidth float64
	underSegmentCount := int64(0)
	activeGroups := int64(0)
	var globalFirst *Anomaly
	var globalFirstOrder OrderKey
	hasGlobalFirst := false

	versionAgg := map[string]*VersionReport{}
	versionOrder := []string{}

	for _, key := range keys {
		group := a.groups[key]
		if group.HasRecord {
			activeGroups++
		}

		coverage, gap, meets, direction := classify(group.HitCount, group.ValidOutcomeCount, a.config.TargetCoverage)
		status := StatusComputed
		if group.ValidOutcomeCount == 0 {
			coverage, gap, meets = nil, nil, nil
			if group.PredictionCount == 0 {
				direction = DirectionEmpty
				status = StatusEmptySegment
			} else {
				direction = DirectionNoOutcomes
				status = StatusWaitingOutcomes
			}
		}
		if direction == DirectionUnder {
			underSegmentCount++
		}

		var meanWidth *float64
		if group.ValidOutcomeCount > 0 {
			meanWidth = floatPointer(group.WidthSum / float64(group.ValidOutcomeCount))
		}

		var underDirection *string
		if direction == DirectionUnder {
			value := DirectionUnder
			underDirection = &value
		}

		segment := SegmentReport{
			SchemaVersion:          SchemaVersion,
			GroupKey:               key.String(),
			ModelVersion:           key.ModelVersion,
			SegmentID:              key.SegmentID,
			TargetCoverage:         a.config.TargetCoverage,
			Status:                 status,
			Direction:              direction,
			DirectionLabel:         directionLabel(direction),
			CoverageDirection:      direction,
			UndercoverageDirection: underDirection,
			MissDirection:          missDirection(group, direction),
			PredictionCount:        group.PredictionCount,
			ValidOutcomeCount:      group.ValidOutcomeCount,
			EffectiveOutcomeCount:  group.ValidOutcomeCount,
			MissingOutcomeCount:    group.MissingOutcomeCount,
			HitCount:               group.HitCount,
			MissCount:              group.ValidOutcomeCount - group.HitCount,
			BelowLowerCount:        group.BelowLowerCount,
			AboveUpperCount:        group.AboveUpperCount,
			Coverage:               coverage,
			CoverageRate:           coverage,
			CoverageGap:            gap,
			MeetsTarget:            meets,
			MeanWidth:              meanWidth,
			AverageWidth:           meanWidth,
			ZeroWidthCount:         group.ZeroWidthCount,
			VeryNarrowCount:        group.VeryNarrowCount,
			NarrowWidthThreshold:   a.config.NarrowWidth,
			DuplicateSampleCount:   group.DuplicateSampleCount,
			DuplicateLabelCount:    group.DuplicateLabelCount,
			TargetVariationCount:   group.TargetVariationCount,
			FirstAnomaly:           group.FirstAnomaly,
			FirstMiss:              group.FirstAnomaly,
		}
		if group.ValidOutcomeCount > 0 {
			widthSum := group.WidthSum
			segment.WidthSum = &widthSum
		}
		if group.hasWidthRange {
			segment.MinimumWidth = floatPointer(group.MinWidth)
			segment.MaximumWidth = floatPointer(group.MaxWidth)
		}
		segments = append(segments, segment)

		if direction == DirectionUnder && group.FirstAnomaly != nil && coverage != nil {
			undercovered = append(undercovered, UndercoveredGroup{
				GroupKey:          segment.GroupKey,
				ModelVersion:      segment.ModelVersion,
				SegmentID:         segment.SegmentID,
				ValidOutcomeCount: segment.ValidOutcomeCount,
				Coverage:          *coverage,
				MeanWidth:         meanWidth,
				MissDirection:     segment.MissDirection,
				FirstAnomaly:      group.FirstAnomaly,
			})
		}

		if group.FirstAnomaly != nil && (!hasGlobalFirst || group.FirstOrder.Before(globalFirstOrder)) {
			hasGlobalFirst = true
			globalFirst = group.FirstAnomaly
			globalFirstOrder = group.FirstOrder
		}

		totalPrediction += group.PredictionCount
		totalValid += group.ValidOutcomeCount
		totalHit += group.HitCount
		totalBelow += group.BelowLowerCount
		totalAbove += group.AboveUpperCount
		totalWidth += group.WidthSum

		version := key.ModelVersion
		agg := versionAgg[version]
		if agg == nil {
			agg = &VersionReport{ModelVersion: version, Directions: map[string]int64{}}
			versionAgg[version] = agg
			versionOrder = append(versionOrder, version)
		}
		agg.SegmentCount++
		agg.PredictionCount += group.PredictionCount
		agg.ValidOutcomeCount += group.ValidOutcomeCount
		agg.HitCount += group.HitCount
		agg.BelowLowerCount += group.BelowLowerCount
		agg.AboveUpperCount += group.AboveUpperCount
		agg.widthSum += group.WidthSum
		agg.Directions[direction]++
		if direction == DirectionUnder {
			agg.UndercoveredSegmentCount++
		}
	}

	sortStringsNatural(versionOrder)
	versions := make([]VersionReport, 0, len(versionOrder))
	for _, version := range versionOrder {
		agg := versionAgg[version]
		if agg.ValidOutcomeCount > 0 {
			coverage, _, _, _ := classify(agg.HitCount, agg.ValidOutcomeCount, a.config.TargetCoverage)
			agg.Coverage = coverage
			widthSum := agg.widthSum
			agg.WidthSum = &widthSum
			agg.MeanWidth = floatPointer(agg.widthSum / float64(agg.ValidOutcomeCount))
		}
		versions = append(versions, *agg)
	}

	globalCoverage, globalGap, globalMeets, globalDirection := classify(totalHit, totalValid, a.config.TargetCoverage)
	var globalMean *float64
	if totalValid > 0 {
		globalMean = floatPointer(totalWidth / float64(totalValid))
	}

	verdict := "pass"
	passed := true
	if totalValid == 0 {
		verdict = "insufficient_evidence"
		passed = false
	}
	for _, segment := range segments {
		if segment.Direction == DirectionUnder {
			verdict = "fail"
			passed = false
			break
		}
	}
	if verdict == "pass" && globalDirection == DirectionUnder {
		verdict = "fail"
		passed = false
	}

	diagnostics := a.diagnostics
	diagnostics.UnresolvedPredictionCount = int64(len(a.pendingPredictions))
	diagnostics.UnmatchedPendingLabelCount = int64(len(a.pendingLabels)) + a.diagnostics.UnmatchedPendingLabelCount
	diagnostics.ActiveSegmentGroupCount = activeGroups
	retainedIdentities := int64(0)
	for _, group := range a.groups {
		retainedIdentities += int64(len(group.seenSamples))
	}
	diagnostics.RetainedSampleIdentityCount = retainedIdentities
	if diagnostics.InputErrors == nil {
		diagnostics.InputErrors = []string{}
	}
	if diagnostics.Warnings == nil {
		diagnostics.Warnings = []string{}
	}

	return &Report{
		SchemaVersion:   SchemaVersion,
		TargetCoverage:  a.config.TargetCoverage,
		ClosedIntervals: true,
		AuditVerdict:    verdict,
		AuditPassed:     passed,
		Global: GlobalReport{
			ValidOutcomeCount:        totalValid,
			EffectiveOutcomeCount:    totalValid,
			HitCount:                 totalHit,
			MissCount:                totalValid - totalHit,
			Coverage:                 globalCoverage,
			CoverageRate:             globalCoverage,
			CoverageGap:              globalGap,
			MeetsTarget:              globalMeets,
			Direction:                globalDirection,
			DirectionLabel:           directionLabel(globalDirection),
			MeanWidth:                globalMean,
			AverageWidth:             globalMean,
			UndercoveredSegmentCount: underSegmentCount,
		},
		Segments:           segments,
		Versions:           versions,
		UndercoveredGroups: undercovered,
		FirstAnomaly:       globalFirst,
		Diagnostics:        diagnostics,
	}
}
