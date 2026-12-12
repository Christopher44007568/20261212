package intervalcoverage

import (
	"fmt"
	"math/big"
	"strings"
)

const (
	SchemaVersion = "grouped-interval-coverage-audit/1.0"

	DefaultTargetCoverage = 0.9
	DefaultNarrowWidth    = 1e-12
	Unversioned           = "unversioned"
	Unsegmented           = "unsegmented"

	DirectionOver       = "over"
	DirectionUnder      = "under"
	DirectionAtTarget   = "at_target"
	DirectionEmpty      = "empty"
	DirectionNoOutcomes = "no_valid_outcomes"

	MissBelowLower = "below_lower"
	MissAboveUpper = "above_upper"
	MissNone       = "none"
	MissMixed      = "mixed"

	StatusComputed        = "computed"
	StatusEmptySegment    = "empty_segment"
	StatusMissingOutcomes = "missing_outcomes"
	StatusWaitingOutcomes = "waiting_for_outcomes"
)

// Config controls audit thresholds and deterministic empty groups.
type Config struct {
	TargetCoverage   float64
	TargetExact      *big.Rat
	NarrowWidth      float64
	NarrowWidthExact *big.Rat
	KnownGroups      []GroupKey
	FrozenVersions   map[string]bool
	Strict           bool
	MaxInputErrors   int
}

func DefaultConfig() Config {
	target, _ := new(big.Rat).SetString("0.9")
	narrow, _ := new(big.Rat).SetString("1e-12")
	return Config{
		TargetCoverage:   DefaultTargetCoverage,
		TargetExact:      target,
		NarrowWidth:      DefaultNarrowWidth,
		NarrowWidthExact: narrow,
		FrozenVersions:   map[string]bool{},
		MaxInputErrors:   100,
	}
}

func (c Config) withDefaults() Config {
	if c.TargetExact == nil {
		c.TargetCoverage = DefaultTargetCoverage
		c.TargetExact, _ = new(big.Rat).SetString("0.9")
	}
	if c.NarrowWidthExact == nil {
		c.NarrowWidth = DefaultNarrowWidth
		c.NarrowWidthExact, _ = new(big.Rat).SetString("1e-12")
	}
	if c.FrozenVersions == nil {
		c.FrozenVersions = map[string]bool{}
	}
	if c.MaxInputErrors <= 0 {
		c.MaxInputErrors = 100
	}
	return c
}

// GroupKey is the frozen prediction version plus the stable segment identity.
type GroupKey struct {
	ModelVersion string
	SegmentID    string
}

func (k GroupKey) String() string {
	return normalizeVersion(k.ModelVersion) + "::" + normalizeSegment(k.SegmentID)
}

func normalizeVersion(value string) string {
	value = strings.TrimSpace(value)
	if value == "" {
		return Unversioned
	}
	return value
}

func normalizeSegment(value string) string {
	value = strings.TrimSpace(value)
	if value == "" {
		return Unsegmented
	}
	return value
}

type OrderKey struct {
	HasSequence bool
	Sequence    int64
	Ingestion   int64
}

func (o OrderKey) Before(other OrderKey) bool {
	if o.HasSequence && other.HasSequence {
		if o.Sequence != other.Sequence {
			return o.Sequence < other.Sequence
		}
		return o.Ingestion < other.Ingestion
	}
	if o.HasSequence != other.HasSequence {
		return o.HasSequence
	}
	return o.Ingestion < other.Ingestion
}

type Anomaly struct {
	BoundaryDistance float64 `json:"boundary_distance"`
	Covered          bool    `json:"covered"`
	IngestionIndex   int64   `json:"ingestion_index"`
	Lower            float64 `json:"lower"`
	MissSide         string  `json:"miss_side"`
	ModelVersion     string  `json:"model_version"`
	Outcome          float64 `json:"outcome"`
	RecordID         string  `json:"record_id"`
	SampleID         string  `json:"sample_id"`
	SegmentID        string  `json:"segment_id"`
	Sequence         *int64  `json:"sequence"`
	Upper            float64 `json:"upper"`
	Width            float64 `json:"width"`
}

type Group struct {
	Key       GroupKey
	HasRecord bool
	KnownOnly bool

	PredictionCount      int64
	ValidOutcomeCount    int64
	MissingOutcomeCount  int64
	HitCount             int64
	BelowLowerCount      int64
	AboveUpperCount      int64
	DuplicateSampleCount int64
	DuplicateLabelCount  int64
	VersionMismatchCount int64
	TargetVariationCount int64
	ZeroWidthCount       int64
	VeryNarrowCount      int64

	WidthSum      float64
	widthComp     float64
	MinWidth      float64
	MaxWidth      float64
	hasWidthRange bool
	seenSamples   map[string]struct{}

	FirstAnomaly *Anomaly
	FirstOrder   OrderKey
	hasFirst     bool
}

func newGroup(key GroupKey, knownOnly bool) *Group {
	return &Group{Key: key, KnownOnly: knownOnly, seenSamples: map[string]struct{}{}}
}

type PendingPrediction struct {
	Record Record
	Group  *Group
}

type sampleIdentity struct {
	Version string
	Segment string
	ID      string
}

type identityKey struct {
	Version string
	ID      string
}

type Diagnostics struct {
	ReceivedRecordCount         int64    `json:"received_record_count"`
	PredictionEventCount        int64    `json:"prediction_event_count"`
	LabelEventCount             int64    `json:"label_event_count"`
	VersionEventCount           int64    `json:"version_event_count"`
	DuplicateObservationCount   int64    `json:"duplicate_observation_count"`
	DuplicateLabelCount         int64    `json:"duplicate_label_count"`
	LateLabelMatchedCount       int64    `json:"late_label_matched_count"`
	LateLabelRejectedCount      int64    `json:"late_label_rejected_count"`
	VersionMismatchLabelCount   int64    `json:"version_mismatch_label_count"`
	UnresolvedPredictionCount   int64    `json:"unresolved_prediction_count"`
	UnmatchedPendingLabelCount  int64    `json:"unmatched_pending_label_count"`
	InputErrorCount             int64    `json:"input_error_count"`
	InputErrors                 []string `json:"input_errors"`
	Warnings                    []string `json:"warnings"`
	ActiveSegmentGroupCount     int64    `json:"active_segment_group_count"`
	RetainedSampleIdentityCount int64    `json:"retained_sample_identity_count"`
}

// Auditor is the streaming state machine. Its group map grows with the number
// of active prediction version/segment pairs. Identity indexes retain sample
// IDs and currently unresolved join state needed by duplicate and late labels.
type Auditor struct {
	config Config
	groups map[GroupKey]*Group

	seenLabels map[identityKey]struct{}

	pendingPredictions map[identityKey]*PendingPrediction
	pendingLabels      map[identityKey]Record
	identityGroup      map[string]GroupKey

	currentVersion string
	diagnostics    Diagnostics
}

func NewAuditor(config Config) *Auditor {
	config = config.withDefaults()
	auditor := &Auditor{
		config:             config,
		groups:             map[GroupKey]*Group{},
		seenLabels:         map[identityKey]struct{}{},
		pendingPredictions: map[identityKey]*PendingPrediction{},
		pendingLabels:      map[identityKey]Record{},
		identityGroup:      map[string]GroupKey{},
		diagnostics:        Diagnostics{InputErrors: []string{}, Warnings: []string{}},
	}
	for _, known := range config.KnownGroups {
		key := GroupKey{ModelVersion: normalizeVersion(known.ModelVersion), SegmentID: normalizeSegment(known.SegmentID)}
		if _, exists := auditor.groups[key]; !exists {
			auditor.groups[key] = newGroup(key, true)
		}
	}
	return auditor
}

func (a *Auditor) Config() Config { return a.config }

func (a *Auditor) AddJSONLine(line []byte, ingestionIndex int64, source string) error {
	record, err := ParseJSONLine(line)
	if err != nil {
		a.addInputError(fmt.Sprintf("%s:%d %v", source, ingestionIndex+1, err))
		if a.config.Strict {
			return err
		}
		return nil
	}
	record.IngestionIndex = ingestionIndex
	return a.AddRecord(record)
}

func (a *Auditor) AddRecord(record Record) error {
	a.diagnostics.ReceivedRecordCount++

	if isVersionEvent(record) {
		a.diagnostics.VersionEventCount++
		if record.ToVersion != "" {
			a.currentVersion = normalizeVersion(record.ToVersion)
		}
		return nil
	}

	if record.HasLower && record.HasUpper {
		a.diagnostics.PredictionEventCount++
		return a.addPrediction(record)
	}
	if record.HasOutcome || isLabelEvent(record) {
		a.diagnostics.LabelEventCount++
		return a.addLabel(record)
	}

	message := fmt.Sprintf("record %d has neither a valid interval nor an outcome", record.IngestionIndex+1)
	a.addInputError(message)
	if a.config.Strict {
		return fmt.Errorf("%s", message)
	}
	return nil
}

func isVersionEvent(record Record) bool {
	if record.FromVersion != "" || record.ToVersion != "" {
		return true
	}
	switch record.EventType {
	case "version", "modelversion", "versionswitch", "version_switch", "modelversionswitch", "switch":
		return true
	default:
		return false
	}
}

func isLabelEvent(record Record) bool {
	switch record.EventType {
	case "label", "labels", "outcome", "outcomes", "groundtruth", "ground_truth", "actual", "result", "feedback", "late_label":
		return true
	default:
		return false
	}
}

func (a *Auditor) groupForKey(key GroupKey, markRecord bool) *Group {
	key.ModelVersion = normalizeVersion(key.ModelVersion)
	key.SegmentID = normalizeSegment(key.SegmentID)
	group, exists := a.groups[key]
	if !exists {
		group = newGroup(key, false)
		a.groups[key] = group
	}
	if markRecord {
		group.HasRecord = true
		group.KnownOnly = false
	}
	return group
}

func (a *Auditor) addPrediction(record Record) error {
	version := strings.TrimSpace(record.ModelVersion)
	if version == "" {
		version = a.currentVersion
	}
	version = normalizeVersion(version)
	segment := normalizeSegment(record.SegmentID)
	key := GroupKey{ModelVersion: version, SegmentID: segment}
	identity := record.Identity()

	group := a.groupForKey(key, true)

	if identity != "" {
		if _, duplicated := group.seenSamples[identity]; duplicated {
			group.DuplicateSampleCount++
			a.diagnostics.DuplicateObservationCount++
			return nil
		}
		group.seenSamples[identity] = struct{}{}
	}

	group.PredictionCount++

	if record.Lower.Float > record.Upper.Float {
		err := fmt.Errorf("record %d has reversed interval [%v, %v]", record.IngestionIndex+1, record.Lower.Float, record.Upper.Float)
		a.addInputError(err.Error())
		if a.config.Strict {
			return err
		}
		return nil
	}

	matchKey := identityKey{Version: version, ID: identity}
	if record.HasOutcome {
		a.applyOutcome(group, record, record.Outcome, record.Order())
		// A label can arrive before a prediction that carries its own inline
		// outcome. Consume the early label so it is not reported unmatched.
		if identity != "" && len(a.pendingLabels) > 0 {
			if pendingLabel, ok := a.takePendingLabel(version, identity); ok {
				a.diagnostics.LateLabelMatchedCount++
				_ = pendingLabel
			}
		}
		return nil
	}

	group.MissingOutcomeCount++
	if identity != "" {
		a.identityGroup[identity] = key
		if pendingLabel, ok := a.takePendingLabel(version, identity); ok {
			group.MissingOutcomeCount--
			a.diagnostics.LateLabelMatchedCount++
			if pendingLabel.HasOutcome {
				a.applyOutcome(group, record, pendingLabel.Outcome, record.Order())
			}
			return nil
		}
		a.pendingPredictions[matchKey] = &PendingPrediction{Record: record, Group: group}
	}
	return nil
}

func (a *Auditor) addLabel(record Record) error {
	identity := record.Identity()
	version := strings.TrimSpace(record.ModelVersion)
	matchKey := identityKey{Version: version, ID: identity}

	if identity == "" {
		a.diagnostics.UnmatchedPendingLabelCount++
		a.addWarning(fmt.Sprintf("label at ingestion %d has no identity", record.IngestionIndex+1))
		return nil
	}
	if !record.HasOutcome {
		a.addWarning(fmt.Sprintf("label %s at ingestion %d has no numeric outcome", identity, record.IngestionIndex+1))
		return nil
	}

	if _, repeated := a.seenLabels[matchKey]; repeated {
		a.diagnostics.DuplicateLabelCount++
		if candidate, ok := a.identityGroup[identity]; ok && candidate.ModelVersion == version {
			a.groups[candidate].DuplicateLabelCount++
		}
		return nil
	}
	a.seenLabels[matchKey] = struct{}{}

	if pending, ok := a.pendingPredictions[matchKey]; ok {
		delete(a.pendingPredictions, matchKey)
		pending.Group.MissingOutcomeCount--
		a.diagnostics.LateLabelMatchedCount++
		a.applyOutcome(pending.Group, pending.Record, record.Outcome, pending.Record.Order())
		return nil
	}

	if candidate, ok := a.identityGroup[identity]; ok {
		if version != "" && candidate.ModelVersion != normalizeVersion(version) {
			a.diagnostics.VersionMismatchLabelCount++
			a.diagnostics.UnmatchedPendingLabelCount++
			a.groups[candidate].VersionMismatchCount++
			a.addWarning(fmt.Sprintf("label %s version %q does not match prediction version %q", identity, version, candidate.ModelVersion))
			return nil
		}
		pendingKey := identityKey{Version: candidate.ModelVersion, ID: identity}
		if pending, ok := a.pendingPredictions[pendingKey]; ok {
			delete(a.pendingPredictions, pendingKey)
			pending.Group.MissingOutcomeCount--
			a.diagnostics.LateLabelMatchedCount++
			a.applyOutcome(pending.Group, pending.Record, record.Outcome, pending.Record.Order())
			return nil
		}
		a.diagnostics.DuplicateLabelCount++
		a.groups[candidate].DuplicateLabelCount++
		return nil
	}

	if version != "" && a.config.FrozenVersions[normalizeVersion(version)] {
		a.diagnostics.LateLabelRejectedCount++
		a.addWarning(fmt.Sprintf("late label %s rejected for frozen version %q", identity, normalizeVersion(version)))
		return nil
	}

	a.pendingLabels[matchKey] = record
	return nil
}

// takePendingLabel finds a label for the prediction version. A label without
// an explicit version is identity-only and may join the prediction's frozen
// version.
func (a *Auditor) takePendingLabel(version, identity string) (Record, bool) {
	keys := []identityKey{{Version: version, ID: identity}}
	if version != "" {
		keys = append(keys, identityKey{Version: "", ID: identity})
	}
	for _, key := range keys {
		if label, ok := a.pendingLabels[key]; ok {
			delete(a.pendingLabels, key)
			return label, true
		}
	}
	return Record{}, false
}

func (a *Auditor) applyOutcome(group *Group, prediction Record, outcome Number, order OrderKey) {
	group.ValidOutcomeCount++
	lower := prediction.Lower.Float
	upper := prediction.Upper.Float
	width := upper - lower

	// Kahan summation keeps long decimal-width streams stable without storing
	// one arbitrary-precision value per record.
	y := width - group.widthComp
	total := group.WidthSum + y
	group.widthComp = (total - group.WidthSum) - y
	group.WidthSum = total

	if !group.hasWidthRange || width < group.MinWidth {
		group.MinWidth = width
	}
	if !group.hasWidthRange || width > group.MaxWidth {
		group.MaxWidth = width
	}
	group.hasWidthRange = true

	switch {
	case width == 0:
		group.ZeroWidthCount++
	case width > 0 && width <= a.config.NarrowWidth:
		group.VeryNarrowCount++
	}

	covered := outcome.Float >= lower && outcome.Float <= upper
	if covered {
		group.HitCount++
		return
	}

	side := MissAboveUpper
	distance := outcome.Float - upper
	if outcome.Float < lower {
		side = MissBelowLower
		distance = lower - outcome.Float
		group.BelowLowerCount++
	} else {
		group.AboveUpperCount++
	}

	if !group.hasFirst || order.Before(group.FirstOrder) {
		group.hasFirst = true
		group.FirstOrder = order
		sequence := prediction.Sequence
		group.FirstAnomaly = &Anomaly{
			BoundaryDistance: distance,
			Covered:          false,
			IngestionIndex:   prediction.IngestionIndex,
			Lower:            lower,
			MissSide:         side,
			ModelVersion:     group.Key.ModelVersion,
			Outcome:          outcome.Float,
			RecordID:         prediction.RecordID,
			SampleID:         prediction.Identity(),
			SegmentID:        group.Key.SegmentID,
			Sequence:         sequence,
			Upper:            upper,
			Width:            width,
		}
	}
}

func (a *Auditor) addInputError(message string) {
	a.diagnostics.InputErrorCount++
	if len(a.diagnostics.InputErrors) < a.config.MaxInputErrors {
		a.diagnostics.InputErrors = append(a.diagnostics.InputErrors, message)
	}
}

func (a *Auditor) addWarning(message string) {
	if len(a.diagnostics.Warnings) < a.config.MaxInputErrors {
		a.diagnostics.Warnings = append(a.diagnostics.Warnings, message)
	}
}

// SortedGroupKeys returns deterministic natural segment order followed by
// natural version order.
func (a *Auditor) SortedGroupKeys() []GroupKey {
	keys := make([]GroupKey, 0, len(a.groups))
	for key := range a.groups {
		keys = append(keys, key)
	}
	sortGroupKeys(keys)
	return keys
}
