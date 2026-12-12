package intervalcoverage

import (
	"encoding/json"
	"math/rand"
	"strings"
	"testing"
)

func runLines(t *testing.T, lines []string, config Config) *Report {
	t.Helper()
	if config.MaxInputErrors == 0 {
		config = DefaultConfig()
	}
	auditor := NewAuditor(config)
	for index, line := range lines {
		if err := auditor.AddJSONLine([]byte(line), int64(index), "test.jsonl"); err != nil {
			t.Fatalf("line %d returned error: %v\n%s", index+1, err, line)
		}
	}
	report := auditor.Report()
	if report.Diagnostics.InputErrorCount != 0 {
		t.Fatalf("unexpected input errors: %#v", report.Diagnostics.InputErrors)
	}
	return report
}

func line(value map[string]any) string {
	data, err := json.Marshal(value)
	if err != nil {
		panic(err)
	}
	return string(data)
}

func segmentByKey(t *testing.T, report *Report, key string) SegmentReport {
	t.Helper()
	for _, segment := range report.Segments {
		if segment.GroupKey == key {
			return segment
		}
	}
	t.Fatalf("segment %q not found in %d segments", key, len(report.Segments))
	return SegmentReport{}
}

func TestSmokeCoverageAndFirstAnomaly(t *testing.T) {
	lines := []string{
		line(map[string]any{"sequence": 1, "sample_id": "s1", "segment_id": "head", "model_version": "v2", "lower": 0, "upper": 2, "outcome": 1}),
		line(map[string]any{"sequence": 2, "sample_id": "s2", "segment_id": "tail", "model_version": "v2", "lower": 0, "upper": 1, "outcome": 5}),
		line(map[string]any{"sequence": 3, "sample_id": "s3", "segment_id": "tail", "model_version": "v2", "lower": 0, "upper": 1, "outcome": 0}),
		line(map[string]any{"sequence": 4, "sample_id": "s4", "segment_id": "tail", "model_version": "v2", "lower": 0, "upper": 1, "outcome": 1}),
		line(map[string]any{"sequence": 5, "sample_id": "s5", "segment_id": "narrow", "model_version": "v2", "lower": 0, "upper": 0, "outcome": 0}),
	}
	report := runLines(t, lines, DefaultConfig())

	if report.Global.Coverage == nil || *report.Global.Coverage != 0.8 {
		t.Fatalf("global coverage = %v, want 0.8", report.Global.Coverage)
	}
	if report.Global.Direction != DirectionUnder || report.AuditVerdict != "fail" || report.AuditPassed {
		t.Fatalf("global direction=%s verdict=%s passed=%v", report.Global.Direction, report.AuditVerdict, report.AuditPassed)
	}

	tail := segmentByKey(t, report, "v2::tail")
	if tail.EffectiveOutcomeCount != 3 || tail.HitCount != 2 || tail.MissCount != 1 {
		t.Fatalf("tail counts = effective %d hit %d miss %d", tail.EffectiveOutcomeCount, tail.HitCount, tail.MissCount)
	}
	if tail.Coverage == nil || *tail.Coverage != 2.0/3.0 || tail.Direction != DirectionUnder {
		t.Fatalf("tail coverage=%v direction=%s", tail.Coverage, tail.Direction)
	}
	if tail.FirstAnomaly == nil || tail.FirstAnomaly.SampleID != "s2" || tail.FirstAnomaly.Sequence == nil || *tail.FirstAnomaly.Sequence != 2 {
		t.Fatalf("unexpected first anomaly: %#v", tail.FirstAnomaly)
	}
	if tail.FirstAnomaly.IngestionIndex != 1 || tail.FirstAnomaly.MissSide != MissAboveUpper || tail.FirstAnomaly.BoundaryDistance != 4 {
		t.Fatalf("unexpected anomaly ordering/distance: %#v", tail.FirstAnomaly)
	}

	narrow := segmentByKey(t, report, "v2::narrow")
	if narrow.ZeroWidthCount != 1 || narrow.EffectiveOutcomeCount != 1 || narrow.FirstAnomaly != nil {
		t.Fatalf("zero-width sample was not retained correctly: %#v", narrow)
	}
	if len(report.UndercoveredGroups) != 1 || report.UndercoveredGroups[0].GroupKey != "v2::tail" {
		t.Fatalf("undercovered groups = %#v", report.UndercoveredGroups)
	}
}

func TestGlobalCoverageNormalButTailSegmentFails(t *testing.T) {
	rng := rand.New(rand.NewSource(5 - 0074))
	var lines []string
	appendRecord := func(sequence int, version, segment string, lower, upper, outcome float64) {
		lines = append(lines, line(map[string]any{
			"sequence": sequence, "sample_id": string(rune('a'+sequence%26)) + "-" + itoa(sequence),
			"segment_id": segment, "model_version": version,
			"lower": lower, "upper": upper, "outcome": outcome,
		}))
	}

	sequence := 0
	for i := 0; i < 100; i++ {
		sequence++
		appendRecord(sequence, "v2", "head", 0, 10, 5)
	}
	var tailMissSequences []int
	for i := 0; i < 20; i++ {
		sequence++
		miss := i < 3
		outcome := 0.5
		if miss {
			outcome = 2.5
			tailMissSequences = append(tailMissSequences, sequence)
		}
		appendRecord(sequence, "v2", "long-tail", 0, 1, outcome)
	}
	rng.Shuffle(len(lines), func(i, j int) { lines[i], lines[j] = lines[j], lines[i] })

	report := runLines(t, lines, DefaultConfig())
	if report.Global.Coverage == nil || *report.Global.Coverage < 0.97 {
		t.Fatalf("global coverage = %v, want normal aggregate", report.Global.Coverage)
	}
	if report.Global.MeetsTarget == nil || !*report.Global.MeetsTarget {
		t.Fatalf("global target should pass: %#v", report.Global)
	}
	tail := segmentByKey(t, report, "v2::long-tail")
	if tail.Coverage == nil || *tail.Coverage != 0.85 || tail.Direction != DirectionUnder || tail.MeetsTarget == nil || *tail.MeetsTarget {
		t.Fatalf("tail should be undercovered: %#v", tail)
	}
	if report.AuditVerdict != "fail" || report.AuditPassed {
		t.Fatalf("segment failure must fail audit even when global passes")
	}
	if tail.FirstAnomaly == nil || *tail.FirstAnomaly.Sequence != int64(tailMissSequences[0]) {
		t.Fatalf("first tail miss should use canonical sequence %v, got %#v", tailMissSequences, tail.FirstAnomaly)
	}
}

func TestShuffledPhysicalOrderDoesNotChangeCanonicalFirst(t *testing.T) {
	ordered := []string{
		line(map[string]any{"sequence": 10, "sample_id": "a", "segment_id": "s", "model_version": "v1", "lower": 0, "upper": 1, "outcome": 0}),
		line(map[string]any{"sequence": 20, "sample_id": "b", "segment_id": "s", "model_version": "v1", "lower": 0, "upper": 1, "outcome": 9}),
		line(map[string]any{"sequence": 30, "sample_id": "c", "segment_id": "s", "model_version": "v1", "lower": 0, "upper": 1, "outcome": 0}),
	}
	shuffled := []string{ordered[2], ordered[0], ordered[1]}
	report := runLines(t, shuffled, DefaultConfig())
	segment := segmentByKey(t, report, "v1::s")
	if segment.FirstAnomaly == nil || segment.FirstAnomaly.SampleID != "b" || *segment.FirstAnomaly.Sequence != 20 {
		t.Fatalf("canonical first anomaly wrong: %#v", segment.FirstAnomaly)
	}
	if segment.FirstAnomaly.IngestionIndex != 2 {
		t.Fatalf("ingestion index = %d, want physical position 2", segment.FirstAnomaly.IngestionIndex)
	}
	_ = runLines(t, ordered, DefaultConfig())
}

func TestLateLabelsBeforeAndAfterPredictionsAndVersionCheck(t *testing.T) {
	lines := []string{
		line(map[string]any{"event_type": "label", "sample_id": "early", "model_version": "v1", "outcome": 5}),
		line(map[string]any{"sequence": 1, "sample_id": "early", "segment_id": "tail", "model_version": "v1", "lower": 0, "upper": 1}),
		line(map[string]any{"sequence": 2, "sample_id": "p1", "segment_id": "tail", "model_version": "v2", "lower": 0, "upper": 1}),
		line(map[string]any{"sequence": 3, "sample_id": "p2", "segment_id": "tail", "model_version": "v2", "lower": 0, "upper": 1}),
		line(map[string]any{"event_type": "label", "sample_id": "p1", "model_version": "v2", "outcome": 0}),
		line(map[string]any{"event_type": "label", "sample_id": "p2", "model_version": "v2", "outcome": 5}),
	}
	report := runLines(t, lines, DefaultConfig())
	if report.Diagnostics.LateLabelMatchedCount != 3 || report.Diagnostics.UnresolvedPredictionCount != 0 || report.Diagnostics.UnmatchedPendingLabelCount != 0 {
		t.Fatalf("join diagnostics = %#v", report.Diagnostics)
	}
	v1 := segmentByKey(t, report, "v1::tail")
	if v1.EffectiveOutcomeCount != 1 || v1.FirstAnomaly == nil || v1.FirstAnomaly.SampleID != "early" {
		t.Fatalf("early label was not joined: %#v", v1)
	}
	v2 := segmentByKey(t, report, "v2::tail")
	if v2.EffectiveOutcomeCount != 2 || v2.HitCount != 1 || v2.MissCount != 1 || v2.FirstAnomaly.SampleID != "p2" {
		t.Fatalf("late labels not counted correctly: %#v", v2)
	}

	mismatch := []string{
		line(map[string]any{"sequence": 1, "sample_id": "wrong-version", "segment_id": "tail", "model_version": "v2", "lower": 0, "upper": 1}),
		line(map[string]any{"event_type": "label", "sample_id": "wrong-version", "model_version": "v1", "outcome": 5}),
	}
	mismatchReport := runLines(t, mismatch, DefaultConfig())
	if mismatchReport.Diagnostics.VersionMismatchLabelCount != 1 || mismatchReport.Diagnostics.UnresolvedPredictionCount != 1 || mismatchReport.Diagnostics.UnmatchedPendingLabelCount != 1 {
		t.Fatalf("version mismatch diagnostics wrong: %#v", mismatchReport.Diagnostics)
	}
	segment := segmentByKey(t, mismatchReport, "v2::tail")
	if segment.EffectiveOutcomeCount != 0 || segment.Status != StatusWaitingOutcomes || segment.Direction != DirectionNoOutcomes {
		t.Fatalf("mismatched label must not backfill v2: %#v", segment)
	}
}

func TestVersionlessLateLabelJoinsFrozenPrediction(t *testing.T) {
	lines := []string{
		line(map[string]any{"sequence": 1, "sample_id": "s1", "segment_id": "tail", "model_version": "v2", "lower": 0, "upper": 1}),
		line(map[string]any{"event_type": "label", "sample_id": "s1", "outcome": 5}),
	}
	report := runLines(t, lines, DefaultConfig())
	if report.Diagnostics.LateLabelMatchedCount != 1 || report.Diagnostics.VersionMismatchLabelCount != 0 || report.Diagnostics.UnresolvedPredictionCount != 0 || report.Diagnostics.UnmatchedPendingLabelCount != 0 {
		t.Fatalf("versionless label diagnostics wrong: %#v", report.Diagnostics)
	}
	segment := segmentByKey(t, report, "v2::tail")
	if segment.EffectiveOutcomeCount != 1 || segment.MissCount != 1 || segment.FirstAnomaly == nil || segment.FirstAnomaly.ModelVersion != "v2" {
		t.Fatalf("versionless label did not join frozen v2 prediction: %#v", segment)
	}

	before := []string{
		line(map[string]any{"event_type": "label", "sample_id": "s2", "outcome": -2}),
		line(map[string]any{"sequence": 2, "sample_id": "s2", "segment_id": "tail", "model_version": "v3", "lower": 0, "upper": 1}),
	}
	beforeReport := runLines(t, before, DefaultConfig())
	beforeSegment := segmentByKey(t, beforeReport, "v3::tail")
	if beforeReport.Diagnostics.LateLabelMatchedCount != 1 || beforeSegment.MissDirection != MissBelowLower {
		t.Fatalf("early versionless label should join later prediction: %#v", beforeReport.Diagnostics)
	}
}

func TestMissingOutcomesAndForcedEmptySegment(t *testing.T) {
	config := DefaultConfig()
	config.KnownGroups = []GroupKey{{SegmentID: "planned-empty"}}
	lines := []string{
		line(map[string]any{"sequence": 1, "sample_id": "missing-field", "segment_id": "partial", "model_version": "v3", "lower": 0, "upper": 1}),
		line(map[string]any{"sequence": 2, "sample_id": "null-outcome", "segment_id": "partial", "model_version": "v3", "lower": 0, "upper": 1, "outcome": nil}),
		line(map[string]any{"sequence": 3, "sample_id": "valid", "segment_id": "partial", "model_version": "v3", "lower": 0, "upper": 1, "outcome": 0}),
		line(map[string]any{"sequence": 4, "sample_id": "waiting-1", "segment_id": "waiting", "model_version": "v3", "lower": 0, "upper": 1}),
		line(map[string]any{"sequence": 5, "sample_id": "waiting-2", "segment_id": "waiting", "model_version": "v3", "lower": 0, "upper": 1}),
	}
	report := runLines(t, lines, config)
	partial := segmentByKey(t, report, "v3::partial")
	if partial.EffectiveOutcomeCount != 1 || partial.MissingOutcomeCount != 2 {
		t.Fatalf("missing outcomes wrong: %#v", partial)
	}
	empty := segmentByKey(t, report, "unversioned::planned-empty")
	if empty.Status != StatusEmptySegment || empty.Coverage != nil || empty.MeanWidth != nil || empty.WidthSum != nil {
		t.Fatalf("forced empty segment wrong: %#v", empty)
	}
	waiting := segmentByKey(t, report, "v3::waiting")
	if waiting.Status != StatusWaitingOutcomes || waiting.Direction != DirectionNoOutcomes || waiting.Coverage != nil {
		t.Fatalf("prediction-only segment should wait for outcomes: %#v", waiting)
	}
	if report.Global.EffectiveOutcomeCount != 1 {
		t.Fatalf("global effective = %d", report.Global.EffectiveOutcomeCount)
	}
}

func TestMixedMissDirection(t *testing.T) {
	lines := []string{
		line(map[string]any{"sample_id": "low", "segment_id": "s", "model_version": "v1", "lower": 0, "upper": 1, "outcome": -1}),
		line(map[string]any{"sample_id": "high", "segment_id": "s", "model_version": "v1", "lower": 0, "upper": 1, "outcome": 2}),
		line(map[string]any{"sample_id": "hit", "segment_id": "s", "model_version": "v1", "lower": 0, "upper": 1, "outcome": 0.5}),
	}
	report := runLines(t, lines, DefaultConfig())
	segment := segmentByKey(t, report, "v1::s")
	if segment.MissDirection != MissMixed || segment.BelowLowerCount != 1 || segment.AboveUpperCount != 1 {
		t.Fatalf("mixed miss direction wrong: %#v", segment)
	}
}

func TestVeryNarrowAndZeroWidthIntervalsAreRetained(t *testing.T) {
	lines := []string{
		line(map[string]any{"sample_id": "zero", "segment_id": "n", "model_version": "v1", "lower": 0, "upper": 0, "outcome": 0}),
		line(map[string]any{"sample_id": "tiny", "segment_id": "n", "model_version": "v1", "lower": 0, "upper": 1e-13, "outcome": 0}),
		line(map[string]any{"sample_id": "threshold", "segment_id": "n", "model_version": "v1", "lower": 0, "upper": 1e-12, "outcome": 1e-12}),
		line(map[string]any{"sample_id": "normal", "segment_id": "n", "model_version": "v1", "lower": 0, "upper": 1, "outcome": 0}),
	}
	report := runLines(t, lines, DefaultConfig())
	segment := segmentByKey(t, report, "v1::n")
	if segment.EffectiveOutcomeCount != 4 || segment.ZeroWidthCount != 1 || segment.VeryNarrowCount != 2 {
		t.Fatalf("narrow counts wrong: effective=%d zero=%d very=%d", segment.EffectiveOutcomeCount, segment.ZeroWidthCount, segment.VeryNarrowCount)
	}
	if segment.HitCount != 4 {
		t.Fatalf("boundary and narrow samples must count as covered: hits=%d", segment.HitCount)
	}
}

func TestDuplicateSamplesCountOnceAndKeepFirst(t *testing.T) {
	lines := []string{
		line(map[string]any{"sequence": 1, "sample_id": "dup", "segment_id": "s", "model_version": "v1", "lower": 0, "upper": 1, "outcome": 9}),
		line(map[string]any{"sequence": 2, "sample_id": "other", "segment_id": "s", "model_version": "v1", "lower": 0, "upper": 1, "outcome": 0}),
		line(map[string]any{"sequence": 99, "sample_id": "dup", "segment_id": "s", "model_version": "v1", "lower": 10, "upper": 20, "outcome": 100}),
	}
	report := runLines(t, lines, DefaultConfig())
	segment := segmentByKey(t, report, "v1::s")
	if segment.PredictionCount != 2 || segment.DuplicateSampleCount != 1 || report.Diagnostics.DuplicateObservationCount != 1 {
		t.Fatalf("duplicate accounting wrong: %#v diagnostics=%#v", segment, report.Diagnostics)
	}
	if segment.MissCount != 1 || segment.FirstAnomaly == nil || segment.FirstAnomaly.IngestionIndex != 0 || segment.FirstAnomaly.Outcome != 9 {
		t.Fatalf("first duplicate payload should win: %#v", segment.FirstAnomaly)
	}
}

func TestStrictInvalidJSON(t *testing.T) {
	auditor := NewAuditor(Config{Strict: true})
	if err := auditor.AddJSONLine([]byte("{not json"), 0, "bad.jsonl"); err == nil {
		t.Fatal("strict parser should return an error")
	}

	collecting := NewAuditor(DefaultConfig())
	if err := collecting.AddJSONLine([]byte("{not json"), 0, "bad.jsonl"); err != nil {
		t.Fatalf("non-strict parser should collect errors: %v", err)
	}
	report := collecting.Report()
	if report.Diagnostics.InputErrorCount != 1 || len(report.Diagnostics.InputErrors) != 1 {
		t.Fatalf("input errors = %#v", report.Diagnostics)
	}
}

func TestNaturalSegmentOrder(t *testing.T) {
	lines := []string{
		line(map[string]any{"sample_id": "a", "segment_id": "tail-10", "model_version": "v1", "lower": 0, "upper": 1, "outcome": 0}),
		line(map[string]any{"sample_id": "b", "segment_id": "tail-2", "model_version": "v1", "lower": 0, "upper": 1, "outcome": 0}),
		line(map[string]any{"sample_id": "c", "segment_id": "tail-1", "model_version": "v1", "lower": 0, "upper": 1, "outcome": 0}),
	}
	report := runLines(t, lines, DefaultConfig())
	got := []string{report.Segments[0].SegmentID, report.Segments[1].SegmentID, report.Segments[2].SegmentID}
	want := []string{"tail-1", "tail-2", "tail-10"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("segment order = %v, want %v", got, want)
	}
}

func TestReportJSONSerializable(t *testing.T) {
	report := runLines(t, []string{
		line(map[string]any{"sample_id": "a", "segment_id": "s", "model_version": "v1", "lower": 0, "upper": 1, "outcome": 0}),
	}, DefaultConfig())
	data, err := json.Marshal(report)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), SchemaVersion) {
		t.Fatal("report missing schema version")
	}
}

func itoa(value int) string {
	if value == 0 {
		return "0"
	}
	var digits []byte
	for value > 0 {
		digits = append([]byte{byte('0' + value%10)}, digits...)
		value /= 10
	}
	return string(digits)
}
