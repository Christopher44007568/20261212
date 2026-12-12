package intervalcoverage

import (
	"fmt"
	"io"
	"strings"
	"text/tabwriter"
)

func WriteTextReport(w io.Writer, report *Report) error {
	global := report.Global
	fmt.Fprintf(w, "分组区间覆盖率审计\n")
	fmt.Fprintf(w, "Schema: %s\n", report.SchemaVersion)
	fmt.Fprintf(w, "目标覆盖率: %.6f  全局覆盖率: %s  全局平均宽度: %s\n",
		report.TargetCoverage, formatNullableFloat(global.Coverage, "%.12f"), formatNullableFloat(global.MeanWidth, "%.6f"))
	fmt.Fprintf(w, "有效结局: %d  命中: %d  未命中: %d  欠覆盖分段: %d  审计结论: %s\n",
		global.EffectiveOutcomeCount, global.HitCount, global.MissCount, global.UndercoveredSegmentCount, report.AuditVerdict)

	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "\n版本\t分段\t有效结局\t覆盖率\t平均宽度\t方向\t首个异常")
	for _, segment := range report.Segments {
		first := "-"
		if segment.FirstAnomaly != nil {
			first = fmt.Sprintf("%s/%s", segment.FirstAnomaly.SampleID, segment.FirstAnomaly.MissSide)
		}
		fmt.Fprintf(tw, "%s\t%s\t%d\t%s\t%s\t%s\t%s\n",
			segment.ModelVersion,
			segment.SegmentID,
			segment.EffectiveOutcomeCount,
			formatNullableFloat(segment.Coverage, "%.12f"),
			formatNullableFloat(segment.AverageWidth, "%.6f"),
			segment.Direction,
			first,
		)
	}
	if err := tw.Flush(); err != nil {
		return err
	}

	if report.FirstAnomaly != nil {
		anomaly := report.FirstAnomaly
		fmt.Fprintf(w, "\n首例异常:\n")
		fmt.Fprintf(w, "  %s / %s / %s\n", anomaly.ModelVersion, anomaly.SegmentID, anomaly.SampleID)
		fmt.Fprintf(w, "  %s outcome=%s interval=[%s, %s] distance=%.6f ingestion=%d",
			anomaly.MissSide, formatFloat(anomaly.Outcome), formatFloat(anomaly.Lower), formatFloat(anomaly.Upper),
			anomaly.BoundaryDistance, anomaly.IngestionIndex)
		if anomaly.Sequence != nil {
			fmt.Fprintf(w, " sequence=%d", *anomaly.Sequence)
		}
		fmt.Fprintln(w)
	}

	if len(report.Diagnostics.Warnings) > 0 {
		fmt.Fprintf(w, "\n警告:\n")
		for _, warning := range report.Diagnostics.Warnings {
			fmt.Fprintf(w, "  - %s\n", warning)
		}
	}
	if len(report.Diagnostics.InputErrors) > 0 {
		fmt.Fprintf(w, "\n输入错误:\n")
		for _, item := range report.Diagnostics.InputErrors {
			fmt.Fprintf(w, "  - %s\n", item)
		}
	}
	return nil
}

func formatNullableFloat(value *float64, format string) string {
	if value == nil {
		return "-"
	}
	return fmt.Sprintf(format, *value)
}

func formatFloat(value float64) string {
	return strings.TrimRight(fmt.Sprintf("%.12f", value), "0")
}
