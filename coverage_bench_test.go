package intervalcoverage

import (
	"bufio"
	"fmt"
	"os"
	"testing"
)

func BenchmarkAddRecordCanonical(b *testing.B) {
	auditor := NewAuditor(DefaultConfig())
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		width := 1.0 + float64(i%9)*0.25
		lower := -width / 2
		upper := width / 2
		outcome := width/2 + 1
		sequence := int64(i)
		record := Record{
			IngestionIndex: int64(i),
			Sequence:       &sequence,
			HasSequence:    true,
			SampleID:       fmt.Sprintf("s-%09d", i),
			SegmentID:      fmt.Sprintf("tail-%d", i%37),
			ModelVersion:   map[bool]string{true: "v1", false: "v2"}[i%3 == 0],
			Lower:          Number{Float: lower},
			Upper:          Number{Float: upper},
			Outcome:        Number{Float: outcome},
			HasLower:       true,
			HasUpper:       true,
			HasOutcome:     true,
		}
		if err := auditor.AddRecord(record); err != nil {
			b.Fatal(err)
		}
	}
	_ = auditor.Report()
}

func BenchmarkProfile1_5M(b *testing.B) {
	for iteration := 0; iteration < b.N; iteration++ {
		auditor := NewAuditor(DefaultConfig())
		file, err := os.Open("/tmp/cover-1.5m.jsonl")
		if err != nil {
			b.Skip("large fixture is unavailable")
		}
		scanner := bufio.NewScanner(file)
		scanner.Buffer(make([]byte, 1<<20), 16<<20)
		index := int64(0)
		for scanner.Scan() {
			if err := auditor.AddJSONLine(scanner.Bytes(), index, "fixture"); err != nil {
				b.Fatal(err)
			}
			index++
		}
		if err := scanner.Err(); err != nil {
			b.Fatal(err)
		}
		_ = auditor.Report()
		_ = file.Close()
	}
}
