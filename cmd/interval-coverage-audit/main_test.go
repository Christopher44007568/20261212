package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const cliFixture = `{"sequence":1,"sample_id":"s1","segment_id":"tail","model_version":"v2","lower":0,"upper":1,"outcome":5}
{"sequence":2,"sample_id":"s2","segment_id":"tail","model_version":"v2","lower":0,"upper":1,"outcome":0}
`

func TestRunJSONFile(t *testing.T) {
	directory := t.TempDir()
	input := filepath.Join(directory, "records.jsonl")
	if err := os.WriteFile(input, []byte(cliFixture), 0o600); err != nil {
		t.Fatal(err)
	}

	var stdout, stderr bytes.Buffer
	code := run([]string{input, "--format", "json"}, strings.NewReader(""), &stdout, &stderr)
	if code != 0 {
		t.Fatalf("run code=%d stderr=%s", code, stderr.String())
	}
	var report map[string]any
	if err := json.Unmarshal(stdout.Bytes(), &report); err != nil {
		t.Fatalf("invalid JSON output: %v\n%s", err, stdout.String())
	}
	if report["schema_version"] != "grouped-interval-coverage-audit/1.0" {
		t.Fatalf("unexpected schema: %v", report["schema_version"])
	}
	segments := report["segments"].([]any)
	tail := segments[0].(map[string]any)
	if tail["group_key"] != "v2::tail" || tail["coverage"].(float64) != 0.5 {
		t.Fatalf("unexpected tail report: %#v", tail)
	}
}

func TestRunTextAndOutputFileAndStdin(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := run([]string{"--format", "text"}, strings.NewReader(cliFixture), &stdout, &stderr)
	if code != 0 {
		t.Fatalf("text run code=%d stderr=%s", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "分组区间覆盖率审计") || !strings.Contains(stdout.String(), "v2") {
		t.Fatalf("text report missing expected content:\n%s", stdout.String())
	}

	directory := t.TempDir()
	input := filepath.Join(directory, "records.jsonl")
	output := filepath.Join(directory, "report.json")
	if err := os.WriteFile(input, []byte(cliFixture), 0o600); err != nil {
		t.Fatal(err)
	}
	stdout.Reset()
	stderr.Reset()
	code = run([]string{input, "--output", output}, strings.NewReader(""), &stdout, &stderr)
	if code != 0 {
		t.Fatalf("output run code=%d stderr=%s", code, stderr.String())
	}
	if stdout.Len() != 0 {
		t.Fatalf("output mode should not write stdout, got %s", stdout.String())
	}
	data, err := os.ReadFile(output)
	if err != nil {
		t.Fatal(err)
	}
	var report map[string]any
	if err := json.Unmarshal(data, &report); err != nil {
		t.Fatalf("output file is not JSON: %v", err)
	}
	if report["audit_verdict"] != "fail" {
		t.Fatalf("expected fail verdict for one miss out of two, got %v", report["audit_verdict"])
	}
}

func TestRunUnknownFlag(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := run([]string{"--does-not-exist"}, strings.NewReader(""), &stdout, &stderr)
	if code != 2 {
		t.Fatalf("unknown flag code=%d, want 2", code)
	}
}
