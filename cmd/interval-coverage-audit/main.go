package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math/big"
	"os"
	"strconv"
	"strings"

	"github.com/Christopher44007568/20261212"
)

type options struct {
	targetText  string
	narrowText  string
	format      string
	output      string
	strict      bool
	help        bool
	knownGroups []string
	frozen      []string
	files       []string
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdin, os.Stdout, os.Stderr))
}

func run(args []string, stdin io.Reader, stdout io.Writer, stderr io.Writer) int {
	opts, err := parseArgs(args)
	if err != nil {
		fmt.Fprintf(stderr, "error: %v\n\n", err)
		printUsage(stderr)
		return 2
	}
	if opts.help {
		printUsage(stdout)
		return 0
	}

	config := intervalcoverage.DefaultConfig()
	if opts.targetText != "" {
		number, err := intervalcoverage.ParseNumber(opts.targetText)
		if err != nil {
			fmt.Fprintf(stderr, "error: invalid --target: %v\n", err)
			return 2
		}
		config.TargetCoverage = number.Float
		targetExact, ok := new(big.Rat).SetString(opts.targetText)
		if !ok {
			fmt.Fprintf(stderr, "error: invalid --target: %q\n", opts.targetText)
			return 2
		}
		config.TargetExact = targetExact
	}
	if opts.narrowText != "" {
		number, err := intervalcoverage.ParseNumber(opts.narrowText)
		if err != nil {
			fmt.Fprintf(stderr, "error: invalid --narrow-width: %v\n", err)
			return 2
		}
		config.NarrowWidth = number.Float
		narrowExact, ok := new(big.Rat).SetString(opts.narrowText)
		if !ok {
			fmt.Fprintf(stderr, "error: invalid --narrow-width: %q\n", opts.narrowText)
			return 2
		}
		config.NarrowWidthExact = narrowExact
	}
	config.Strict = opts.strict
	for _, known := range opts.knownGroups {
		config.KnownGroups = append(config.KnownGroups, parseKnownGroup(known))
	}
	for _, version := range opts.frozen {
		config.FrozenVersions[strings.TrimSpace(version)] = true
	}
	if opts.format == "" {
		opts.format = "json"
	}
	if opts.format != "json" && opts.format != "text" {
		fmt.Fprintln(stderr, "error: --format must be json or text")
		return 2
	}

	auditor := intervalcoverage.NewAuditor(config)
	ingestion := int64(0)
	if len(opts.files) == 0 {
		if err := processReader(stdin, "<stdin>", auditor, &ingestion); err != nil {
			fmt.Fprintf(stderr, "error: %v\n", err)
			return 1
		}
	} else {
		for _, path := range opts.files {
			reader := io.Reader(stdin)
			closeFile := func() {}
			if path != "-" {
				file, err := os.Open(path)
				if err != nil {
					fmt.Fprintf(stderr, "error: open %s: %v\n", path, err)
					return 1
				}
				reader = file
				closeFile = func() { _ = file.Close() }
			}
			if err := processReader(reader, path, auditor, &ingestion); err != nil {
				closeFile()
				fmt.Fprintf(stderr, "error: %s: %v\n", path, err)
				return 1
			}
			closeFile()
		}
	}

	report := auditor.Report()
	if opts.output != "" {
		file, err := os.Create(opts.output)
		if err != nil {
			fmt.Fprintf(stderr, "error: write report %s: %v\n", opts.output, err)
			return 1
		}
		encoder := json.NewEncoder(file)
		encoder.SetIndent("", "  ")
		if err := encoder.Encode(report); err != nil {
			_ = file.Close()
			fmt.Fprintf(stderr, "error: encode report: %v\n", err)
			return 1
		}
		if err := file.Close(); err != nil {
			fmt.Fprintf(stderr, "error: close report: %v\n", err)
			return 1
		}
		if opts.format == "text" {
			if err := intervalcoverage.WriteTextReport(stdout, report); err != nil {
				fmt.Fprintf(stderr, "error: write text report: %v\n", err)
				return 1
			}
		}
		return 0
	}

	if opts.format == "text" {
		if err := intervalcoverage.WriteTextReport(stdout, report); err != nil {
			fmt.Fprintf(stderr, "error: write text report: %v\n", err)
			return 1
		}
		return 0
	}
	encoder := json.NewEncoder(stdout)
	encoder.SetIndent("", "  ")
	if err := encoder.Encode(report); err != nil {
		fmt.Fprintf(stderr, "error: encode report: %v\n", err)
		return 1
	}
	return 0
}

func processReader(reader io.Reader, source string, auditor *intervalcoverage.Auditor, ingestion *int64) error {
	buffered := bufio.NewReaderSize(reader, 1<<20)
	for {
		line, readErr := buffered.ReadBytes('\n')
		if len(line) > 0 {
			trimmed := bytes.TrimRight(line, "\r\n")
			if len(bytes.TrimSpace(trimmed)) > 0 {
				if err := auditor.AddJSONLine(trimmed, *ingestion, source); err != nil {
					return err
				}
				*ingestion++
			}
		}
		if readErr == io.EOF {
			return nil
		}
		if readErr != nil {
			return readErr
		}
	}
}

func parseArgs(args []string) (*options, error) {
	opts := &options{format: "json"}
	noMoreFlags := false
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if noMoreFlags {
			opts.files = append(opts.files, arg)
			continue
		}
		if arg == "--" {
			noMoreFlags = true
			continue
		}
		if arg == "-" || !strings.HasPrefix(arg, "-") {
			opts.files = append(opts.files, arg)
			continue
		}

		name := strings.TrimLeft(arg, "-")
		inlineValue := ""
		hasInline := false
		if equals := strings.IndexByte(name, '='); equals >= 0 {
			inlineValue = name[equals+1:]
			name = name[:equals]
			hasInline = true
		}

		switch name {
		case "help", "h":
			if hasInline {
				if _, err := strconv.ParseBool(inlineValue); err != nil {
					return nil, fmt.Errorf("invalid --help value %q", inlineValue)
				}
			}
			opts.help = true
		case "strict":
			if hasInline {
				parsed, err := strconv.ParseBool(inlineValue)
				if err != nil {
					return nil, fmt.Errorf("invalid --strict value %q", inlineValue)
				}
				opts.strict = parsed
			} else {
				opts.strict = true
			}
		case "format":
			value, err := nextStringValue(args, &i, name, inlineValue, hasInline)
			if err != nil {
				return nil, err
			}
			opts.format = value
		case "output":
			value, err := nextStringValue(args, &i, name, inlineValue, hasInline)
			if err != nil {
				return nil, err
			}
			opts.output = value
		case "target":
			value, err := nextStringValue(args, &i, name, inlineValue, hasInline)
			if err != nil {
				return nil, err
			}
			opts.targetText = value
		case "narrow-width", "narrow_width":
			value, err := nextStringValue(args, &i, name, inlineValue, hasInline)
			if err != nil {
				return nil, err
			}
			opts.narrowText = value
		case "known-segment", "known_segment":
			value, err := nextStringValue(args, &i, name, inlineValue, hasInline)
			if err != nil {
				return nil, err
			}
			opts.knownGroups = append(opts.knownGroups, value)
		case "frozen-version", "frozen_version":
			value, err := nextStringValue(args, &i, name, inlineValue, hasInline)
			if err != nil {
				return nil, err
			}
			opts.frozen = append(opts.frozen, value)
		default:
			return nil, fmt.Errorf("unknown flag --%s", name)
		}
	}
	return opts, nil
}

func nextStringValue(args []string, index *int, name, inlineValue string, hasInline bool) (string, error) {
	if hasInline {
		return inlineValue, nil
	}
	if *index+1 >= len(args) {
		return "", fmt.Errorf("flag --%s requires a value", name)
	}
	*index++
	return args[*index], nil
}

func parseKnownGroup(text string) intervalcoverage.GroupKey {
	text = strings.TrimSpace(text)
	if strings.Contains(text, "::") {
		parts := strings.SplitN(text, "::", 2)
		return intervalcoverage.GroupKey{ModelVersion: parts[0], SegmentID: parts[1]}
	}
	if strings.Count(text, "/") == 1 {
		parts := strings.SplitN(text, "/", 2)
		return intervalcoverage.GroupKey{ModelVersion: parts[0], SegmentID: parts[1]}
	}
	return intervalcoverage.GroupKey{SegmentID: text}
}

func printUsage(w io.Writer) {
	fmt.Fprint(w, `Usage:
  interval-coverage-audit [options] [file.jsonl ...]

Reads JSONL prediction/label events from files or stdin and writes a grouped
interval coverage audit report.

Options:
  --target 0.9                 Target coverage in [0,1] (default 0.9)
  --narrow-width 1e-12         Positive width at or below this is very narrow
  --known-segment ID           Force an empty segment (repeatable); use
                               version::segment to pin its prediction version
  --frozen-version VERSION     Reject unresolved late labels for this version
                               (repeatable)
  --format json|text           stdout format (default json)
  --output PATH                Write the JSON report to PATH
  --strict                     Stop on the first invalid record
  -h, --help                   Show this help

Canonical prediction record:
  {"sequence":1,"sample_id":"s1","segment_id":"tail-0","model_version":"v2",
   "lower":0,"upper":1,"outcome":0.5}

Late label record:
  {"event_type":"label","sample_id":"s1","model_version":"v2","outcome":0.5}

Version switch event:
  {"event_type":"version","from_version":"v1","to_version":"v2"}
`)
}
