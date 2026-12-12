package intervalcoverage

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"unicode/utf16"
)

// Record is one logical stream event. A prediction normally carries interval
// endpoints and may carry its outcome inline. A label carries only an outcome
// and an identity used to join a previously seen prediction.
type Record struct {
	IngestionIndex int64
	Sequence       *int64
	HasSequence    bool

	SampleID     string
	RecordID     string
	PredictionID string
	EventID      string
	CaseID       string
	SubjectID    string
	UserID       string

	SegmentID    string
	ModelVersion string
	EventType    string

	Lower    Number
	Upper    Number
	HasLower bool
	HasUpper bool

	Outcome        Number
	HasOutcome     bool
	OutcomeMissing bool

	FromVersion string
	ToVersion   string
	EventTime   string
}

func (r *Record) Identity() string {
	for _, value := range []string{r.SampleID, r.RecordID, r.PredictionID, r.EventID, r.CaseID, r.SubjectID, r.UserID} {
		if value != "" {
			return value
		}
	}
	return ""
}

func (r *Record) Order() OrderKey {
	if r.HasSequence && r.Sequence != nil {
		return OrderKey{HasSequence: true, Sequence: *r.Sequence, Ingestion: r.IngestionIndex}
	}
	return OrderKey{HasSequence: false, Ingestion: r.IngestionIndex}
}

type jsonLineParser struct {
	data []byte
	pos  int
}

// ParseJSONLine parses one flat JSON object without reflection or map
// allocation. Unknown fields are skipped by a JSON-aware scanner.
func ParseJSONLine(line []byte) (Record, error) {
	parser := &jsonLineParser{data: line}
	parser.skipWhitespace()
	if parser.pos >= len(parser.data) || parser.data[parser.pos] != '{' {
		return Record{}, fmt.Errorf("record must be a JSON object")
	}
	parser.pos++
	record := Record{}

	for {
		parser.skipWhitespace()
		if parser.pos >= len(parser.data) {
			return Record{}, fmt.Errorf("unterminated JSON object")
		}
		if parser.data[parser.pos] == '}' {
			parser.pos++
			break
		}

		key, err := parser.parseKeyBytes()
		if err != nil {
			return Record{}, err
		}
		parser.skipWhitespace()
		if err := parser.expectByte(':'); err != nil {
			return Record{}, err
		}
		parser.skipWhitespace()
		normalizedKey := normalizeKeyBytes(key)
		if err := parser.parseFieldValue(normalizedKey, &record); err != nil {
			return Record{}, fmt.Errorf("field %q: %w", key, err)
		}

		parser.skipWhitespace()
		if parser.pos >= len(parser.data) {
			return Record{}, fmt.Errorf("unterminated JSON object")
		}
		switch parser.data[parser.pos] {
		case ',':
			parser.pos++
		case '}':
			parser.pos++
			return record, nil
		default:
			return Record{}, fmt.Errorf("expected ',' or '}', got %q", parser.data[parser.pos])
		}
	}
	return record, nil
}

func normalizeKey(key string) string {
	var builder strings.Builder
	builder.Grow(len(key))
	for _, r := range strings.ToLower(key) {
		if r == '_' || r == '-' || r == ' ' {
			continue
		}
		builder.WriteRune(r)
	}
	return builder.String()
}

func normalizeKeyBytes(key []byte) string {
	buffer := make([]byte, 0, len(key))
	for _, value := range key {
		if value == '_' || value == '-' || value == ' ' {
			continue
		}
		if value >= 'A' && value <= 'Z' {
			value += 'a' - 'A'
		}
		buffer = append(buffer, value)
	}
	return string(buffer)
}

func (p *jsonLineParser) parseFieldValue(key string, record *Record) error {
	if p.pos >= len(p.data) {
		return fmt.Errorf("missing value")
	}

	switch key {
	case "sequence", "seq", "order", "orderindex", "recordorder", "sequencenumber", "sequenceindex":
		token, err := p.readNumberToken()
		if err != nil {
			return err
		}
		if sequence, ok := parseSequenceToken(token); ok {
			record.Sequence = sequence
			record.HasSequence = true
		}
		return nil

	case "sampleid", "sample", "samplekey", "sid":
		value, err := p.readStringValue()
		if err != nil {
			return err
		}
		record.SampleID = value
		return nil
	case "recordid", "record", "id":
		value, err := p.readStringValue()
		if err != nil {
			return err
		}
		record.RecordID = value
		return nil
	case "predictionid", "prediction", "forecastid", "forecast":
		value, err := p.readStringValue()
		if err != nil {
			return err
		}
		record.PredictionID = value
		return nil
	case "eventid", "event":
		value, err := p.readStringValue()
		if err != nil {
			return err
		}
		record.EventID = value
		return nil
	case "caseid", "case":
		value, err := p.readStringValue()
		if err != nil {
			return err
		}
		record.CaseID = value
		return nil
	case "subjectid", "subject":
		value, err := p.readStringValue()
		if err != nil {
			return err
		}
		record.SubjectID = value
		return nil
	case "userid", "user":
		value, err := p.readStringValue()
		if err != nil {
			return err
		}
		record.UserID = value
		return nil

	case "segmentid", "segment", "segmentname", "group", "groupid", "stratum", "stratumid", "partitionid", "partition", "bucket":
		value, err := p.readStringValue()
		if err != nil {
			return err
		}
		record.SegmentID = value
		return nil
	case "modelversion", "version", "model", "modelname", "modelid", "versionid", "predictionversion", "predictversion":
		value, err := p.readStringValue()
		if err != nil {
			return err
		}
		record.ModelVersion = value
		return nil
	case "eventtype", "type", "recordtype", "kind", "action":
		value, err := p.readStringValue()
		if err != nil {
			return err
		}
		record.EventType = strings.ToLower(strings.TrimSpace(value))
		return nil

	case "lower", "lowerbound", "lowerlimit", "low", "l", "intervallower", "interval_low", "lowerboundvalue":
		number, err := p.readNumberValue()
		if err != nil {
			return err
		}
		record.Lower = number
		record.HasLower = true
		return nil
	case "upper", "upperbound", "upperlimit", "high", "u", "intervalupper", "interval_upper", "upperboundvalue":
		number, err := p.readNumberValue()
		if err != nil {
			return err
		}
		record.Upper = number
		record.HasUpper = true
		return nil

	case "outcome", "actual", "actualvalue", "actualresult", "groundtruth", "groundtruthvalue", "label", "y", "targetvalue", "truevalue", "true_result", "observed", "observedvalue", "response":
		return p.readOutcomeValue(record)

	case "fromversion", "from", "oldversion", "old", "previousversion", "previous", "sourceversion":
		value, err := p.readStringValue()
		if err != nil {
			return err
		}
		record.FromVersion = value
		return nil
	case "toversion", "to", "newversion", "new", "currentversion", "current":
		value, err := p.readStringValue()
		if err != nil {
			return err
		}
		record.ToVersion = value
		return nil
	case "eventtime", "event_time", "observedat", "observed_at", "labeledat", "labeled_at", "createdat", "created_at", "timestamp", "time", "occurredat", "occurred_at":
		value, err := p.readStringOrNumberValue()
		if err != nil {
			return err
		}
		record.EventTime = value
		return nil

	default:
		return p.skipValue()
	}
}

func (p *jsonLineParser) readOutcomeValue(record *Record) error {
	switch p.data[p.pos] {
	case 'n':
		if err := p.skipLiteral("null"); err != nil {
			return err
		}
		record.OutcomeMissing = true
		return nil
	case '"':
		value, err := p.parseJSONString()
		if err != nil {
			return err
		}
		if number, ok := numberFromJSONString(value); ok {
			record.Outcome = number
			record.HasOutcome = true
		} else {
			record.OutcomeMissing = true
		}
		return nil
	case '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9':
		number, err := p.readNumberValue()
		if err != nil {
			return err
		}
		record.Outcome = number
		record.HasOutcome = true
		return nil
	default:
		return p.skipValue()
	}
}

func (p *jsonLineParser) readNumberValue() (Number, error) {
	token, err := p.readNumberToken()
	if err != nil {
		return Number{}, err
	}
	value, err := strconv.ParseFloat(token, 64)
	if err != nil {
		return Number{}, err
	}
	return Number{Float: value}, nil
}

func (p *jsonLineParser) readNumberToken() (string, error) {
	start := p.pos
	if p.pos < len(p.data) && p.data[p.pos] == '-' {
		p.pos++
	}
	digits := false
	for p.pos < len(p.data) {
		c := p.data[p.pos]
		if (c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-' {
			if c >= '0' && c <= '9' {
				digits = true
			}
			p.pos++
			continue
		}
		break
	}
	if !digits {
		return "", fmt.Errorf("invalid JSON number at offset %d", start)
	}
	return string(p.data[start:p.pos]), nil
}

func (p *jsonLineParser) readStringValue() (string, error) {
	if p.pos >= len(p.data) || p.data[p.pos] != '"' {
		return "", fmt.Errorf("expected JSON string at offset %d", p.pos)
	}
	return p.parseJSONString()
}

func (p *jsonLineParser) readStringOrNumberValue() (string, error) {
	if p.pos < len(p.data) && p.data[p.pos] == '"' {
		return p.parseJSONString()
	}
	token, err := p.readNumberToken()
	if err != nil {
		return "", err
	}
	return token, nil
}

func normalizedKeyEquals(key []byte, canonical string) bool {
	canonicalIndex := 0
	for _, value := range key {
		if value == '_' || value == '-' || value == ' ' {
			continue
		}
		if value >= 'A' && value <= 'Z' {
			value += 'a' - 'A'
		}
		if canonicalIndex >= len(canonical) || value != canonical[canonicalIndex] {
			return false
		}
		canonicalIndex++
	}
	return canonicalIndex == len(canonical)
}

func (p *jsonLineParser) parseKeyBytes() ([]byte, error) {
	if p.pos >= len(p.data) || p.data[p.pos] != '"' {
		return nil, fmt.Errorf("expected JSON key at offset %d", p.pos)
	}
	start := p.pos + 1
	for p.pos = start; p.pos < len(p.data); p.pos++ {
		if p.data[p.pos] == '"' {
			key := p.data[start:p.pos]
			p.pos++
			return key, nil
		}
		if p.data[p.pos] == '\\' {
			return nil, fmt.Errorf("escaped JSON keys are not supported in fast parser")
		}
	}
	return nil, fmt.Errorf("unterminated JSON key")
}

func (p *jsonLineParser) parseJSONString() (string, error) {
	if p.pos >= len(p.data) || p.data[p.pos] != '"' {
		return "", fmt.Errorf("expected string at offset %d", p.pos)
	}
	start := p.pos + 1
	scan := start
	for scan < len(p.data) {
		switch p.data[scan] {
		case '"':
			value := string(p.data[start:scan])
			p.pos = scan + 1
			return value, nil
		case '\\':
			break
		default:
			scan++
			continue
		}
		if p.data[scan] == '\\' {
			break
		}
	}
	p.pos = start
	var builder strings.Builder
	for p.pos < len(p.data) {
		c := p.data[p.pos]
		if c == '"' {
			p.pos++
			return builder.String(), nil
		}
		if c != '\\' {
			builder.WriteByte(c)
			p.pos++
			continue
		}
		p.pos++
		if p.pos >= len(p.data) {
			break
		}
		escape := p.data[p.pos]
		p.pos++
		switch escape {
		case '"':
			builder.WriteByte('"')
		case '\\':
			builder.WriteByte('\\')
		case '/':
			builder.WriteByte('/')
		case 'b':
			builder.WriteByte('\b')
		case 'f':
			builder.WriteByte('\f')
		case 'n':
			builder.WriteByte('\n')
		case 'r':
			builder.WriteByte('\r')
		case 't':
			builder.WriteByte('\t')
		case 'u':
			runeValue, next, err := p.parseUnicodeEscape()
			if err != nil {
				return "", err
			}
			p.pos = next
			if utf16.IsSurrogate(runeValue) {
				if p.pos+2 <= len(p.data) && p.data[p.pos] == '\\' && p.data[p.pos+1] == 'u' {
					high := runeValue
					p.pos += 2
					low, nextLow, err := p.parseUnicodeEscape()
					if err == nil && utf16.IsSurrogate(low) {
						p.pos = nextLow
						runeValue = utf16.DecodeRune(high, low)
					}
				}
			}
			builder.WriteRune(runeValue)
		default:
			return "", fmt.Errorf("invalid JSON escape \\%c", escape)
		}
	}
	return "", fmt.Errorf("unterminated JSON string")
}

func (p *jsonLineParser) parseUnicodeEscape() (rune, int, error) {
	if p.pos+4 > len(p.data) {
		return 0, p.pos, fmt.Errorf("invalid unicode escape")
	}
	hex := string(p.data[p.pos : p.pos+4])
	value, err := strconv.ParseUint(hex, 16, 16)
	if err != nil {
		return 0, p.pos, err
	}
	return rune(value), p.pos + 4, nil
}

func (p *jsonLineParser) skipValue() error {
	if p.pos >= len(p.data) {
		return fmt.Errorf("missing value")
	}
	switch p.data[p.pos] {
	case '"':
		_, err := p.parseJSONString()
		return err
	case '{', '[':
		return p.skipBalanced()
	case 't':
		return p.skipLiteral("true")
	case 'f':
		return p.skipLiteral("false")
	case 'n':
		return p.skipLiteral("null")
	default:
		_, err := p.readNumberToken()
		return err
	}
}

func (p *jsonLineParser) skipBalanced() error {
	opening := p.data[p.pos]
	closing := byte('}')
	if opening == '[' {
		closing = ']'
	}
	depth := 0
	inString := false
	escaped := false
	for p.pos < len(p.data) {
		c := p.data[p.pos]
		if inString {
			switch {
			case escaped:
				escaped = false
			case c == '\\':
				escaped = true
			case c == '"':
				inString = false
			}
			p.pos++
			continue
		}
		switch c {
		case '"':
			inString = true
		case opening:
			depth++
		case closing:
			depth--
			p.pos++
			if depth == 0 {
				return nil
			}
			continue
		}
		p.pos++
	}
	return fmt.Errorf("unterminated nested JSON value")
}

func (p *jsonLineParser) skipLiteral(literal string) error {
	if !strings.HasPrefix(string(p.data[p.pos:]), literal) {
		return fmt.Errorf("invalid JSON literal")
	}
	p.pos += len(literal)
	return nil
}

func (p *jsonLineParser) skipWhitespace() {
	for p.pos < len(p.data) {
		switch p.data[p.pos] {
		case ' ', '\t', '\n', '\r':
			p.pos++
		default:
			return
		}
	}
}

func (p *jsonLineParser) expectByte(expected byte) error {
	p.skipWhitespace()
	if p.pos >= len(p.data) || p.data[p.pos] != expected {
		return fmt.Errorf("expected %q at offset %d", expected, p.pos)
	}
	p.pos++
	return nil
}

// DecodeJSONString is a small helper for tests and callers that already have a
// quoted JSON token.
func DecodeJSONString(token []byte) (string, error) {
	var value string
	if err := json.Unmarshal(token, &value); err != nil {
		return "", err
	}
	return value, nil
}
