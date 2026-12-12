package intervalcoverage

import (
	"strconv"
	"strings"
)

// Number is the parsed JSON numeric value used by the streaming hot path.
// Report ratios are computed from integer counts and the configured target.
type Number struct {
	Float float64
}

func ParseNumber(token string) (Number, error) {
	floatValue, err := strconv.ParseFloat(strings.TrimSpace(token), 64)
	if err != nil {
		return Number{}, err
	}
	return Number{Float: floatValue}, nil
}

func numberFromJSONString(value string) (Number, bool) {
	value = strings.TrimSpace(value)
	if value == "" {
		return Number{}, false
	}
	number, err := ParseNumber(value)
	if err != nil {
		return Number{}, false
	}
	return number, true
}

func parseSequenceToken(token string) (*int64, bool) {
	token = strings.TrimSpace(token)
	if token == "" {
		return nil, false
	}
	if value, err := strconv.ParseInt(token, 10, 64); err == nil {
		return &value, true
	}
	floatValue, err := strconv.ParseFloat(token, 64)
	if err != nil || floatValue != float64(int64(floatValue)) {
		return nil, false
	}
	value := int64(floatValue)
	return &value, true
}
