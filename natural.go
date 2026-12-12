package intervalcoverage

import (
	"math/big"
	"sort"
	"strings"
)

func sortGroupKeys(keys []GroupKey) {
	sort.Slice(keys, func(i, j int) bool {
		if comparison := compareNatural(keys[i].SegmentID, keys[j].SegmentID); comparison != 0 {
			return comparison < 0
		}
		return compareNatural(keys[i].ModelVersion, keys[j].ModelVersion) < 0
	})
}

func sortStringsNatural(values []string) {
	sort.Slice(values, func(i, j int) bool { return compareNatural(values[i], values[j]) < 0 })
}

func compareNatural(left, right string) int {
	leftTokens := naturalTokens(left)
	rightTokens := naturalTokens(right)
	for i := 0; i < len(leftTokens) && i < len(rightTokens); i++ {
		if leftTokens[i].numeric && rightTokens[i].numeric {
			switch leftTokens[i].number.Cmp(rightTokens[i].number) {
			case -1:
				return -1
			case 1:
				return 1
			}
			continue
		}
		if leftTokens[i].text != rightTokens[i].text {
			if leftTokens[i].text < rightTokens[i].text {
				return -1
			}
			return 1
		}
	}
	return len(leftTokens) - len(rightTokens)
}

type naturalToken struct {
	text    string
	numeric bool
	number  *big.Int
}

func naturalTokens(value string) []naturalToken {
	var tokens []naturalToken
	start := 0
	for i := 0; i <= len(value); i++ {
		if i == len(value) || (value[i] >= '0' && value[i] <= '9') != (value[start] >= '0' && value[start] <= '9') {
			part := value[start:i]
			if part == "" {
				if i < len(value) {
					start = i
				}
				continue
			}
			if part[0] >= '0' && part[0] <= '9' {
				number, _ := new(big.Int).SetString(part, 10)
				tokens = append(tokens, naturalToken{text: part, numeric: true, number: number})
			} else {
				tokens = append(tokens, naturalToken{text: strings.ToLower(part)})
			}
			start = i
		}
	}
	return tokens
}
