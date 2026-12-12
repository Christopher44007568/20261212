// Independent reference oracle built on Go's net/netip parser.
//
// Input: a JSON array of address strings on stdin.
// Output: a JSON array of expected family/canonical values.  The C++
// implementation is checked against this oracle in tests/differential_fuzz.py.
package main

import (
	"encoding/json"
	"fmt"
	"net/netip"
	"os"
)

type Expectation struct {
	Input     string  `json:"input"`
	OK        bool    `json:"ok"`
	Family    string  `json:"family"`
	Canonical *string `json:"canonical"`
	Zone      string  `json:"zone"`
	Error     string  `json:"error,omitempty"`
}

func main() {
	var inputs []string
	decoder := json.NewDecoder(os.Stdin)
	if err := decoder.Decode(&inputs); err != nil {
		fmt.Fprintf(os.Stderr, "go_reference: decode input: %v\n", err)
		os.Exit(1)
	}

	expectations := make([]Expectation, 0, len(inputs))
	for _, input := range inputs {
		expected := Expectation{Input: input, Family: "unknown"}
		address, err := netip.ParseAddr(input)
		if err != nil {
			expected.Error = err.Error()
			expectations = append(expectations, expected)
			continue
		}

		expected.OK = true
		canonical := address.String()
		expected.Canonical = &canonical
		expected.Zone = address.Zone()
		switch {
		case address.Is4():
			expected.Family = "ipv4"
		case address.Is4In6():
			expected.Family = "ipv4_mapped"
		default:
			expected.Family = "ipv6"
		}
		expectations = append(expectations, expected)
	}

	encoder := json.NewEncoder(os.Stdout)
	if err := encoder.Encode(expectations); err != nil {
		fmt.Fprintf(os.Stderr, "go_reference: encode output: %v\n", err)
		os.Exit(1)
	}
}
