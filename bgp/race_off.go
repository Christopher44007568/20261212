//go:build !race

package bgp

// RaceEnabled reports whether the binary was built with the race detector.
const RaceEnabled = false
