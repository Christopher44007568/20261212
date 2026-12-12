package bgp

import "testing"

func TestPrefixKeyStringBounds(t *testing.T) {
	// Longest canonical form: "255.255.255.255/32" (18 bytes). Exercises
	// the fixed-width digit stores at the end of the stack buffer.
	k := prefixKey{addr: [4]byte{255, 255, 255, 255}, plen: 32}
	if got := k.String(); got != "255.255.255.255/32" {
		t.Fatalf("got %q", got)
	}
	for _, c := range []struct {
		addr [4]byte
		plen uint8
		want string
	}{
		{[4]byte{0, 0, 0, 0}, 0, "0.0.0.0/0"},
		{[4]byte{10, 0, 0, 0}, 8, "10.0.0.0/8"},
		{[4]byte{192, 0, 2, 0}, 24, "192.0.2.0/24"},
		{[4]byte{203, 0, 113, 128}, 25, "203.0.113.128/25"},
	} {
		k := prefixKey{addr: c.addr, plen: c.plen}
		if got := k.String(); got != c.want {
			t.Fatalf("got %q, want %q", got, c.want)
		}
	}
}
