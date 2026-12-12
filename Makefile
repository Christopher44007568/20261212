CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra -std=c11

all: test_dhcp bench_dhcp

test_dhcp: tests/test_dhcp.c dhcp_parser.c dhcp_parser.h
	$(CC) $(CFLAGS) -o $@ tests/test_dhcp.c dhcp_parser.c

bench_dhcp: tests/bench_dhcp.c dhcp_parser.c dhcp_parser.h
	$(CC) $(CFLAGS) -o $@ tests/bench_dhcp.c dhcp_parser.c

check: test_dhcp
	./test_dhcp

bench: bench_dhcp
	./bench_dhcp

clean:
	rm -f test_dhcp bench_dhcp

.PHONY: all check bench clean
