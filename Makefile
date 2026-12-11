CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra -std=c11

icodump: src/main.c src/icoreader.c src/icoreader.h
	$(CC) $(CFLAGS) -o $@ src/main.c src/icoreader.c

.PHONY: test bench clean

test: icodump
	python3 tests/run_tests.py

bench: icodump
	python3 tests/bench.py

clean:
	rm -f icodump
