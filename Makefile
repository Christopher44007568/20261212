CC ?= cc
CFLAGS ?= -O3 -std=gnu11 -Wall -Wextra -Wno-unused-parameter

BINARY := build/sample-proportion-audit
SOURCE := src/sample_proportion_audit.c

.PHONY: all build test benchmark clean

all: $(BINARY)

build: $(BINARY)

$(BINARY): $(SOURCE)
	mkdir -p $(@D)
	$(CC) $(CFLAGS) $(SOURCE) -o $@ -lm

test: $(BINARY)
	python3 -m unittest discover -s tests -v

benchmark: $(BINARY)
	python3 tools/benchmark.py --rounds 5

clean:
	rm -rf build
