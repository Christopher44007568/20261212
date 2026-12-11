CC ?= gcc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Wpedantic
LDLIBS = -lm

BUILD = build

CORE_SRC = src/scanner.c src/naive.c src/buf_reader.c

.PHONY: all clean test bench

all: $(BUILD)/polystat $(BUILD)/bench

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/polystat: src/main.c $(CORE_SRC) src/*.h | $(BUILD)
	$(CC) $(CFLAGS) -o $@ src/main.c $(CORE_SRC) $(LDLIBS)

$(BUILD)/bench: src/bench.c $(CORE_SRC) src/*.h | $(BUILD)
	$(CC) $(CFLAGS) -o $@ src/bench.c $(CORE_SRC) $(LDLIBS)

test: all
	python3 tests/run_tests.py

bench: all
	python3 tests/benchmark.py

clean:
	rm -rf $(BUILD)
