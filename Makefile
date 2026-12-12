CC ?= gcc
CFLAGS ?= -std=c11 -O3 -g -Wall -Wextra -Wpedantic -Wshadow -flto=auto \
          -D_POSIX_C_SOURCE=200809L -Iinclude
NATIVE_CFLAGS ?= $(CFLAGS) -march=native -fno-semantic-interposition
LDLIBS ?= -lpthread

BUILD := build
CORE_SOURCES := src/dlc_core.c src/dlc_label.c src/dlc_batch.c
CLI := $(BUILD)/dlc
LIB := $(BUILD)/libdlc.so
C_TEST := $(BUILD)/dlc_c_tests
BENCH := $(BUILD)/dlc-bench

.PHONY: all cli lib c-test bench test clean acceptance

all: $(CLI) $(LIB) $(C_TEST) $(BENCH)

$(BUILD):
	mkdir -p $(BUILD)

$(CLI): src/dlc_cli.c $(CORE_SOURCES) include/dlc.h | $(BUILD)
	$(CC) $(CFLAGS) src/dlc_cli.c $(CORE_SOURCES) -o $@ $(LDLIBS)

$(LIB): $(CORE_SOURCES) include/dlc.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -shared $(CORE_SOURCES) -o $@ $(LDLIBS)

$(C_TEST): tests/dlc_c_tests.c $(CORE_SOURCES) include/dlc.h | $(BUILD)
	$(CC) $(CFLAGS) tests/dlc_c_tests.c $(CORE_SOURCES) -o $@ $(LDLIBS)

$(BENCH): bench/dlc_bench.c $(CORE_SOURCES) include/dlc.h | $(BUILD)
	$(CC) $(NATIVE_CFLAGS) bench/dlc_bench.c $(CORE_SOURCES) -o $@ $(LDLIBS)

cli: $(CLI)

lib: $(LIB)

c-test: $(C_TEST)
	$(C_TEST)

bench: $(BENCH)
	$(BENCH) --count 8000000 --rounds 7 --warmup 2 --workers 8 \
		--json artifacts/benchmark-report.json

test: c-test
	python3 tests/differential.py
	python3 tests/cli_contract.py

acceptance: all test
	python3 acceptance.py

clean:
	rm -rf $(BUILD)
