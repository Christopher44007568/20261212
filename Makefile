CC ?= gcc
CFLAGS ?= -std=c11 -O3 -g -Wall -Wextra -Wpedantic -Wshadow -mpopcnt -D_POSIX_C_SOURCE=200809L -Iinclude
LDLIBS ?= -pthread
BENCH_CFLAGS ?= $(CFLAGS) -march=native

BUILD := build
LIB := $(BUILD)/libuvvar.so
C_TEST := $(BUILD)/uvvar_c_tests
C_MT_TEST := $(BUILD)/uvvar_mt_tests
CLI := $(BUILD)/uvvar
BENCH := $(BUILD)/uvvar-bench

.PHONY: all test c-test mt-test python-test bench acceptance clean

all: $(LIB) $(CLI) $(BENCH) $(C_TEST) $(C_MT_TEST)

$(BUILD):
	mkdir -p $(BUILD)

$(LIB): include/uvvar.h include/uvvar_parallel.h src/uvvar.c src/uvvar_mt.c | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -shared src/uvvar.c src/uvvar_mt.c -o $@ $(LDLIBS)

$(C_TEST): tests/c_tests.c src/uvvar.c include/uvvar.h | $(BUILD)
	$(CC) $(CFLAGS) tests/c_tests.c src/uvvar.c -o $@ $(LDLIBS)

$(C_MT_TEST): tests/c_mt_tests.c src/uvvar.c src/uvvar_mt.c include/uvvar.h include/uvvar_parallel.h | $(BUILD)
	$(CC) $(CFLAGS) tests/c_mt_tests.c src/uvvar.c src/uvvar_mt.c -o $@ $(LDLIBS)

$(CLI): src/uvvar_cli.c src/uvvar.c src/uvvar_mt.c include/uvvar.h include/uvvar_parallel.h | $(BUILD)
	$(CC) $(CFLAGS) src/uvvar_cli.c src/uvvar.c src/uvvar_mt.c -o $@ $(LDLIBS)

$(BENCH): bench/bench_uvvar.c src/uvvar.c src/uvvar_mt.c include/uvvar.h include/uvvar_parallel.h | $(BUILD)
	$(CC) $(BENCH_CFLAGS) bench/bench_uvvar.c src/uvvar.c src/uvvar_mt.c -o $@ $(LDLIBS)

c-test: $(C_TEST)
	$(C_TEST)

mt-test: $(C_MT_TEST)
	$(C_MT_TEST)

python-test: $(LIB)
	python3 tests/run_tests.py

test: c-test mt-test python-test

bench: $(BENCH)
	python3 tests/run_performance.py

acceptance: test bench
	python3 tests/memory_report.py

clean:
	rm -rf $(BUILD)
