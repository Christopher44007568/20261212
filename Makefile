CXX ?= g++

CXXFLAGS ?= -std=c++20 -O3 -Wall -Wextra -Wpedantic -Wshadow
CXXFLAGS += -Iinclude -Isrc -Ibench

# Enable the SSSE3 row-shuffle fast path when the compiler/toolchain supports
# the native target.  The scalar path remains correct on every target.
ifneq ($(filter $(CXX),g++ clang++),)
  CXXFLAGS += -march=native
endif

LDFLAGS ?=

BUILD_DIR := build
CORE_SRC := src/bc1.cpp
CORE_OBJ := $(BUILD_DIR)/bc1.o
CLI_OBJ := $(BUILD_DIR)/cli.o
BENCH_OBJ := $(BUILD_DIR)/bench_bc1.o
TEST_OBJ := $(BUILD_DIR)/test_bc1.o

CLI_BIN := $(BUILD_DIR)/bc1guard
BENCH_BIN := $(BUILD_DIR)/bc1guard-bench
TEST_BIN := $(BUILD_DIR)/test_bc1
SHARED_LIB := $(BUILD_DIR)/libbc1guard.so

.PHONY: all test check acceptance bench memory-probe asan clean

all: $(CLI_BIN) $(SHARED_LIB)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(CORE_OBJ): $(CORE_SRC) include/bc1guard/bc1guard.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -fPIC -c $< -o $@

$(CLI_OBJ): src/cli.cpp include/bc1guard/bc1guard.hpp bench/bench_bc1.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BENCH_OBJ): bench/bench_bc1.cpp include/bc1guard/bc1guard.hpp bench/bench_bc1.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TEST_OBJ): tests/test_bc1.cpp include/bc1guard/bc1guard.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(CLI_BIN): $(CLI_OBJ) $(BENCH_OBJ) $(CORE_OBJ)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

$(BENCH_BIN): $(BENCH_OBJ) $(CORE_OBJ)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

$(TEST_BIN): $(TEST_OBJ) $(CORE_OBJ)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

$(SHARED_LIB): $(CORE_OBJ)
	$(CXX) -shared -fPIC -Wl,-soname,libbc1guard.so $^ -o $@

test: $(TEST_BIN)
	$(TEST_BIN)

check: test

acceptance: all test
	python3 tools/acceptance.py

bench: $(CLI_BIN)
	$(CLI_BIN) bench --json artifacts/benchmark-report.json

memory-probe: $(CLI_BIN)
	mkdir -p artifacts
	$(CLI_BIN) memory-probe --json artifacts/memory-report.json

asan:
	$(CXX) -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
		-Iinclude tests/test_bc1.cpp src/bc1.cpp -o $(BUILD_DIR)/test_bc1_asan
	$(BUILD_DIR)/test_bc1_asan

clean:
	rm -rf $(BUILD_DIR)
