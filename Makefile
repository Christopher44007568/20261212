CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Iinclude -Itests
RELEASEFLAGS := -std=c++17 -O3 -DNDEBUG -march=native -Wall -Wextra -Iinclude
BUILD := build
export TMPDIR := $(abspath $(BUILD)/tmp)

TESTS := $(BUILD)/test_engine $(BUILD)/test_accuracy
BINARIES := $(BUILD)/demo $(BUILD)/bench $(TESTS)

.PHONY: all test bench clean

all: $(BINARIES)

$(BUILD):
	mkdir -p $(BUILD)/tmp

$(BUILD)/demo: src/demo.cpp src/types.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) src/demo.cpp src/types.cpp -o $@

$(BUILD)/test_engine: tests/test_engine.cpp tests/test_harness.hpp src/types.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_engine.cpp src/types.cpp -o $@

$(BUILD)/test_accuracy: tests/test_accuracy.cpp tests/test_harness.hpp src/types.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_accuracy.cpp src/types.cpp -o $@

$(BUILD)/bench: bench/bench_throughput.cpp src/types.cpp | $(BUILD)
	$(CXX) $(RELEASEFLAGS) bench/bench_throughput.cpp src/types.cpp -o $@

test: $(TESTS)
	$(BUILD)/test_engine
	$(BUILD)/test_accuracy

bench: $(BUILD)/bench
	$(BUILD)/bench

clean:
	rm -rf $(BUILD)
