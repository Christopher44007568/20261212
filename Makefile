CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic -Iinclude
BUILD := build
TMPDIR ?= $(CURDIR)/$(BUILD)/tmp
export TMPDIR

all: $(BUILD)/test_correctness $(BUILD)/benchmark

$(BUILD):
	mkdir -p $(BUILD)/tmp

$(BUILD)/test_correctness: tests/test_correctness.cpp src/graph_agg.cpp include/graph_agg.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_correctness.cpp src/graph_agg.cpp -o $@

$(BUILD)/benchmark: bench/benchmark.cpp src/graph_agg.cpp include/graph_agg.h | $(BUILD)
	$(CXX) $(CXXFLAGS) bench/benchmark.cpp src/graph_agg.cpp -o $@

test: $(BUILD)/test_correctness
	./$(BUILD)/test_correctness

bench: $(BUILD)/benchmark
	./$(BUILD)/benchmark

clean:
	rm -rf $(BUILD)

.PHONY: all test bench clean
