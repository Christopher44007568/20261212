CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Wpedantic
LDFLAGS ?=
LDLIBS ?=

BUILD = build

.PHONY: all clean test bench

all: $(BUILD)/ordinal-agreement $(BUILD)/ordinal-bench

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/ordinal-agreement: src/main.cpp src/ordinal_agreement.cpp src/ordinal_agreement.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ src/main.cpp src/ordinal_agreement.cpp $(LDFLAGS) $(LDLIBS)

$(BUILD)/ordinal-bench: src/benchmark.cpp src/ordinal_agreement.cpp src/ordinal_agreement.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ src/benchmark.cpp src/ordinal_agreement.cpp $(LDFLAGS) $(LDLIBS)

test: all
	python3 tests/run_tests.py

bench: $(BUILD)/ordinal-bench
	$(BUILD)/ordinal-bench

clean:
	rm -rf $(BUILD) artifacts/native-benchmark-report.json
