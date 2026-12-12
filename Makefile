CXX ?= g++
CXX_STANDARD ?= -std=c++17
CXX_OPTIMIZATION ?= -O3 -march=native
WARNINGS ?= -Wall -Wextra -Wpedantic
CPPFLAGS ?= -Iinclude

BUILD_DIR := build
REPORT_DIR := reports
CORE_SOURCES := src/cidr_rules.cpp src/cidr_json.cpp
CORE_HEADERS := include/cidr_rules.h include/cidr_json.h
CLI := $(BUILD_DIR)/cidr-query
BENCH := $(BUILD_DIR)/cidr-bench
TEST := $(BUILD_DIR)/cidr-test

.PHONY: all test native-test differential bench sanitize clean acceptance

all: $(CLI) $(BENCH) $(TEST)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR) $(REPORT_DIR)

$(CLI): src/cli.cpp $(CORE_SOURCES) $(CORE_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXX_STANDARD) $(CXX_OPTIMIZATION) $(WARNINGS) $(CPPFLAGS) \
		src/cli.cpp $(CORE_SOURCES) -o $@

$(BENCH): src/bench.cpp $(CORE_SOURCES) $(CORE_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXX_STANDARD) $(CXX_OPTIMIZATION) $(WARNINGS) $(CPPFLAGS) \
		src/bench.cpp $(CORE_SOURCES) -o $@

$(TEST): tests/test_cidr.cpp src/cidr_rules.cpp $(CORE_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXX_STANDARD) $(CXX_OPTIMIZATION) $(WARNINGS) $(CPPFLAGS) \
		tests/test_cidr.cpp src/cidr_rules.cpp -o $@

native-test: $(TEST)
	./$(TEST)

sanitize:
	$(CXX) $(CXX_STANDARD) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
		$(WARNINGS) $(CPPFLAGS) tests/test_cidr.cpp src/cidr_rules.cpp -o $(BUILD_DIR)/cidr-test-asan
	ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1 \
		./$(BUILD_DIR)/cidr-test-asan

differential: $(CLI)
	python3 tests/differential.py --report $(REPORT_DIR)/differential-report.json

test: native-test differential

bench: $(BENCH)
	mkdir -p $(REPORT_DIR)
	./$(BENCH) --rules 200000 --queries 20000000 --repeats 3 --verify \
		--mode mixed --require-qps 20000000 \
		--output $(REPORT_DIR)/benchmark-report.json

acceptance: test bench
	python3 scripts/acceptance.py

clean:
	rm -rf $(BUILD_DIR)
