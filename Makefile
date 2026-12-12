CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -Iinclude

BUILD_DIR := build
CLI := $(BUILD_DIR)/leading-digit-audit
TEST := $(BUILD_DIR)/test_audit
HEADER := include/leading_digit_audit/audit.hpp

.PHONY: all test acceptance bench check clean

all: $(CLI)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(CLI): src/cli.cpp $(HEADER) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/cli.cpp -o $@

$(TEST): tests/test_audit.cpp $(HEADER) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_audit.cpp -o $@

test: $(TEST)
	./$(TEST)

acceptance: $(CLI)
	python3 acceptance.py

bench: $(CLI)
	python3 benchmark.py

check: test acceptance

clean:
	rm -rf $(BUILD_DIR)
