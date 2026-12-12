CXX ?= c++
CXXFLAGS ?= -O3 -DNDEBUG -std=c++17 -Wall -Wextra -Wpedantic
CPPFLAGS ?= -Iinclude
LDFLAGS ?=

BUILD_DIR := build
TMP_DIR := $(BUILD_DIR)/tmp
LIB := $(BUILD_DIR)/libspca.a
OBJS := $(BUILD_DIR)/spca.o
TEST_BIN := $(BUILD_DIR)/test_spca
BENCH_BIN := $(BUILD_DIR)/bench_spca
CLI_BIN := $(BUILD_DIR)/spca

.PHONY: all test bench clean verify

all: $(LIB) $(CLI_BIN) $(TEST_BIN) $(BENCH_BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TMP_DIR):
	mkdir -p $(TMP_DIR)

$(BUILD_DIR)/spca.o: src/spca.cpp include/spca/spca.hpp | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(LIB): $(OBJS)
	$(AR) rcs $@ $^

$(CLI_BIN): src/main.cpp $(LIB) | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LIB) $(LDFLAGS) -o $@

$(TEST_BIN): tests/test_spca.cpp $(LIB) | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LIB) $(LDFLAGS) -o $@

$(BENCH_BIN): bench/bench_spca.cpp $(LIB) | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LIB) $(LDFLAGS) -o $@

test: $(TEST_BIN) $(CLI_BIN)
	TMPDIR="$(CURDIR)/$(TMP_DIR)" $(TEST_BIN)
	bash tests/test_cli.sh

bench: $(BENCH_BIN)
	TMPDIR="$(CURDIR)/$(TMP_DIR)" $(BENCH_BIN)

verify: all test bench

clean:
	rm -rf $(BUILD_DIR)
