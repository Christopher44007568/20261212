CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic -Iinclude
LDFLAGS ?=

BUILD := build
LIB_OBJ := $(BUILD)/ordinal.o
CLI := $(BUILD)/ordinal-train
TEST := $(BUILD)/test_ordinal
ACCEPT := $(BUILD)/acceptance
BENCH := $(BUILD)/benchmark

.PHONY: all test acceptance bench clean
all: $(CLI) $(TEST) $(ACCEPT) $(BENCH)

$(BUILD):
	mkdir -p $(BUILD)

$(LIB_OBJ): src/ordinal.cpp include/cumulative_link/ordinal.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(CLI): src/cli.cpp $(LIB_OBJ) include/cumulative_link/ordinal.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(LIB_OBJ) -o $@ $(LDFLAGS)

$(TEST): tests/test_ordinal.cpp $(LIB_OBJ) include/cumulative_link/ordinal.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(LIB_OBJ) -o $@ $(LDFLAGS)

$(ACCEPT): tests/acceptance.cpp $(LIB_OBJ) include/cumulative_link/ordinal.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(LIB_OBJ) -o $@ $(LDFLAGS)

$(BENCH): bench/benchmark.cpp $(LIB_OBJ) include/cumulative_link/ordinal.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(LIB_OBJ) -o $@ $(LDFLAGS)

test: $(TEST)
	./$(TEST)

acceptance: $(ACCEPT)
	./$(ACCEPT)

bench: $(BENCH)
	./$(BENCH)

clean:
	rm -rf $(BUILD)
