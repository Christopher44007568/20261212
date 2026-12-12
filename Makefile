CXX ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++17 -fPIC
CXXFLAGS += -Wall -Wextra -Wpedantic
CPPFLAGS ?= -Iinclude
LDFLAGS ?=
LDLIBS ?= -lm

BUILD := build
LIB := $(BUILD)/libcubicspline.so
TEST_BIN := $(BUILD)/test_cubic_spline
BENCH_BIN := $(BUILD)/bench_cubic_spline
SRC := src/cubic_spline.cpp
ABI_SRC := src/cubic_abi.cpp
HDR := include/cubic_spline.hpp
HDR_C := include/cubic_spline.h

.PHONY: all lib test bench acceptance clean

all: lib $(TEST_BIN) $(BENCH_BIN)

lib: $(LIB)

$(BUILD):
	mkdir -p $(BUILD)

$(LIB): $(SRC) $(ABI_SRC) $(HDR) $(HDR_C) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -shared -DCSPLINE_BUILD $(SRC) $(ABI_SRC) -o $@ $(LDFLAGS) $(LDLIBS)

$(TEST_BIN): tests/test_native.cpp $(SRC) $(HDR) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) tests/test_native.cpp $(SRC) -o $@ $(LDFLAGS) $(LDLIBS)

$(BENCH_BIN): tests/bench_native.cpp $(SRC) $(HDR) | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) tests/bench_native.cpp $(SRC) -o $@ $(LDFLAGS) $(LDLIBS)

test: $(LIB) $(TEST_BIN)
	$(TEST_BIN)
	python3 -m unittest discover -s tests -p 'test_*.py' -v

bench: $(BENCH_BIN)
	$(BENCH_BIN)

acceptance: all
	python3 acceptance.py

clean:
	rm -rf $(BUILD)
