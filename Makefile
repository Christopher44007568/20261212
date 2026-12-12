CXX ?= g++
CPPFLAGS ?= -Iinclude
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Wpedantic
LDFLAGS ?=

LIB_SOURCES := src/numeric.cpp src/evaluate.cpp src/trainer.cpp \
	src/checkpoint.cpp src/json.cpp
LIB_OBJECTS := $(patsubst src/%.cpp,build/%.o,$(LIB_SOURCES))

.PHONY: all clean test acceptance bench

all: build/poisson-stream

build:
	mkdir -p build

build/%.o: src/%.cpp include/poisson_stream/poisson.hpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

build/libpoisson_core.a: $(LIB_OBJECTS)
	ar rcs $@ $^

build/poisson-stream: src/cli.cpp build/libpoisson_core.a | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpoisson_core.a \
		$(LDFLAGS) -o $@

build/test_core: tests/test_core.cpp build/libpoisson_core.a | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpoisson_core.a \
		$(LDFLAGS) -o $@

build/acceptance: tests/acceptance.cpp build/libpoisson_core.a | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpoisson_core.a \
		$(LDFLAGS) -o $@

build/benchmark: bench/benchmark.cpp build/libpoisson_core.a | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< build/libpoisson_core.a \
		$(LDFLAGS) -o $@

test: build/test_core
	./build/test_core

acceptance: build/acceptance
	./build/acceptance

bench: build/benchmark
	./build/benchmark

clean:
	rm -rf build
