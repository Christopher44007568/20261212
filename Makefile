.RECIPEPREFIX := >

CXX ?= g++
CXX_STANDARD ?= c++20
OPT_LEVEL ?= -O3
MARCH ?= -march=native
WARN_FLAGS ?= -Wall -Wextra -Wpedantic -Wshadow
CXXFLAGS ?= $(CXX_STANDARD:%=-std=%) $(OPT_LEVEL) $(MARCH) $(WARN_FLAGS)
CPPFLAGS ?= -Iinclude

BUILD := build
BENCH_COUNT ?= 2000000
BENCH_THREADS ?= 8
CORE_OBJ := $(BUILD)/address_normalizer.o
CLI_OBJ := $(BUILD)/cli.o
TEST_OBJ := $(BUILD)/test_address_normalizer.o
BENCH_OBJ := $(BUILD)/bench_main.o

.PHONY: all test bench run-bench clean asan

all: $(BUILD)/addrnorm $(BUILD)/addrnorm-bench $(BUILD)/test_addrnorm

$(BUILD):
> mkdir -p $(BUILD)

$(CORE_OBJ): src/address_normalizer.cpp include/addrnorm/address_normalizer.hpp | $(BUILD)
> $(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(CLI_OBJ): src/cli.cpp include/addrnorm/address_normalizer.hpp | $(BUILD)
> $(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(TEST_OBJ): tests/test_address_normalizer.cpp include/addrnorm/address_normalizer.hpp | $(BUILD)
> $(CXX) $(CPPFLAGS) $(CXXFLAGS) -g -c $< -o $@

$(BENCH_OBJ): bench/bench_main.cpp include/addrnorm/address_normalizer.hpp | $(BUILD)
> $(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD)/addrnorm: $(CLI_OBJ) $(CORE_OBJ)
> $(CXX) $(CXXFLAGS) $^ -o $@

$(BUILD)/test_addrnorm: $(TEST_OBJ) $(CORE_OBJ)
> $(CXX) $(CXXFLAGS) $^ -o $@

$(BUILD)/addrnorm-bench: $(BENCH_OBJ) $(CORE_OBJ)
> $(CXX) $(CXXFLAGS) $^ -o $@

test: $(BUILD)/test_addrnorm
> ./$(BUILD)/test_addrnorm

bench: $(BUILD)/addrnorm-bench
> ./$(BUILD)/addrnorm-bench --count $(BENCH_COUNT) --rounds 5 --threads $(BENCH_THREADS) --report artifacts/benchmark.json

bench-serial: $(BUILD)/addrnorm-bench
> ./$(BUILD)/addrnorm-bench --count $(BENCH_COUNT) --rounds 5 --threads 1 --min-rps 20000000 --report artifacts/benchmark-serial.json

acceptance:
> python3 acceptance.py

run-bench: bench

asan:
> $(CXX) -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude \
>   tests/test_address_normalizer.cpp src/address_normalizer.cpp -o $(BUILD)/test_addrnorm_asan
> ./$(BUILD)/test_addrnorm_asan

clean:
> rm -rf $(BUILD)
