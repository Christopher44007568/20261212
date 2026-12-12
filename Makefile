CXX ?= g++
PYTHON ?= python3

CXXFLAGS ?= -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Wpedantic
CPPFLAGS ?= -Iinclude
LDFLAGS ?=
BUILD_DIR := build
PACKAGE_LIB := python/gmm_responsibility/libgmm_core.so

.PHONY: all clean test bench acceptance

all: $(BUILD_DIR)/gmm_bench $(PACKAGE_LIB)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/core.o: src/core.cpp include/gmm_responsibility.hpp | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC -c $< -o $@

$(BUILD_DIR)/c_api.o: src/c_api.cpp include/gmm_c_api.h include/gmm_responsibility.hpp | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC -c $< -o $@

$(BUILD_DIR)/libgmm_core.so: $(BUILD_DIR)/core.o $(BUILD_DIR)/c_api.o
	$(CXX) -shared $(LDFLAGS) $^ -o $@

$(PACKAGE_LIB): $(BUILD_DIR)/libgmm_core.so
	cp $< $@

$(BUILD_DIR)/gmm_bench: src/gmm_bench.cpp $(BUILD_DIR)/core.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

$(BUILD_DIR)/cpp_smoke: tests/cpp_smoke.cpp $(BUILD_DIR)/core.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@

test: all $(BUILD_DIR)/cpp_smoke
	$(BUILD_DIR)/cpp_smoke
	PYTHONPATH=python $(PYTHON) -m unittest discover -s tests -p 'test_*.py' -v

bench: $(BUILD_DIR)/gmm_bench
	$(BUILD_DIR)/gmm_bench --samples 1000000 --components 4 --dim 1

acceptance: all
	PYTHONPATH=python $(PYTHON) acceptance.py

clean:
	rm -rf $(BUILD_DIR) $(PACKAGE_LIB)
