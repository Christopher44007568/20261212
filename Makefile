PYTHON ?= python3
CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Wpedantic

NATIVE_LIB := paired_binary_audit/native/libpb_core.so
CPP_BENCH := build/pb_bench

.PHONY: all native bench test acceptance benchmark checks clean

all: native bench

native: $(NATIVE_LIB)

$(NATIVE_LIB): paired_binary_audit/native/pb_core.cpp paired_binary_audit/native/pb_core.h
	mkdir -p paired_binary_audit/native
	$(CXX) $(CXXFLAGS) -fPIC -shared $< -o $@

bench: $(CPP_BENCH)

$(CPP_BENCH): bench/pb_bench.cpp paired_binary_audit/native/pb_core.cpp paired_binary_audit/native/pb_core.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) $< paired_binary_audit/native/pb_core.cpp -o $@

test:
	$(PYTHON) -m unittest discover -s tests -v

acceptance: native bench
	$(PYTHON) acceptance.py

benchmark-python:
	$(PYTHON) benchmark.py --pairs 1000000 --runs 1 --warmup 0 --backend both --output artifacts/benchmark-report.json

checks: acceptance
	$(PYTHON) benchmark.py --pairs 200000 --runs 1 --warmup 0 --backend python --output artifacts/python-benchmark.json

clean:
	rm -f $(NATIVE_LIB) $(CPP_BENCH)
	rm -rf build __pycache__ paired_binary_audit/__pycache__ tests/__pycache__ reference/__pycache__
