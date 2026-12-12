CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17 -fPIC
ROOT := $(abspath .)
BUILD := $(ROOT)/build
TMPBUILD := $(ROOT)/.tmpbuild
LIB := $(BUILD)/libmisqrt.so

.PHONY: all native test benchmark acceptance clean

all: native

native: $(LIB)

$(LIB): native/misqrt.cpp
	mkdir -p $(BUILD) $(TMPBUILD)
	TMPDIR=$(TMPBUILD) $(CXX) $(CXXFLAGS) -shared $< -o $@ -lm

test: native
	TMPDIR=$(TMPBUILD) python3 -m pytest -q tests

benchmark: native
	python3 -m minv_sqrt.benchmark --json-out artifacts/benchmark-report.json

acceptance: native
	python3 acceptance.py

clean:
	rm -rf $(BUILD) $(TMPBUILD) .pytest_cache

