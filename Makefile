CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic

.PHONY: all test bench clean

all: build/stable_hac_native

build/stable_hac_native: cpp/stable_hac.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ $<

test: all
	python3 -m unittest discover -s tests -v

bench: all
	python3 benchmark.py --strict

clean:
	rm -rf build

