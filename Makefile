CARGO ?= cargo

.PHONY: all build test fmt clippy bench clean

all: build test clippy

build:
	$(CARGO) build --release --all-targets

test:
	$(CARGO) test --all-targets

fmt:
	$(CARGO) fmt --all

clippy:
	$(CARGO) clippy --all-targets -- -D warnings

bench:
	$(CARGO) run --release --bin fitshead-bench -- --bytes 268435456
clean:
	$(CARGO) clean
