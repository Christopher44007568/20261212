CARGO ?= cargo

.PHONY: all test bench clean

all:
	$(CARGO) build --release
	cp target/release/ncstream ./ncstream

test:
	$(CARGO) test

bench:
	@test -n "$(FILE)" || (echo "usage: make bench FILE=path/to/file.nc" >&2; exit 2)
	./target/release/ncstream bench "$(FILE)"

clean:
	$(CARGO) clean
	$(RM) ncstream
