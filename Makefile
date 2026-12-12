.PHONY: all fmt vet test build bench clean

GO ?= go
BIN := bin/interval-coverage-audit

all: test build

fmt:
	$(GO) fmt ./...

vet:
	$(GO) vet ./...

test:
	$(GO) test ./... -count=1

race:
	$(GO) test -race ./... -count=1

build:
	mkdir -p bin
	$(GO) build -o $(BIN) ./cmd/interval-coverage-audit

bench:
	python3 benchmark.py

clean:
	rm -rf bin
