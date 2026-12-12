GO ?= go
TMPDIR ?= $(CURDIR)/.tmp

.PHONY: all fmt vet test race bench build acceptance clean

all: fmt test build

.tmp:
	mkdir -p $(TMPDIR)

fmt:
	$(GO) fmt ./...

vet:
	$(GO) vet ./...

test: .tmp
	TMPDIR=$(TMPDIR) GOTMPDIR=$(TMPDIR) $(GO) test ./... -count=1

race: .tmp
	TMPDIR=$(TMPDIR) GOTMPDIR=$(TMPDIR) $(GO) test -race ./... -count=1

bench: .tmp
	TMPDIR=$(TMPDIR) GOTMPDIR=$(TMPDIR) $(GO) test ./bgp -run '^$$' -bench '^BenchmarkParseStream$$' -benchtime=2s

build: .tmp
	TMPDIR=$(TMPDIR) GOTMPDIR=$(TMPDIR) $(GO) build -o $(TMPDIR)/bgpparse ./cmd/bgpparse

acceptance: test build
	$(TMPDIR)/bgpparse -bench -mb 256

clean:
	rm -rf $(TMPDIR)
