.PHONY: test race vet build acceptance bench

test:
	go test ./...

race:
	go test -race ./...

vet:
	go vet ./...

build:
	go build -o build/kafkabatch ./cmd/kafkabatch

acceptance:
	./scripts/acceptance.sh

bench:
	go test -run '^$$' -bench 'BenchmarkParseSynthetic64MiB' -benchtime=1s -benchmem .
