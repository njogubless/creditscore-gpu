.PHONY: build test vet
build:
	CGO_ENABLED=1 go build -trimpath -ldflags "-s -w" -o bin/creditscore ./cmd/creditscore
test:
	go test -race ./...
vet:
	go vet ./...
	test -z "$$(gofmt -l .)"
