PROJECT_NAME = eigen-resonator

CARGO_CMD = cargo

.PHONY: all build test clean doc format check

all: test
build:
	@echo "compiling $(PROJECT_NAME) [Release]..."
	$(CARGO_CMD) build --release --lib

test:
	@echo "running unit tests..."
	$(CARGO_CMD) test
check:
	$(CARGO_CMD) check
doc:
	@echo "generating docs..."
	$(CARGO_CMD) doc --open
clean:
	cargo clean
format:
	$(CARGO_CMD) fmt