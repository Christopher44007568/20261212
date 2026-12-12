CC ?= gcc
AR ?= ar

CFLAGS ?= -std=c11 -O2 -g -Wall -Wextra -Wpedantic -D_POSIX_C_SOURCE=200809L
CPPFLAGS ?= -Iinclude
LDFLAGS ?=

BUILD_DIR := build
INCLUDE_DIR := include
SRC_DIR := src
TEST_DIR := tests

PARSER_OBJ := $(BUILD_DIR)/rtmp_chunk.o
CLI_OBJ := $(BUILD_DIR)/rtmp_cli.o
TEST_OBJ := $(BUILD_DIR)/rtmp_test.o
BENCH_OBJ := $(BUILD_DIR)/rtmp_bench.o

PARSER_LIB := $(BUILD_DIR)/librtmpchunk.a
CLI_BIN := $(BUILD_DIR)/rtmp-chunk
TEST_BIN := $(BUILD_DIR)/rtmp-test
BENCH_BIN := $(BUILD_DIR)/rtmp-bench
ASAN_TEST_BIN := $(BUILD_DIR)/rtmp-test-asan

.PHONY: all lib cli test bench asan-test clean acceptance

all: $(CLI_BIN) $(TEST_BIN) $(BENCH_BIN)

lib: $(PARSER_LIB)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(CPPFLAGS) -c $< -o $@

$(BUILD_DIR)/rtmp_test.o: $(TEST_DIR)/rtmp_test.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(CPPFLAGS) -c $< -o $@

$(BUILD_DIR)/rtmp_bench.o: $(TEST_DIR)/rtmp_bench.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(CPPFLAGS) -c $< -o $@

$(PARSER_LIB): $(PARSER_OBJ)
	$(AR) rcs $@ $^

$(CLI_BIN): $(CLI_OBJ) $(PARSER_OBJ)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

$(TEST_BIN): $(TEST_OBJ) $(PARSER_OBJ)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

$(BENCH_BIN): $(BENCH_OBJ) $(PARSER_OBJ)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

$(ASAN_TEST_BIN): $(TEST_DIR)/rtmp_test.c $(SRC_DIR)/rtmp_chunk.c | $(BUILD_DIR)
	$(CC) -std=c11 -O1 -g -Wall -Wextra -Wpedantic \
		-D_POSIX_C_SOURCE=200809L -I$(INCLUDE_DIR) \
		-fsanitize=address,undefined -fno-omit-frame-pointer \
		-static-libasan -static-libubsan \
		$^ -o $@

cli: $(CLI_BIN)

test: $(TEST_BIN)
	$(TEST_BIN)

bench: $(BENCH_BIN)
	$(BENCH_BIN) --mb 64 --rounds 3

asan-test: $(ASAN_TEST_BIN)
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 $(ASAN_TEST_BIN)

acceptance:
	python3 acceptance.py

clean:
	rm -rf $(BUILD_DIR)
