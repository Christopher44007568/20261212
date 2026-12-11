CC ?= cc
AR ?= ar
CFLAGS ?= -O3 -march=native -std=c11 -Wall -Wextra -Wpedantic
CPPFLAGS += -Iinclude

BUILD_DIR := build
LIB := $(BUILD_DIR)/librtp_parser.a
CLI := $(BUILD_DIR)/rtp_tool
TEST := $(BUILD_DIR)/rtp_test
BENCH := $(BUILD_DIR)/rtp_bench

LIB_OBJS := $(BUILD_DIR)/rtp_parser.o

.PHONY: all test clean bench

all: $(LIB) $(CLI)

$(BUILD_DIR):
	mkdir -p $@

$(BUILD_DIR)/%.o: src/%.c include/rtp_parser.h | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(LIB): $(LIB_OBJS)
	$(AR) rcs $@ $^

$(CLI): $(BUILD_DIR)/rtp_cli.o $(LIB)
	$(CC) $(CFLAGS) $< $(LIB) -o $@

$(TEST): tests/rtp_test.c $(LIB) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LIB) -o $@

$(BENCH): tests/rtp_bench.c $(LIB) | $(BUILD_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LIB) -o $@

test: $(TEST)
	$(TEST)

bench: $(BENCH)
	$(BENCH)

clean:
	rm -rf $(BUILD_DIR)
