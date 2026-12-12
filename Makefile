.PHONY: all lib test-c test check clean

CC ?= cc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic

BUILD_DIR := build
LIB_DIR := lib
LIB := $(LIB_DIR)/librgb565plane.so
C_SRC := src/rgb565plane.c
C_TEST := tests/c_units.c
C_TEST_BIN := $(BUILD_DIR)/c_units

all: $(LIB)

lib: $(LIB)

$(LIB_DIR):
	mkdir -p $(LIB_DIR)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(LIB): $(C_SRC) | $(LIB_DIR)
	$(CC) $(CFLAGS) -fPIC -shared $(C_SRC) -o $@

$(C_TEST_BIN): $(C_TEST) $(C_SRC) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(C_TEST) $(C_SRC) -o $@

test-c: $(C_TEST_BIN)
	./$(C_TEST_BIN)

test: test-c

check: test

clean:
	rm -rf $(BUILD_DIR) $(LIB_DIR)
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
