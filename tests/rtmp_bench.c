#define _POSIX_C_SOURCE 200809L

#include "rtmp_chunk.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TARGET_MBPS 250.0
#define STATE_LIMIT_BYTES (128u * 1024u)

typedef struct dynamic_buffer {
    uint8_t *data;
    size_t length;
    size_t capacity;
} dynamic_buffer;

typedef struct bench_counts {
    uint64_t chunks;
    uint64_t messages;
} bench_counts;

static void *bench_realloc(void *pointer, size_t size) {
    void *result = realloc(pointer, size);
    if (result == NULL) {
        fprintf(stderr, "allocation failed\n");
        exit(1);
    }
    return result;
}

static void buffer_reserve(dynamic_buffer *buffer, size_t additional) {
    if (buffer->length + additional <= buffer->capacity) {
        return;
    }
    size_t capacity = buffer->capacity == 0 ? 4096 : buffer->capacity;
    while (capacity < buffer->length + additional) {
        capacity *= 2;
    }
    buffer->data = bench_realloc(buffer->data, capacity);
    buffer->capacity = capacity;
}

static void buffer_append(dynamic_buffer *buffer, const void *data, size_t length) {
    buffer_reserve(buffer, length);
    memcpy(buffer->data + buffer->length, data, length);
    buffer->length += length;
}

static void append_u8(dynamic_buffer *buffer, uint8_t value) {
    buffer_append(buffer, &value, 1);
}

static void append_le16(dynamic_buffer *buffer, uint16_t value) {
    uint8_t bytes[2] = {(uint8_t)value, (uint8_t)(value >> 8)};
    buffer_append(buffer, bytes, sizeof(bytes));
}

static void append_be24(dynamic_buffer *buffer, uint32_t value) {
    uint8_t bytes[3] = {
        (uint8_t)(value >> 16), (uint8_t)(value >> 8), (uint8_t)value
    };
    buffer_append(buffer, bytes, sizeof(bytes));
}

static void append_be32(dynamic_buffer *buffer, uint32_t value) {
    uint8_t bytes[4] = {
        (uint8_t)(value >> 24), (uint8_t)(value >> 16),
        (uint8_t)(value >> 8), (uint8_t)value
    };
    buffer_append(buffer, bytes, sizeof(bytes));
}

static void append_le32(dynamic_buffer *buffer, uint32_t value) {
    uint8_t bytes[4] = {
        (uint8_t)value, (uint8_t)(value >> 8),
        (uint8_t)(value >> 16), (uint8_t)(value >> 24)
    };
    buffer_append(buffer, bytes, sizeof(bytes));
}

static void append_basic(dynamic_buffer *buffer, uint8_t fmt, uint32_t csid) {
    if (csid < 64) {
        append_u8(buffer, (uint8_t)((fmt << 6) | csid));
    } else if (csid <= 319) {
        append_u8(buffer, (uint8_t)(fmt << 6));
        append_u8(buffer, (uint8_t)(csid - 64));
    } else {
        append_u8(buffer, (uint8_t)((fmt << 6) | 1));
        append_le16(buffer, (uint16_t)(csid - 64));
    }
}

static void append_pattern(dynamic_buffer *buffer, size_t length, uint8_t seed) {
    uint8_t pattern[4096];
    for (size_t i = 0; i < sizeof(pattern); ++i) {
        pattern[i] = (uint8_t)(seed + (i * 37u) + (i >> 3));
    }
    size_t offset = 0;
    while (offset < length) {
        size_t take = length - offset;
        if (take > sizeof(pattern)) {
            take = sizeof(pattern);
        }
        buffer_append(buffer, pattern, take);
        offset += take;
    }
}

static void append_message(
    dynamic_buffer *buffer,
    uint32_t csid,
    uint32_t message_stream_id,
    uint8_t message_type,
    uint32_t timestamp,
    size_t message_length,
    uint8_t seed,
    uint32_t chunk_size
) {
    append_basic(buffer, 0, csid);
    append_be24(buffer, timestamp >= 0xffffffu ? 0xffffffu : timestamp);
    append_be24(buffer, (uint32_t)message_length);
    append_u8(buffer, message_type);
    append_le32(buffer, message_stream_id);
    if (timestamp >= 0xffffffu) {
        append_be32(buffer, timestamp);
    }

    size_t remaining = message_length;
    size_t first = remaining < chunk_size ? remaining : chunk_size;
    append_pattern(buffer, first, seed);
    remaining -= first;

    while (remaining > 0) {
        size_t take = remaining < chunk_size ? remaining : chunk_size;
        append_basic(buffer, 3, csid);
        append_pattern(buffer, take, (uint8_t)(seed + (remaining & 0x1f)));
        remaining -= take;
    }
}

static double now_seconds(void) {
    struct timespec value;
    clock_gettime(CLOCK_MONOTONIC, &value);
    return (double)value.tv_sec + (double)value.tv_nsec / 1.0e9;
}

static void count_chunk(const rtmp_chunk_event *event, void *user_data) {
    bench_counts *counts = (bench_counts *)user_data;
    counts->chunks += 1;
    counts->messages += event->message_complete ? 1 : 0;
}

static int compare_double(const void *left, const void *right) {
    double a = *(const double *)left;
    double b = *(const double *)right;
    if (a < b) return -1;
    if (a > b) return 1;
    return 0;
}

int main(int argc, char **argv) {
    size_t target_mib = 64;
    uint32_t rounds = 3;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--mb") == 0 && i + 1 < argc) {
            target_mib = (size_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) {
            rounds = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--help") == 0) {
            printf("usage: rtmp_bench [--mb 64] [--rounds 3]\n");
            return 0;
        }
    }
    if (target_mib == 0 || rounds == 0) {
        fprintf(stderr, "invalid benchmark arguments\n");
        return 2;
    }

    const uint32_t csids[] = {3, 4, 5, 6, 7, 8, 9, 10, 64, 319, 365, 65599};
    const uint8_t types[] = {8, 9, 20, 18, 0x7f};
    const size_t target_bytes = target_mib * (1024u * 1024u);

    dynamic_buffer stream = {0};
    uint64_t sequence = 0;
    while (stream.length < target_bytes) {
        for (size_t i = 0; i < sizeof(csids) / sizeof(csids[0]); ++i) {
            uint32_t csid = csids[i];
            uint8_t type = types[(sequence + i) % (sizeof(types) / sizeof(types[0]))];
            size_t length;
            if (sequence % 37 == 0) {
                length = 0;
            } else {
                length = 1 + ((sequence * 977u + i * 131u) % 8192u);
            }
            uint32_t timestamp = 20000000u + (uint32_t)(sequence * 1000u) +
                                 (uint32_t)i * 137u;
            uint32_t message_stream_id = 1000u + (uint32_t)i;
            append_message(&stream, csid, message_stream_id, type, timestamp,
                           length, (uint8_t)(sequence + i), RTMP_DEFAULT_CHUNK_SIZE);
            sequence += 1;
            if (stream.length >= target_bytes) {
                break;
            }
        }
    }

    double rates[16];
    if (rounds > 16) {
        rounds = 16;
    }
    uint64_t last_chunks = 0;
    uint64_t last_messages = 0;
    size_t state_bytes = 0;
    int parse_failed = 0;

    for (uint32_t round = 0; round < rounds; ++round) {
        bench_counts counts = {0, 0};
        rtmp_config config;
        memset(&config, 0, sizeof(config));
        config.connection_id = "rtmp-bench";
        config.generation = 1;
        config.on_chunk = count_chunk;
        config.user_data = &counts;

        rtmp_parser *parser = rtmp_parser_new(&config);
        state_bytes = rtmp_parser_state_bytes(parser);
        double start = now_seconds();
        size_t offset = 0;
        while (offset < stream.length) {
            size_t take = stream.length - offset;
            if (take > (1u << 20)) {
                take = 1u << 20;
            }
            rtmp_status status = rtmp_parser_feed(parser, stream.data + offset, take);
            if (status != RTMP_OK) {
                const rtmp_error *error = rtmp_parser_last_error(parser);
                fprintf(stderr, "benchmark parse error: %s at %llu: %s\n",
                        rtmp_error_code_name(error->code),
                        (unsigned long long)error->offset,
                        error->message);
                parse_failed = 1;
                break;
            }
            offset += take;
        }
        if (!parse_failed) {
            rtmp_status finish = rtmp_parser_finish(parser);
            if (finish != RTMP_OK) {
                const rtmp_error *error = rtmp_parser_last_error(parser);
                fprintf(stderr, "benchmark finish error: %s at %llu: %s\n",
                        rtmp_error_code_name(error->code),
                        (unsigned long long)error->offset,
                        error->message);
                parse_failed = 1;
            }
        }
        double elapsed = now_seconds() - start;
        rates[round] = (double)stream.length / elapsed / 1.0e6;
        last_chunks = counts.chunks;
        last_messages = counts.messages;
        rtmp_parser_free(parser);
        if (parse_failed) {
            break;
        }
    }

    double best = rates[0];
    for (uint32_t i = 1; i < rounds && !parse_failed; ++i) {
        if (rates[i] > best) best = rates[i];
    }
    double sorted[16];
    memcpy(sorted, rates, rounds * sizeof(double));
    qsort(sorted, rounds, sizeof(double), compare_double);
    double median = sorted[rounds / 2];

    int state_passed = state_bytes < STATE_LIMIT_BYTES;
    int throughput_passed = best >= TARGET_MBPS;
    int passed = !parse_failed && state_passed && throughput_passed;

    printf("{\n");
    printf("  \"schema\": \"rtmp-chunk-benchmark/1\",\n");
    printf("  \"target_mib\": %zu,\n", target_mib);
    printf("  \"parsed_bytes\": %zu,\n", stream.length);
    printf("  \"rounds\": %u,\n", rounds);
    printf("  \"chunks\": %llu,\n", (unsigned long long)last_chunks);
    printf("  \"messages\": %llu,\n", (unsigned long long)last_messages);
    printf("  \"mbps_each\": [");
    for (uint32_t i = 0; i < rounds; ++i) {
        printf("%s%.3f", i == 0 ? "" : ", ", rates[i]);
    }
    printf("],\n");
    printf("  \"best_mbps\": %.3f,\n", best);
    printf("  \"median_mbps\": %.3f,\n", median);
    printf("  \"threshold_mbps\": %.1f,\n", TARGET_MBPS);
    printf("  \"parser_state_bytes\": %zu,\n", state_bytes);
    printf("  \"state_limit_bytes\": %u,\n", STATE_LIMIT_BYTES);
    printf("  \"throughput_passed\": %s,\n", throughput_passed ? "true" : "false");
    printf("  \"state_passed\": %s,\n", state_passed ? "true" : "false");
    printf("  \"passed\": %s\n", passed ? "true" : "false");
    printf("}\n");

    free(stream.data);
    return passed ? 0 : 1;
}
