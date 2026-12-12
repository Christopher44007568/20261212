#include "rtmp_chunk.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

#define CHECK(condition)                                                         \
    do {                                                                         \
        if (!(condition)) {                                                      \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);         \
            failures += 1;                                                       \
        }                                                                        \
    } while (0)

#define CHECK_EQ(actual, expected)                                               \
    do {                                                                         \
        unsigned long long actual_value = (unsigned long long)(actual);          \
        unsigned long long expected_value = (unsigned long long)(expected);      \
        if (actual_value != expected_value) {                                    \
            printf("FAIL %s:%d: %s = %llu, expected %llu\n", __FILE__, __LINE__,  \
                   #actual, actual_value, expected_value);                      \
            failures += 1;                                                       \
        }                                                                        \
    } while (0)

typedef struct byte_buffer {
    uint8_t data[1 << 20];
    size_t length;
} byte_buffer;

typedef struct collector {
    rtmp_chunk_event events[128];
    size_t count;
    byte_buffer payload;
} collector;

static void buffer_append(byte_buffer *buffer, const void *data, size_t length) {
    if (buffer->length + length > sizeof(buffer->data)) {
        printf("test buffer overflow\n");
        exit(1);
    }
    memcpy(buffer->data + buffer->length, data, length);
    buffer->length += length;
}

static void buffer_u8(byte_buffer *buffer, uint8_t value) {
    buffer_append(buffer, &value, 1);
}

static void buffer_le16(byte_buffer *buffer, uint16_t value) {
    uint8_t bytes[2] = {(uint8_t)value, (uint8_t)(value >> 8)};
    buffer_append(buffer, bytes, sizeof(bytes));
}

static void buffer_be24(byte_buffer *buffer, uint32_t value) {
    uint8_t bytes[3] = {
        (uint8_t)(value >> 16), (uint8_t)(value >> 8), (uint8_t)value
    };
    buffer_append(buffer, bytes, sizeof(bytes));
}

static void buffer_be32(byte_buffer *buffer, uint32_t value) {
    uint8_t bytes[4] = {
        (uint8_t)(value >> 24), (uint8_t)(value >> 16),
        (uint8_t)(value >> 8), (uint8_t)value
    };
    buffer_append(buffer, bytes, sizeof(bytes));
}

static void buffer_le32(byte_buffer *buffer, uint32_t value) {
    uint8_t bytes[4] = {
        (uint8_t)value, (uint8_t)(value >> 8),
        (uint8_t)(value >> 16), (uint8_t)(value >> 24)
    };
    buffer_append(buffer, bytes, sizeof(bytes));
}

static void append_basic_header(byte_buffer *buffer, uint8_t fmt, uint32_t csid) {
    if (csid < 64) {
        buffer_u8(buffer, (uint8_t)((fmt << 6) | csid));
    } else if (csid <= 319) {
        buffer_u8(buffer, (uint8_t)(fmt << 6));
        buffer_u8(buffer, (uint8_t)(csid - 64));
    } else {
        buffer_u8(buffer, (uint8_t)((fmt << 6) | 1));
        buffer_le16(buffer, (uint16_t)(csid - 64));
    }
}

static void append_type0(
    byte_buffer *buffer,
    uint32_t csid,
    uint32_t timestamp,
    uint32_t message_length,
    uint8_t message_type,
    uint32_t message_stream_id,
    const uint8_t *payload,
    size_t payload_length
) {
    append_basic_header(buffer, 0, csid);
    buffer_be24(buffer, timestamp >= 0xffffffu ? 0xffffffu : timestamp);
    buffer_be24(buffer, message_length);
    buffer_u8(buffer, message_type);
    buffer_le32(buffer, message_stream_id);
    if (timestamp >= 0xffffffu) {
        buffer_be32(buffer, timestamp);
    }
    if (payload_length != 0) {
        buffer_append(buffer, payload, payload_length);
    }
}

static void append_type1(
    byte_buffer *buffer,
    uint32_t csid,
    uint32_t delta,
    uint32_t message_length,
    uint8_t message_type,
    const uint8_t *payload,
    size_t payload_length
) {
    append_basic_header(buffer, 1, csid);
    buffer_be24(buffer, delta >= 0xffffffu ? 0xffffffu : delta);
    buffer_be24(buffer, message_length);
    buffer_u8(buffer, message_type);
    if (delta >= 0xffffffu) {
        buffer_be32(buffer, delta);
    }
    if (payload_length != 0) {
        buffer_append(buffer, payload, payload_length);
    }
}

static void append_type2(byte_buffer *buffer, uint32_t csid, uint32_t delta) {
    append_basic_header(buffer, 2, csid);
    buffer_be24(buffer, delta >= 0xffffffu ? 0xffffffu : delta);
    if (delta >= 0xffffffu) {
        buffer_be32(buffer, delta);
    }
}

static void append_type3(
    byte_buffer *buffer,
    uint32_t csid,
    const uint8_t *payload,
    size_t payload_length
) {
    append_basic_header(buffer, 3, csid);
    if (payload_length != 0) {
        buffer_append(buffer, payload, payload_length);
    }
}

static void chunk_event_callback(const rtmp_chunk_event *event, void *user_data) {
    collector *result = (collector *)user_data;
    if (result->count >= sizeof(result->events) / sizeof(result->events[0])) {
        printf("too many events\n");
        exit(1);
    }
    result->events[result->count++] = *event;
}

static void payload_callback(
    const rtmp_payload_slice *slice,
    const uint8_t *data,
    size_t length,
    void *user_data
) {
    (void)slice;
    collector *result = (collector *)user_data;
    buffer_append(&result->payload, data, length);
}

static rtmp_parser *make_parser(collector *result, uint32_t generation) {
    rtmp_config config;
    memset(&config, 0, sizeof(config));
    config.connection_id = "unit-conn";
    config.generation = generation;
    config.on_chunk = chunk_event_callback;
    config.on_payload = payload_callback;
    config.user_data = result;
    return rtmp_parser_new(&config);
}

static rtmp_status parse_all(
    const uint8_t *data,
    size_t length,
    collector *result,
    uint32_t generation
) {
    memset(result, 0, sizeof(*result));
    rtmp_parser *parser = make_parser(result, generation);
    rtmp_status status = rtmp_parser_feed(parser, data, length);
    if (status == RTMP_OK) {
        status = rtmp_parser_finish(parser);
    }
    if (status != RTMP_OK) {
        const rtmp_error *error = rtmp_parser_last_error(parser);
        printf("parse failed: %s at %llu: %s\n",
               rtmp_error_code_name(error->code),
               (unsigned long long)error->offset,
               error->message);
    }
    rtmp_parser_free(parser);
    return status;
}

static void parse_in_blocks(
    const uint8_t *data,
    size_t length,
    size_t block_size,
    collector *result,
    uint32_t generation
) {
    memset(result, 0, sizeof(*result));
    rtmp_parser *parser = make_parser(result, generation);
    for (size_t offset = 0; offset < length; offset += block_size) {
        size_t take = length - offset;
        if (take > block_size) {
            take = block_size;
        }
        rtmp_status status = rtmp_parser_feed(parser, data + offset, take);
        CHECK_EQ(status, RTMP_OK);
    }
    rtmp_status finish_status = rtmp_parser_finish(parser);
    CHECK_EQ(finish_status, RTMP_OK);
    rtmp_parser_free(parser);
}

static int events_match(const rtmp_chunk_event *left, const rtmp_chunk_event *right) {
    return left->sequence == right->sequence &&
           left->offset == right->offset &&
           left->header_end == right->header_end &&
           left->payload_offset == right->payload_offset &&
           left->payload_end == right->payload_end &&
           left->connection_generation == right->connection_generation &&
           left->csid == right->csid &&
           left->message_stream_id == right->message_stream_id &&
           left->fmt == right->fmt &&
           left->header_length == right->header_length &&
           left->message_type == right->message_type &&
           left->boundary == right->boundary &&
           left->timestamp_source == right->timestamp_source &&
           left->extended_timestamp == right->extended_timestamp &&
           left->message_type_known == right->message_type_known &&
           left->timestamp == right->timestamp &&
           left->timestamp_field == right->timestamp_field &&
           left->message_length == right->message_length &&
           left->chunk_payload_length == right->chunk_payload_length &&
           left->message_offset == right->message_offset &&
           left->fragment_index == right->fragment_index &&
           left->message_chunk_count == right->message_chunk_count &&
           left->message_start == right->message_start &&
           left->message_complete == right->message_complete &&
           left->empty_message == right->empty_message;
}

static void test_empty_and_single_message(void) {
    byte_buffer buffer;
    memset(&buffer, 0, sizeof(buffer));

    append_type0(&buffer, 2, 0, 0, 20, 0, NULL, 0);
    const uint8_t hello[] = "hello";
    append_type0(&buffer, 3, 1234, 5, 9, 12345, hello, sizeof(hello) - 1);

    collector result;
    CHECK_EQ(parse_all(buffer.data, buffer.length, &result, 1), RTMP_OK);
    CHECK_EQ(result.count, 2u);
    CHECK_EQ(result.payload.length, 5u);
    CHECK(memcmp(result.payload.data, "hello", 5) == 0);

    const rtmp_chunk_event *empty = &result.events[0];
    CHECK_EQ(empty->csid, 2u);
    CHECK_EQ(empty->fmt, 0u);
    CHECK_EQ(empty->header_length, 12u);
    CHECK_EQ(empty->message_length, 0u);
    CHECK_EQ(empty->chunk_payload_length, 0u);
    CHECK_EQ(empty->boundary, RTMP_BOUNDARY_SINGLE);
    CHECK(empty->message_complete);
    CHECK(empty->empty_message);

    const rtmp_chunk_event *message = &result.events[1];
    CHECK_EQ(message->csid, 3u);
    CHECK_EQ(message->message_stream_id, 12345u);
    CHECK_EQ(message->message_type, 9u);
    CHECK_EQ(message->timestamp, 1234u);
    CHECK_EQ(message->message_length, 5u);
    CHECK_EQ(message->chunk_payload_length, 5u);
    CHECK_EQ(message->offset, 12u);
    CHECK_EQ(message->header_end, 24u);
    CHECK_EQ(message->payload_offset, 24u);
    CHECK_EQ(message->payload_end, 29u);
    CHECK_EQ(message->boundary, RTMP_BOUNDARY_SINGLE);
    CHECK(message->message_start && message->message_complete);
    CHECK(!message->empty_message);
}

static void test_fragmentation_and_arbitrary_splits(void) {
    byte_buffer buffer;
    memset(&buffer, 0, sizeof(buffer));
    uint8_t payload[307];
    for (size_t i = 0; i < sizeof(payload); ++i) {
        payload[i] = (uint8_t)(i & 0xffu);
    }

    append_type0(&buffer, 4, 1000, sizeof(payload), 9, 12346, payload, 128);
    append_type3(&buffer, 4, payload + 128, 128);
    append_type3(&buffer, 4, payload + 256, 51);
    CHECK_EQ(buffer.length, 321u);

    collector one_shot;
    CHECK_EQ(parse_all(buffer.data, buffer.length, &one_shot, 3), RTMP_OK);
    CHECK_EQ(one_shot.count, 3u);
    CHECK_EQ(one_shot.payload.length, 307u);
    CHECK(memcmp(one_shot.payload.data, payload, sizeof(payload)) == 0);

    CHECK_EQ(one_shot.events[0].offset, 0u);
    CHECK_EQ(one_shot.events[0].header_end, 12u);
    CHECK_EQ(one_shot.events[0].payload_end, 140u);
    CHECK_EQ(one_shot.events[0].chunk_payload_length, 128u);
    CHECK_EQ(one_shot.events[0].boundary, RTMP_BOUNDARY_FIRST);
    CHECK(one_shot.events[0].message_start);
    CHECK(!one_shot.events[0].message_complete);

    CHECK_EQ(one_shot.events[1].offset, 140u);
    CHECK_EQ(one_shot.events[1].header_end, 141u);
    CHECK_EQ(one_shot.events[1].payload_end, 269u);
    CHECK_EQ(one_shot.events[1].message_offset, 128u);
    CHECK_EQ(one_shot.events[1].boundary, RTMP_BOUNDARY_MIDDLE);

    CHECK_EQ(one_shot.events[2].offset, 269u);
    CHECK_EQ(one_shot.events[2].header_end, 270u);
    CHECK_EQ(one_shot.events[2].payload_end, 321u);
    CHECK_EQ(one_shot.events[2].chunk_payload_length, 51u);
    CHECK_EQ(one_shot.events[2].message_offset, 256u);
    CHECK_EQ(one_shot.events[2].message_chunk_count, 3u);
    CHECK_EQ(one_shot.events[2].boundary, RTMP_BOUNDARY_LAST);
    CHECK(one_shot.events[2].message_complete);

    const size_t block_sizes[] = {1, 2, 3, 7, 16, 63, 64, 127, 128, 129, 257, 4096};
    for (size_t i = 0; i < sizeof(block_sizes) / sizeof(block_sizes[0]); ++i) {
        collector split;
        parse_in_blocks(buffer.data, buffer.length, block_sizes[i], &split, 3);
        CHECK_EQ(split.count, one_shot.count);
        for (size_t j = 0; j < split.count; ++j) {
            if (!events_match(&split.events[j], &one_shot.events[j])) {
                printf("event mismatch at block %zu event %zu\n", block_sizes[i], j);
                failures += 1;
            }
        }
        CHECK_EQ(split.payload.length, 307u);
        CHECK(memcmp(split.payload.data, payload, sizeof(payload)) == 0);
    }
}

static void test_stream_identity_and_basic_encodings(void) {
    byte_buffer buffer;
    memset(&buffer, 0, sizeof(buffer));

    const uint8_t payload_a[10] = "AAAAAAAAAA";
    const uint8_t payload_b[20] = "BBBBBBBBBBBBBBBBBBBB";
    const uint8_t payload_c[30] = "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCC";
    const uint8_t payload_d[40] = "DDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDD";

    append_type0(&buffer, 3, 5000, 10, 8, 100, payload_a, sizeof(payload_a));
    append_type0(&buffer, 64, 6000, 20, 9, 200, payload_b, sizeof(payload_b));
    append_type0(&buffer, 365, 7000, 30, 20, 300, payload_c, sizeof(payload_c));
    append_type0(&buffer, 65599, 8000, 40, 8, 400, payload_d, sizeof(payload_d));

    uint8_t large[300];
    memset(large, 0x42, sizeof(large));
    append_type0(&buffer, 4, 9000, sizeof(large), 9, 4000, large, 128);

    const uint8_t interleave[7] = "INTERL";
    append_type0(&buffer, 5, 9001, sizeof(interleave), 8, 5000,
                 interleave, sizeof(interleave));
    append_type3(&buffer, 4, large + 128, 128);

    const uint8_t interleave_two[2] = {'X', 'Y'};
    append_type0(&buffer, 6, 9002, sizeof(interleave_two), 20, 6000,
                 interleave_two, sizeof(interleave_two));
    append_type3(&buffer, 4, large + 256, 44);

    collector result;
    CHECK_EQ(parse_all(buffer.data, buffer.length, &result, 2), RTMP_OK);
    CHECK_EQ(result.count, 9u);

    const struct {
        uint32_t csid;
        uint32_t message_stream_id;
        uint32_t timestamp;
        uint32_t length;
        uint8_t type;
    } expected[] = {
        {3, 100, 5000, 10, 8},
        {64, 200, 6000, 20, 9},
        {365, 300, 7000, 30, 20},
        {65599, 400, 8000, 40, 8},
        {4, 4000, 9000, 300, 9},
        {5, 5000, 9001, 7, 8},
        {4, 4000, 9000, 300, 9},
        {6, 6000, 9002, 2, 20},
        {4, 4000, 9000, 300, 9},
    };

    for (size_t i = 0; i < result.count; ++i) {
        const rtmp_chunk_event *event = &result.events[i];
        CHECK_EQ(event->csid, expected[i].csid);
        CHECK_EQ(event->message_stream_id, expected[i].message_stream_id);
        CHECK_EQ(event->timestamp, expected[i].timestamp);
        CHECK_EQ(event->message_length, expected[i].length);
        CHECK_EQ(event->message_type, expected[i].type);
    }

    CHECK_EQ(result.events[4].boundary, RTMP_BOUNDARY_FIRST);
    CHECK_EQ(result.events[6].boundary, RTMP_BOUNDARY_MIDDLE);
    CHECK_EQ(result.events[8].boundary, RTMP_BOUNDARY_LAST);
    CHECK(result.events[8].message_complete);
    CHECK_EQ(result.payload.length, 10 + 20 + 30 + 40 + 300 + 7 + 2);
}

static void test_header_compression_and_consecutive_type3(void) {
    byte_buffer buffer;
    memset(&buffer, 0, sizeof(buffer));
    uint8_t payload[32];
    memset(payload, 0x7a, sizeof(payload));

    append_type0(&buffer, 3, 1000, 32, 8, 12345, payload, sizeof(payload));
    append_type1(&buffer, 3, 20, 32, 8, payload, sizeof(payload));
    append_type2(&buffer, 3, 20);
    buffer_append(&buffer, payload, sizeof(payload));
    append_type3(&buffer, 3, payload, sizeof(payload));

    collector result;
    CHECK_EQ(parse_all(buffer.data, buffer.length, &result, 1), RTMP_OK);
    CHECK_EQ(result.count, 4u);
    CHECK_EQ(result.events[0].timestamp, 1000u);
    CHECK_EQ(result.events[0].timestamp_source, RTMP_TIMESTAMP_ABSOLUTE);
    CHECK_EQ(result.events[1].timestamp, 1020u);
    CHECK_EQ(result.events[1].timestamp_source, RTMP_TIMESTAMP_DELTA);
    CHECK_EQ(result.events[2].fmt, 2u);
    CHECK_EQ(result.events[2].timestamp, 1040u);
    CHECK_EQ(result.events[2].message_length, 32u);
    CHECK_EQ(result.events[2].message_type, 8u);
    CHECK_EQ(result.events[2].message_stream_id, 12345u);
    CHECK_EQ(result.events[3].fmt, 3u);
    CHECK_EQ(result.events[3].timestamp, 1060u);
    CHECK_EQ(result.events[3].timestamp_source, RTMP_TIMESTAMP_INHERITED);
    CHECK_EQ(result.events[3].boundary, RTMP_BOUNDARY_SINGLE);
    CHECK(result.events[3].message_complete);
}

static void test_extended_timestamps(void) {
    byte_buffer buffer;
    memset(&buffer, 0, sizeof(buffer));

    append_type0(&buffer, 3, 20000000u, 0, 8, 1, NULL, 0);
    append_type0(&buffer, 4, 1000, 0, 8, 2, NULL, 0);
    append_type1(&buffer, 4, 20000000u, 0, 8, NULL, 0);

    uint8_t payload[300];
    for (size_t i = 0; i < sizeof(payload); ++i) {
        payload[i] = (uint8_t)(i * 7u + 3u);
    }
    append_type0(&buffer, 5, 20000000u, sizeof(payload), 9, 3, payload, 128);
    append_type3(&buffer, 5, payload + 128, 128);
    append_type3(&buffer, 5, payload + 256, 44);

    collector result;
    CHECK_EQ(parse_all(buffer.data, buffer.length, &result, 1), RTMP_OK);
    CHECK_EQ(result.count, 6u);
    CHECK(result.events[0].extended_timestamp);
    CHECK_EQ(result.events[0].timestamp_field, 0xffffffu);
    CHECK_EQ(result.events[0].timestamp, 20000000u);
    CHECK_EQ(result.events[0].header_length, 16u);

    CHECK(result.events[2].extended_timestamp);
    CHECK_EQ(result.events[2].timestamp, 20001000u);
    CHECK_EQ(result.events[2].header_length, 12u);

    for (size_t i = 3; i < 6; ++i) {
        CHECK_EQ(result.events[i].timestamp, 20000000u);
    }
    CHECK(!result.events[4].extended_timestamp);
    CHECK(!result.events[5].extended_timestamp);
    CHECK_EQ(result.payload.length, 300u);
    CHECK(memcmp(result.payload.data, payload, sizeof(payload)) == 0);

    collector split;
    parse_in_blocks(buffer.data, buffer.length, 1, &split, 1);
    CHECK_EQ(split.count, result.count);
    for (size_t i = 0; i < split.count; ++i) {
        CHECK(events_match(&split.events[i], &result.events[i]));
    }
}

static void test_unknown_message_type(void) {
    byte_buffer buffer;
    memset(&buffer, 0, sizeof(buffer));
    const uint8_t unknown_payload[3] = {1, 2, 3};
    append_type0(&buffer, 7, 1, 3, 0x7f, 9, unknown_payload, sizeof(unknown_payload));

    collector result;
    CHECK_EQ(parse_all(buffer.data, buffer.length, &result, 1), RTMP_OK);
    CHECK_EQ(result.count, 1u);
    CHECK_EQ(result.events[0].message_type, 0x7fu);
    CHECK(!result.events[0].message_type_known);
    CHECK(result.events[0].message_complete);
    CHECK_EQ(result.payload.length, 3u);
}

static void test_protocol_errors(void) {
    collector result;

    uint8_t truncated_header[] = {0x00};
    CHECK_EQ(parse_all(truncated_header, sizeof(truncated_header), &result, 1),
             RTMP_ERR_TRUNCATED);
    const rtmp_error *error = rtmp_parser_last_error(NULL);
    (void)error;

    rtmp_config config;
    memset(&config, 0, sizeof(config));
    config.connection_id = "error-conn";
    rtmp_parser *parser = rtmp_parser_new(&config);
    CHECK_EQ(rtmp_parser_feed(parser, truncated_header, sizeof(truncated_header)), RTMP_OK);
    CHECK_EQ(rtmp_parser_finish(parser), RTMP_ERR_TRUNCATED);
    error = rtmp_parser_last_error(parser);
    CHECK_EQ(error->code, RTMP_ERROR_TRUNCATED_HEADER);
    CHECK_EQ(error->offset, 1u);
    rtmp_parser_free(parser);

    uint8_t type3_without_header[] = {0xc3};
    parser = rtmp_parser_new(&config);
    CHECK_EQ(rtmp_parser_feed(parser, type3_without_header,
                              sizeof(type3_without_header)), RTMP_ERR_PROTOCOL);
    error = rtmp_parser_last_error(parser);
    CHECK_EQ(error->code, RTMP_ERROR_TYPE3_WITHOUT_HEADER);
    CHECK_EQ(error->offset, 0u);
    rtmp_parser_free(parser);

    byte_buffer truncated_payload;
    memset(&truncated_payload, 0, sizeof(truncated_payload));
    uint8_t partial[3] = {9, 8, 7};
    append_type0(&truncated_payload, 3, 0, 10, 9, 1, partial, sizeof(partial));
    memset(&result, 0, sizeof(result));
    parser = make_parser(&result, 1);
    CHECK_EQ(rtmp_parser_feed(parser, truncated_payload.data,
                              truncated_payload.length), RTMP_OK);
    CHECK_EQ(result.count, 0u);
    CHECK_EQ(rtmp_parser_finish(parser), RTMP_ERR_TRUNCATED);
    error = rtmp_parser_last_error(parser);
    CHECK_EQ(error->code, RTMP_ERROR_TRUNCATED_PAYLOAD);
    CHECK_EQ(error->offset, truncated_payload.length);
    rtmp_parser_free(parser);

    byte_buffer bad_chunk_size;
    memset(&bad_chunk_size, 0, sizeof(bad_chunk_size));
    uint8_t bad_size[4] = {0, 0, 0, 1};
    append_type0(&bad_chunk_size, 2, 0, 4, 1, 0, bad_size, sizeof(bad_size));
    memset(&result, 0, sizeof(result));
    parser = make_parser(&result, 1);
    CHECK_EQ(rtmp_parser_feed(parser, bad_chunk_size.data, bad_chunk_size.length),
             RTMP_ERR_PROTOCOL);
    error = rtmp_parser_last_error(parser);
    CHECK_EQ(error->code, RTMP_ERROR_INVALID_CHUNK_SIZE);
    CHECK_EQ(error->offset, 12u);
    CHECK_EQ(result.count, 0u);
    rtmp_parser_free(parser);

    byte_buffer valid_chunk_size;
    memset(&valid_chunk_size, 0, sizeof(valid_chunk_size));
    uint8_t new_size[4] = {0, 0, 0x10, 0};
    append_type0(&valid_chunk_size, 2, 0, 4, 1, 0, new_size, sizeof(new_size));
    uint8_t media[10000];
    memset(media, 0x55, sizeof(media));
    append_type0(&valid_chunk_size, 3, 0, sizeof(media), 9, 1, media, 4096);
    append_type3(&valid_chunk_size, 3, media + 4096, 4096);
    append_type3(&valid_chunk_size, 3, media + 8192, 1808);
    memset(&result, 0, sizeof(result));
    CHECK_EQ(parse_all(valid_chunk_size.data, valid_chunk_size.length, &result, 1),
             RTMP_OK);
    CHECK_EQ(result.count, 4u);
    CHECK_EQ(result.events[1].chunk_payload_length, 4096u);
    CHECK_EQ(result.events[2].chunk_payload_length, 4096u);
    CHECK_EQ(result.events[3].chunk_payload_length, 1808u);
    CHECK_EQ(result.events[3].message_complete, 1u);
}

static void test_abort_message_discards_half_message(void) {
    byte_buffer buffer;
    memset(&buffer, 0, sizeof(buffer));

    uint8_t partial[128];
    memset(partial, 0x61, sizeof(partial));
    append_type0(&buffer, 4, 1000, 300, 9, 4000, partial, sizeof(partial));

    uint8_t abort_payload[4] = {0, 0, 0, 4};
    append_type0(&buffer, 2, 0, 4, 2, 0, abort_payload, sizeof(abort_payload));

    const uint8_t after_abort[] = "after-abort";
    append_type0(&buffer, 4, 2000, sizeof(after_abort) - 1, 8, 4000,
                 after_abort, sizeof(after_abort) - 1);

    collector result;
    CHECK_EQ(parse_all(buffer.data, buffer.length, &result, 1), RTMP_OK);
    CHECK_EQ(result.count, 3u);

    CHECK_EQ(result.events[0].csid, 4u);
    CHECK_EQ(result.events[0].message_length, 300u);
    CHECK_EQ(result.events[0].chunk_payload_length, 128u);
    CHECK(!result.events[0].message_complete);

    CHECK_EQ(result.events[1].csid, 2u);
    CHECK_EQ(result.events[1].message_type, 2u);
    CHECK_EQ(result.events[1].abort_target_csid, 4u);
    CHECK(result.events[1].message_complete);

    CHECK_EQ(result.events[2].csid, 4u);
    CHECK_EQ(result.events[2].message_stream_id, 4000u);
    CHECK_EQ(result.events[2].timestamp, 2000u);
    CHECK_EQ(result.events[2].message_length, sizeof(after_abort) - 1);
    CHECK_EQ(result.events[2].boundary, RTMP_BOUNDARY_SINGLE);
    CHECK(result.events[2].message_complete);
}

static void test_error_stops_before_crossing_stream(void) {
    byte_buffer buffer;
    memset(&buffer, 0, sizeof(buffer));
    const uint8_t payload[] = "safe";
    append_type0(&buffer, 3, 1, 4, 8, 1, payload, sizeof(payload) - 1);
    size_t good_length = buffer.length;
    uint8_t bad_type3[] = {0xc9};
    buffer_append(&buffer, bad_type3, sizeof(bad_type3));

    collector result;
    memset(&result, 0, sizeof(result));
    rtmp_parser *parser = make_parser(&result, 1);
    CHECK_EQ(rtmp_parser_feed(parser, buffer.data, buffer.length), RTMP_ERR_PROTOCOL);
    CHECK_EQ(result.count, 1u);
    CHECK_EQ(result.events[0].csid, 3u);
    const rtmp_error *error = rtmp_parser_last_error(parser);
    CHECK_EQ(error->offset, good_length);
    CHECK_EQ(error->csid, 9u);
    rtmp_parser_free(parser);
}

static void test_reconnect_discards_half_message(void) {
    collector result;
    memset(&result, 0, sizeof(result));
    rtmp_parser *parser = make_parser(&result, 1);
    CHECK_EQ(rtmp_parser_generation(parser), 1u);

    byte_buffer half;
    memset(&half, 0, sizeof(half));
    uint8_t partial[4] = {1, 2, 3, 4};
    append_type0(&half, 3, 100, 100, 9, 1, partial, sizeof(partial));
    CHECK_EQ(rtmp_parser_feed(parser, half.data, half.length), RTMP_OK);

    rtmp_parser_reconnect(parser, "reconnected-conn");
    CHECK_EQ(rtmp_parser_generation(parser), 2u);
    CHECK(rtmp_parser_last_error(parser)->code == RTMP_ERROR_NONE);

    byte_buffer fresh;
    memset(&fresh, 0, sizeof(fresh));
    const uint8_t payload[] = "after-reconnect";
    append_type0(&fresh, 3, 200, sizeof(payload) - 1, 8, 2,
                 payload, sizeof(payload) - 1);
    CHECK_EQ(rtmp_parser_feed(parser, fresh.data, fresh.length), RTMP_OK);
    CHECK_EQ(rtmp_parser_finish(parser), RTMP_OK);
    CHECK_EQ(result.count, 1u);
    CHECK_EQ(result.events[0].connection_generation, 2u);
    CHECK(strcmp(result.events[0].connection_id, "reconnected-conn") == 0);
    CHECK_EQ(result.events[0].timestamp, 200u);
    CHECK_EQ(result.events[0].message_stream_id, 2u);
    rtmp_parser_free(parser);

    CHECK(rtmp_parser_state_bytes(NULL) < 128u * 1024u);
}

int main(void) {
    test_empty_and_single_message();
    test_fragmentation_and_arbitrary_splits();
    test_stream_identity_and_basic_encodings();
    test_header_compression_and_consecutive_type3();
    test_extended_timestamps();
    test_unknown_message_type();
    test_protocol_errors();
    test_abort_message_discards_half_message();
    test_error_stops_before_crossing_stream();
    test_reconnect_discards_half_message();

    if (failures == 0) {
        printf("rtmp tests: all checks passed\n");
        return 0;
    }
    printf("rtmp tests: %d check failures\n", failures);
    return 1;
}
