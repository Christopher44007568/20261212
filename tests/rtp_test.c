#include "rtp_parser.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

#define BAD(info, bit) (((info).reasons & (bit)) == (bit))
#define RANGE(range, a, b) ((range).start == (size_t)(a) && (range).end == (size_t)(b))

typedef struct builder {
    uint8_t data[256];
    size_t length;
} builder;

static void write_u16(builder *b, uint16_t value)
{
    b->data[b->length++] = (uint8_t)(value >> 8);
    b->data[b->length++] = (uint8_t)value;
}

static void write_u32(builder *b, uint32_t value)
{
    b->data[b->length++] = (uint8_t)(value >> 24);
    b->data[b->length++] = (uint8_t)(value >> 16);
    b->data[b->length++] = (uint8_t)(value >> 8);
    b->data[b->length++] = (uint8_t)value;
}

static void append_bytes(builder *b, const uint8_t *bytes, size_t length)
{
    if (length == 0) {
        return;
    }
    memcpy(b->data + b->length, bytes, length);
    b->length += length;
}

static void make_packet(builder *b,
                        bool marker,
                        uint8_t payload_type,
                        uint16_t sequence,
                        uint32_t timestamp,
                        uint32_t ssrc,
                        bool extension,
                        uint8_t csrc_count,
                        bool padding,
                        const uint8_t *payload,
                        size_t payload_length,
                        uint8_t padding_length,
                        const uint8_t *extension_data,
                        size_t extension_data_length)
{
    memset(b, 0, sizeof(*b));
    b->data[0] = (uint8_t)(0x80u | (padding ? 0x20u : 0u) |
                           (extension ? 0x10u : 0u) |
                           (csrc_count & 0x0fu));
    b->data[1] = (uint8_t)((marker ? 0x80u : 0u) | (payload_type & 0x7fu));
    b->length = 2;
    write_u16(b, sequence);
    write_u32(b, timestamp);
    write_u32(b, ssrc);

    for (uint8_t i = 0; i < csrc_count; ++i) {
        write_u32(b, 0x0a000000u + i);
    }

    if (extension) {
        write_u16(b, 0xbeDE);
        write_u16(b, (uint16_t)(extension_data_length / 4u));
        append_bytes(b, extension_data, extension_data_length);
    }

    size_t payload_start = b->length;
    append_bytes(b, payload, payload_length);

    if (padding) {
        while (b->length < payload_start + payload_length + padding_length - 1u) {
            b->data[b->length++] = 0;
        }
        b->data[b->length++] = padding_length;
    }
}

static int parse(const rtp_parser *parser, builder *b, rtp_packet_info *info)
{
    return rtp_parse_packet((rtp_parser *)parser, b->data, b->length, info);
}

static void test_basic_ranges_and_identity(rtp_parser *parser)
{
    builder b;
    rtp_packet_info info;
    const uint8_t payload[] = {10, 20, 30, 40, 50};
    const uint8_t extension_data[] = {1, 2, 3, 4, 5, 6, 7, 8};

    make_packet(&b, true, 96, 7, 1234, 0xaabbccdd, true, 1, true,
                payload, sizeof(payload), 3,
                extension_data, sizeof(extension_data));
    assert(parse(parser, &b, &info) == RTP_OK);
    assert(info.ssrc == 0xaabbccdd);
    assert(info.sequence_number == 7);
    assert(info.timestamp == 1234);
    assert(info.payload_type == 96);
    assert(info.marker);
    assert(RANGE(info.extension_range, 16, 28));
    assert(RANGE(info.payload_range, 28, 33));
    assert(RANGE(info.padding_range, 33, 36));
    assert(info.reasons == RTP_REASON_NONE);
}

static void test_zero_payload_cases(rtp_parser *parser)
{
    builder b;
    rtp_packet_info info;

    make_packet(&b, false, 11, 20, 99, 0x11223344, false, 0, false,
                NULL, 0, 0, NULL, 0);
    assert(parse(parser, &b, &info) == RTP_OK);
    assert(RANGE(info.payload_range, 12, 12));
    assert(RANGE(info.padding_range, 0, 0));

    make_packet(&b, false, 11, 21, 100, 0x11223344, false, 0, true,
                NULL, 0, 1, NULL, 0);
    assert(parse(parser, &b, &info) == RTP_OK);
    assert(RANGE(info.payload_range, 12, 12));
    assert(RANGE(info.padding_range, 12, 13));
}

static void test_duplicates_wrap_and_window(rtp_parser *parser)
{
    builder b;
    rtp_packet_info info;
    const uint8_t payload[] = {1, 2};
    const uint32_t ssrc = 0x55550001;

    make_packet(&b, false, 30, 65535, 1, ssrc, false, 0, false,
                payload, sizeof(payload), 0, NULL, 0);
    assert(parse(parser, &b, &info) == RTP_OK);

    make_packet(&b, false, 30, 0, 2, ssrc, false, 0, false,
                payload, sizeof(payload), 0, NULL, 0);
    assert(parse(parser, &b, &info) == RTP_OK);

    make_packet(&b, false, 30, 65535, 1, ssrc, false, 0, false,
                payload, sizeof(payload), 0, NULL, 0);
    assert(parse(parser, &b, &info) == RTP_BAD_PACKET);
    assert(BAD(info, RTP_REASON_DUPLICATE));

    make_packet(&b, false, 30, 1, 3, ssrc, false, 0, false,
                payload, sizeof(payload), 0, NULL, 0);
    assert(parse(parser, &b, &info) == RTP_OK);

    make_packet(&b, false, 30, 0, 2, ssrc, false, 0, false,
                payload, sizeof(payload), 0, NULL, 0);
    assert(parse(parser, &b, &info) == RTP_BAD_PACKET);
    assert(BAD(info, RTP_REASON_DUPLICATE));

    make_packet(&b, false, 30, 32768, 4, ssrc, false, 0, false,
                payload, sizeof(payload), 0, NULL, 0);
    assert(parse(parser, &b, &info) == RTP_OK);

    make_packet(&b, false, 30, 32767, 5, ssrc, false, 0, false,
                payload, sizeof(payload), 0, NULL, 0);
    assert(parse(parser, &b, &info) == RTP_OK);

    make_packet(&b, false, 30, 32768, 4, ssrc, false, 0, false,
                payload, sizeof(payload), 0, NULL, 0);
    assert(parse(parser, &b, &info) == RTP_BAD_PACKET);
    assert(BAD(info, RTP_REASON_DUPLICATE));
}

static void test_streams_do_not_share_state(rtp_parser *parser)
{
    builder b;
    rtp_packet_info info;
    const uint8_t payload[] = {7};

    make_packet(&b, false, 40, 500, 0, 0x01020304, false, 0, false,
                payload, sizeof(payload), 0, NULL, 0);
    assert(parse(parser, &b, &info) == RTP_OK);

    make_packet(&b, false, 41, 500, 0, 0x04030201, false, 0, false,
                payload, sizeof(payload), 0, NULL, 0);
    assert(parse(parser, &b, &info) == RTP_OK);

    make_packet(&b, false, 40, 500, 0, 0x01020304, false, 0, false,
                payload, sizeof(payload), 0, NULL, 0);
    assert(parse(parser, &b, &info) == RTP_BAD_PACKET);
    assert(BAD(info, RTP_REASON_DUPLICATE));

    make_packet(&b, false, 41, 500, 0, 0x04030201, false, 0, false,
                payload, sizeof(payload), 0, NULL, 0);
    assert(parse(parser, &b, &info) == RTP_BAD_PACKET);
    assert(BAD(info, RTP_REASON_DUPLICATE));
}

static void test_bad_packets_do_not_affect_next_stream(rtp_parser *parser)
{
    builder b;
    rtp_packet_info info;
    const uint8_t payload[] = {9, 8};
    const uint32_t ssrc = 0x77777777;

    make_packet(&b, false, 50, 900, 5, ssrc, false, 0, false,
                payload, sizeof(payload), 0, NULL, 0);
    b.data[0] = (uint8_t)(b.data[0] & 0x3fu);
    assert(parse(parser, &b, &info) == RTP_BAD_PACKET);
    assert(BAD(info, RTP_REASON_BAD_VERSION));

    make_packet(&b, false, 50, 900, 5, ssrc, false, 0, false,
                payload, sizeof(payload), 0, NULL, 0);
    assert(parse(parser, &b, &info) == RTP_OK);

    uint8_t short_packet[8] = {0x80, 0x60, 0x03, 0x84, 0, 0, 0, 1};
    assert(rtp_parse_packet(parser, short_packet, sizeof(short_packet),
                            &info) == RTP_BAD_PACKET);
    assert(BAD(info, RTP_REASON_TRUNCATED_HEADER));
    assert(!info.stream_id_present);

    make_packet(&b, false, 50, 900, 5, ssrc, false, 0, false,
                payload, sizeof(payload), 0, NULL, 0);
    assert(parse(parser, &b, &info) == RTP_BAD_PACKET);
    assert(BAD(info, RTP_REASON_DUPLICATE));
}

static void test_truncation_and_invalid_padding(rtp_parser *parser)
{
    builder b;
    rtp_packet_info info;
    const uint8_t payload[] = {1, 2, 3, 4};

    make_packet(&b, false, 60, 33, 44, 0x88888888, false, 2, false,
                payload, sizeof(payload), 0, NULL, 0);
    b.length -= 5;
    assert(parse(parser, &b, &info) == RTP_BAD_PACKET);
    assert(BAD(info, RTP_REASON_TRUNCATED_CSRCS));

    const uint8_t extension_data[] = {1, 2, 3, 4};
    make_packet(&b, false, 60, 34, 45, 0x88888888, true, 0, false,
                payload, sizeof(payload), 0,
                extension_data, sizeof(extension_data));
    b.length -= 5;
    assert(parse(parser, &b, &info) == RTP_BAD_PACKET);
    assert(BAD(info, RTP_REASON_TRUNCATED_EXTENSION));
    assert(RANGE(info.extension_range, 12, 19));

    make_packet(&b, false, 60, 34, 45, 0x88888888, true, 0, false,
                payload, sizeof(payload), 0,
                extension_data, sizeof(extension_data));
    b.length = 14;
    assert(parse(parser, &b, &info) == RTP_BAD_PACKET);
    assert(BAD(info, RTP_REASON_TRUNCATED_EXTENSION));
    assert(RANGE(info.extension_range, 12, 14));

    make_packet(&b, false, 60, 35, 46, 0x88888888, false, 0, true,
                payload, sizeof(payload), 0, NULL, 0);
    b.data[b.length - 1] = 0;
    assert(parse(parser, &b, &info) == RTP_BAD_PACKET);
    assert(BAD(info, RTP_REASON_INVALID_PADDING_LENGTH));

    make_packet(&b, false, 60, 36, 47, 0x88888888, false, 0, true,
                payload, sizeof(payload), 0, NULL, 0);
    b.data[b.length - 1] = 9;
    assert(parse(parser, &b, &info) == RTP_BAD_PACKET);
    assert(BAD(info, RTP_REASON_INVALID_PADDING_LENGTH));

    make_packet(&b, false, 60, 37, 48, 0x88888888, false, 0, true,
                NULL, 0, 0, NULL, 0);
    b.data[b.length - 1] = 2;
    assert(parse(parser, &b, &info) == RTP_BAD_PACKET);
    assert(BAD(info, RTP_REASON_INVALID_PADDING_LENGTH));
    assert(RANGE(info.padding_range, 0, 0));
    assert(RANGE(info.payload_range, 0, 0));

    assert(rtp_parse_packet(parser, b.data, 0, &info) == RTP_BAD_PACKET);
    assert(BAD(info, RTP_REASON_TRUNCATED_HEADER));
    assert(RANGE(info.padding_range, 0, 0));
    assert(RANGE(info.payload_range, 0, 0));
}

int main(void)
{
    assert(rtp_stream_state_size() < 65536);

    rtp_parser *parser = rtp_parser_new();
    assert(parser != NULL);

    test_basic_ranges_and_identity(parser);
    test_zero_payload_cases(parser);
    test_duplicates_wrap_and_window(parser);
    test_streams_do_not_share_state(parser);
    test_bad_packets_do_not_affect_next_stream(parser);
    test_truncation_and_invalid_padding(parser);

    rtp_parser_free(parser);
    puts("all RTP parser tests passed");
    return 0;
}
