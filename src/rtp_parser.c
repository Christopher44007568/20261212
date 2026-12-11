#include "rtp_parser.h"

#include <stdlib.h>
#include <string.h>

#define RTP_VERSION 2u
#define RTP_FIXED_HEADER_SIZE 12u
#define RTP_DUPLICATE_WINDOW_SIZE 32768u

typedef struct rtp_stream_state {
    uint32_t ssrc;
    uint32_t highest_sequence;
    uint64_t extended_sequence;
    bool initialized;
    uint8_t seen[RTP_DUPLICATE_WINDOW_SIZE];
} rtp_stream_state;

struct rtp_parser {
    rtp_stream_state **table;
    size_t capacity;
    size_t stream_count;
};

typedef struct rtp_header_fields {
    uint8_t version;
    uint8_t csrc_count;
    bool padding;
    bool extension;
    bool marker;
    uint8_t payload_type;
    uint16_t sequence_number;
    uint32_t timestamp;
    uint32_t ssrc;
} rtp_header_fields;

static uint16_t read_u16(const uint8_t *data)
{
    return (uint16_t)(((uint16_t)data[0] << 8) | data[1]);
}

static uint32_t read_u32(const uint8_t *data)
{
    return ((uint32_t)data[0] << 24) |
           ((uint32_t)data[1] << 16) |
           ((uint32_t)data[2] << 8) |
           (uint32_t)data[3];
}

static void clear_ring_bitmap(uint8_t *seen, uint16_t start, uint16_t count)
{
    const uint16_t mask = RTP_DUPLICATE_WINDOW_SIZE - 1u;
    const uint16_t first_start = start & mask;
    const size_t first_count = (size_t)count <=
                               (RTP_DUPLICATE_WINDOW_SIZE - first_start)
                               ? (size_t)count
                               : (RTP_DUPLICATE_WINDOW_SIZE - first_start);

    memset(seen + first_start, 0, first_count);
    const size_t remaining = (size_t)count - first_count;
    if (remaining != 0) {
        memset(seen, 0, remaining);
    }
}

static uint64_t splitmix64(uint64_t value)
{
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

static size_t table_index(uint32_t ssrc, size_t capacity)
{
    return (size_t)(splitmix64(ssrc) & (uint64_t)(capacity - 1));
}

static rtp_stream_state *find_stream(const rtp_parser *parser, uint32_t ssrc)
{
    size_t index = table_index(ssrc, parser->capacity);

    while (parser->table[index] != NULL) {
        if (parser->table[index]->ssrc == ssrc) {
            return parser->table[index];
        }
        index = (index + 1) & (parser->capacity - 1);
    }
    return NULL;
}

static int resize_table(rtp_parser *parser)
{
    size_t new_capacity = parser->capacity * 2;
    rtp_stream_state **new_table = calloc(new_capacity, sizeof(*new_table));
    if (new_table == NULL) {
        return RTP_NO_MEMORY;
    }

    for (size_t i = 0; i < parser->capacity; ++i) {
        rtp_stream_state *stream = parser->table[i];
        if (stream == NULL) {
            continue;
        }

        size_t index = table_index(stream->ssrc, new_capacity);
        while (new_table[index] != NULL) {
            index = (index + 1) & (new_capacity - 1);
        }
        new_table[index] = stream;
    }

    free(parser->table);
    parser->table = new_table;
    parser->capacity = new_capacity;
    return RTP_OK;
}

static rtp_stream_state *create_stream(rtp_parser *parser, uint32_t ssrc)
{
    if (parser->stream_count * 10 >= parser->capacity * 7 &&
        resize_table(parser) != RTP_OK) {
        return NULL;
    }

    rtp_stream_state *stream = calloc(1, sizeof(*stream));
    if (stream == NULL) {
        return NULL;
    }

    stream->ssrc = ssrc;
    size_t index = table_index(ssrc, parser->capacity);
    while (parser->table[index] != NULL) {
        index = (index + 1) & (parser->capacity - 1);
    }

    parser->table[index] = stream;
    parser->stream_count++;
    return stream;
}

static bool is_duplicate(rtp_stream_state *stream, uint16_t sequence_number)
{
    const uint16_t base = (uint16_t)stream->highest_sequence;
    const uint16_t window_index = (uint16_t)(sequence_number &
                                             (RTP_DUPLICATE_WINDOW_SIZE - 1));

    if (!stream->initialized) {
        stream->initialized = true;
        stream->highest_sequence = sequence_number;
        stream->extended_sequence = sequence_number;
        stream->seen[window_index] = 1;
        return false;
    }

    const int32_t delta = (int32_t)(int16_t)(uint16_t)(sequence_number - base);

    if (delta > 0) {
        clear_ring_bitmap(stream->seen, (uint16_t)(base + 1u),
                          (uint16_t)delta);
        stream->highest_sequence = sequence_number;
        stream->extended_sequence += delta;
        stream->seen[window_index] = 1;
        return false;
    }

    if (stream->seen[window_index] != 0) {
        return true;
    }

    stream->seen[window_index] = 1;
    return false;
}

rtp_parser *rtp_parser_new(void)
{
    rtp_parser *parser = calloc(1, sizeof(*parser));
    if (parser == NULL) {
        return NULL;
    }

    parser->capacity = 16;
    parser->table = calloc(parser->capacity, sizeof(*parser->table));
    if (parser->table == NULL) {
        free(parser);
        return NULL;
    }
    return parser;
}

void rtp_parser_free(rtp_parser *parser)
{
    if (parser == NULL) {
        return;
    }

    for (size_t i = 0; i < parser->capacity; ++i) {
        free(parser->table[i]);
    }
    free(parser->table);
    free(parser);
}

size_t rtp_stream_state_size(void)
{
    return sizeof(rtp_stream_state);
}

const char *rtp_reason_name(uint32_t reason_bit)
{
    switch (reason_bit) {
    case RTP_REASON_TRUNCATED_HEADER:
        return "truncated_header";
    case RTP_REASON_BAD_VERSION:
        return "bad_version";
    case RTP_REASON_TRUNCATED_CSRCS:
        return "truncated_csrcs";
    case RTP_REASON_TRUNCATED_EXTENSION:
        return "truncated_extension";
    case RTP_REASON_TRUNCATED_PADDING:
        return "truncated_padding";
    case RTP_REASON_INVALID_PADDING_LENGTH:
        return "invalid_padding_length";
    case RTP_REASON_DUPLICATE:
        return "duplicate";
    case RTP_REASON_INVALID_ARGUMENT:
        return "invalid_argument";
    case RTP_REASON_OUT_OF_MEMORY:
        return "out_of_memory";
    default:
        return "unknown";
    }
}

int rtp_parse_packet(rtp_parser *parser,
                     const uint8_t *packet,
                     size_t packet_length,
                     rtp_packet_info *info)
{
    if (info == NULL) {
        return RTP_INVALID_ARG;
    }

    memset(info, 0, sizeof(*info));
    info->extension_range.start = 0;
    info->extension_range.end = 0;
    info->padding_range.start = 0;
    info->padding_range.end = 0;
    info->payload_range.start = 0;
    info->payload_range.end = 0;

    if (parser == NULL || (packet == NULL && packet_length != 0)) {
        info->reasons = RTP_REASON_INVALID_ARGUMENT;
        return RTP_INVALID_ARG;
    }

    if (packet_length < RTP_FIXED_HEADER_SIZE) {
        info->reasons = RTP_REASON_TRUNCATED_HEADER;
        return RTP_BAD_PACKET;
    }

    rtp_header_fields header;
    header.version = (uint8_t)(packet[0] >> 6);
    header.padding = (packet[0] & 0x20u) != 0;
    header.extension = (packet[0] & 0x10u) != 0;
    header.csrc_count = (uint8_t)(packet[0] & 0x0fu);
    header.marker = (packet[1] & 0x80u) != 0;
    header.payload_type = (uint8_t)(packet[1] & 0x7fu);
    header.sequence_number = read_u16(packet + 2);
    header.timestamp = read_u32(packet + 4);
    header.ssrc = read_u32(packet + 8);

    info->ssrc = header.ssrc;
    info->sequence_number = header.sequence_number;
    info->timestamp = header.timestamp;
    info->payload_type = header.payload_type;
    info->marker = header.marker;
    info->stream_id_present = true;
    info->sequence_number_present = true;
    info->timestamp_present = true;
    info->payload_type_present = true;
    info->padding_present = header.padding;
    info->extension_present = header.extension;

    if (header.version != RTP_VERSION) {
        info->reasons |= RTP_REASON_BAD_VERSION;
        return RTP_BAD_PACKET;
    }

    size_t offset = RTP_FIXED_HEADER_SIZE + (size_t)header.csrc_count * 4u;
    if (offset > packet_length) {
        info->reasons |= RTP_REASON_TRUNCATED_CSRCS;
        return RTP_BAD_PACKET;
    }

    if (header.extension) {
        if (offset + 4u > packet_length) {
            info->reasons |= RTP_REASON_TRUNCATED_EXTENSION;
            info->extension_range.start = offset;
            info->extension_range.end = packet_length;
            return RTP_BAD_PACKET;
        }

        const uint16_t extension_words = read_u16(packet + offset + 2u);
        const size_t extension_length = 4u + (size_t)extension_words * 4u;
        const size_t extension_end = offset + extension_length;

        info->extension_range.start = offset;
        if (extension_end > packet_length) {
            info->extension_range.end = packet_length;
            info->reasons |= RTP_REASON_TRUNCATED_EXTENSION;
            return RTP_BAD_PACKET;
        }

        info->extension_range.end = extension_end;
        offset = extension_end;
    }

    size_t payload_end = packet_length;

    if (header.padding) {
        if (offset >= packet_length) {
            info->reasons |= RTP_REASON_TRUNCATED_PADDING;
            return RTP_BAD_PACKET;
        }

        const size_t padding_length = packet[packet_length - 1u];
        const size_t bytes_after_header = packet_length - offset;
        if (padding_length == 0 || padding_length > bytes_after_header) {
            info->reasons |= RTP_REASON_INVALID_PADDING_LENGTH;
            return RTP_BAD_PACKET;
        }

        payload_end = packet_length - padding_length;
        info->padding_range.start = payload_end;
        info->padding_range.end = packet_length;
    }

    if (offset <= payload_end) {
        info->payload_range.start = offset;
        info->payload_range.end = payload_end;
    } else {
        info->reasons |= RTP_REASON_TRUNCATED_PADDING;
    }

    if (info->reasons != 0) {
        return RTP_BAD_PACKET;
    }

    rtp_stream_state *stream = find_stream(parser, header.ssrc);
    if (stream == NULL) {
        stream = create_stream(parser, header.ssrc);
        if (stream == NULL) {
            info->reasons |= RTP_REASON_OUT_OF_MEMORY;
            return RTP_NO_MEMORY;
        }
    }

    if (is_duplicate(stream, header.sequence_number)) {
        info->reasons |= RTP_REASON_DUPLICATE;
        return RTP_BAD_PACKET;
    }

    return RTP_OK;
}
