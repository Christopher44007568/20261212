#include "rtmp_chunk.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RTMP_PHASE_HEADER 0
#define RTMP_PHASE_PAYLOAD 1
#define RTMP_HEADER_CAP 24

#define HEADER_PARSE_MORE 100
#define HEADER_PARSE_OK 0
#define HEADER_PARSE_ERROR (-1)

typedef struct rtmp_stream_state {
    uint32_t csid;
    uint32_t message_stream_id;
    uint32_t message_length;
    uint32_t remaining;
    uint32_t received;
    uint32_t last_timestamp;
    uint32_t last_timestamp_field;
    uint32_t last_effective_delta;
    uint32_t chunk_index;
    uint8_t has_header;
    uint8_t last_fmt;
    uint8_t message_type;
} rtmp_stream_state;

typedef struct rtmp_pending_chunk {
    rtmp_chunk_event event;
    uint32_t payload_remaining;
    uint32_t stream_slot;
    uint8_t control_capture[4];
    uint8_t control_length;
} rtmp_pending_chunk;

struct rtmp_parser {
    char connection_id[RTMP_CONNECTION_ID_CAP];
    uint32_t generation;
    uint32_t chunk_size;
    uint64_t total_bytes;
    uint64_t chunk_start;
    uint64_t sequence;

    uint8_t header[RTMP_HEADER_CAP];
    uint8_t header_length;
    uint8_t phase;

    rtmp_stream_state streams[RTMP_STREAM_TABLE_CAPACITY];
    uint32_t stream_count;

    rtmp_chunk_callback on_chunk;
    rtmp_payload_callback on_payload;
    void *user_data;

    rtmp_error error;
    int fatal;
    rtmp_pending_chunk pending;
};

_Static_assert(
    sizeof(rtmp_parser) < 128u * 1024u,
    "one RTMP connection parser state must remain below 128 KiB"
);

typedef struct parsed_header {
    uint8_t fmt;
    uint8_t basic_length;
    uint8_t message_header_length;
    uint8_t header_length;
    uint8_t extended;
    uint32_t csid;
    uint32_t timestamp_field;
    uint32_t message_length;
    uint32_t message_stream_id;
    uint8_t message_type;
} parsed_header;

static uint32_t read_be24(const uint8_t *p) {
    return ((uint32_t)p[0] << 16) | ((uint32_t)p[1] << 8) | (uint32_t)p[2];
}

static uint32_t read_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static uint32_t read_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void copy_connection_id(rtmp_parser *parser, const char *connection_id) {
    if (connection_id == NULL || connection_id[0] == '\0') {
        connection_id = "rtmp-connection";
    }
    size_t length = strlen(connection_id);
    if (length >= sizeof(parser->connection_id)) {
        length = sizeof(parser->connection_id) - 1;
    }
    memcpy(parser->connection_id, connection_id, length);
    parser->connection_id[length] = '\0';
}

static void set_parser_error(
    rtmp_parser *parser,
    rtmp_status status,
    rtmp_error_code code,
    uint64_t offset,
    uint64_t chunk_offset,
    uint32_t csid,
    const char *format,
    ...
) {
    va_list args;
    parser->fatal = 1;
    parser->error.status = status;
    parser->error.code = code;
    parser->error.offset = offset;
    parser->error.chunk_offset = chunk_offset;
    parser->error.csid = csid;

    va_start(args, format);
    vsnprintf(parser->error.message, sizeof(parser->error.message), format, args);
    va_end(args);
}

static int inspect_header(const uint8_t *bytes, uint8_t length, parsed_header *header) {
    memset(header, 0, sizeof(*header));

    if (length < 1) {
        return HEADER_PARSE_MORE;
    }

    uint8_t first = bytes[0];
    header->fmt = (uint8_t)(first >> 6);
    uint8_t stream_encoding = (uint8_t)(first & 0x3f);

    if (stream_encoding == 0) {
        if (length < 2) {
            return HEADER_PARSE_MORE;
        }
        header->basic_length = 2;
        header->csid = (uint32_t)bytes[1] + 64u;
    } else if (stream_encoding == 1) {
        if (length < 3) {
            return HEADER_PARSE_MORE;
        }
        header->basic_length = 3;
        header->csid = (uint32_t)bytes[1] + ((uint32_t)bytes[2] << 8) + 64u;
    } else {
        header->basic_length = 1;
        header->csid = stream_encoding;
    }

    switch (header->fmt) {
        case 0:
            header->message_header_length = 11;
            break;
        case 1:
            header->message_header_length = 7;
            break;
        case 2:
            header->message_header_length = 3;
            break;
        default:
            header->message_header_length = 0;
            break;
    }

    uint16_t required = (uint16_t)(header->basic_length + header->message_header_length);
    if (length < required) {
        return HEADER_PARSE_MORE;
    }

    if (header->fmt <= 2) {
        size_t timestamp_offset = header->basic_length;
        header->timestamp_field = read_be24(bytes + timestamp_offset);
        if (header->timestamp_field == 0x00ffffffu) {
            header->extended = 1;
            required = (uint16_t)(required + 4);
            if (length < required) {
                return HEADER_PARSE_MORE;
            }
        }
    }

    header->header_length = (uint8_t)required;

    if (header->fmt == 0) {
        size_t length_offset = header->basic_length + 3;
        header->message_length = read_be24(bytes + length_offset);
        header->message_type = bytes[header->basic_length + 6];
        header->message_stream_id = read_le32(bytes + header->basic_length + 7);
    } else if (header->fmt == 1) {
        size_t length_offset = header->basic_length + 3;
        header->message_length = read_be24(bytes + length_offset);
        header->message_type = bytes[header->basic_length + 6];
    }

    return HEADER_PARSE_OK;
}

static int message_type_is_known(uint8_t type) {
    switch (type) {
        case 1:
        case 2:
        case 3:
        case 4:
        case 5:
        case 6:
        case 8:
        case 9:
        case 12:
        case 15:
        case 16:
        case 17:
        case 18:
        case 20:
        case 22:
            return 1;
        default:
            return 0;
    }
}

static rtmp_stream_state *find_stream(
    rtmp_parser *parser,
    uint32_t csid,
    int create
) {
    uint32_t mask = RTMP_STREAM_TABLE_CAPACITY - 1u;
    uint32_t position = (csid * 0x9e3779b9u) & mask;

    for (;;) {
        rtmp_stream_state *stream = &parser->streams[position];
        if (stream->csid == csid) {
            return stream;
        }
        if (stream->csid == 0) {
            if (!create) {
                return NULL;
            }
            if (parser->stream_count >= RTMP_STREAM_TABLE_CAPACITY) {
                set_parser_error(
                    parser,
                    RTMP_ERR_LIMIT,
                    RTMP_ERROR_TOO_MANY_STREAMS,
                    parser->chunk_start,
                    parser->chunk_start,
                    csid,
                    "too many distinct RTMP chunk streams in one connection"
                );
                return NULL;
            }
            memset(stream, 0, sizeof(*stream));
            stream->csid = csid;
            parser->stream_count += 1;
            return stream;
        }
        position = (position + 1u) & mask;
    }
}

static rtmp_status begin_chunk(rtmp_parser *parser, const parsed_header *header) {
    int create_stream = header->fmt != 3;
    rtmp_stream_state *stream = find_stream(parser, header->csid, create_stream);
    if (stream == NULL) {
        if (header->fmt == 3) {
            set_parser_error(
                parser,
                RTMP_ERR_PROTOCOL,
                RTMP_ERROR_TYPE3_WITHOUT_HEADER,
                parser->chunk_start,
                parser->chunk_start,
                header->csid,
                "Type 3 chunk precedes any header on chunk stream %u",
                header->csid
            );
            return RTMP_ERR_PROTOCOL;
        }
        return parser->error.status;
    }

    if (header->fmt == 3 && !stream->has_header) {
        set_parser_error(
            parser,
            RTMP_ERR_PROTOCOL,
            RTMP_ERROR_TYPE3_WITHOUT_HEADER,
            parser->chunk_start,
            parser->chunk_start,
            header->csid,
            "Type 3 chunk precedes any header on chunk stream %u",
            header->csid
        );
        return RTMP_ERR_PROTOCOL;
    }

    memset(&parser->pending, 0, sizeof(parser->pending));
    rtmp_chunk_event *event = &parser->pending.event;
    event->connection_id = parser->connection_id;
    event->connection_generation = parser->generation;
    event->sequence = parser->sequence++;
    event->offset = parser->chunk_start;
    event->header_end = parser->total_bytes;
    event->payload_offset = parser->total_bytes;
    event->header_length = header->header_length;
    event->csid = header->csid;
    event->fmt = header->fmt;
    event->extended_timestamp = header->extended;
    event->timestamp_field = header->timestamp_field;
    event->message_type_known = message_type_is_known(header->message_type);

    int continues_message = stream->has_header && stream->remaining != 0;
    uint32_t chunk_length = 0;

    if (continues_message) {
        if ((header->fmt == 0 || header->fmt == 1) &&
            header->message_length != stream->message_length) {
            uint64_t length_offset =
                parser->chunk_start + header->basic_length + 3u;
            set_parser_error(
                parser,
                RTMP_ERR_PROTOCOL,
                RTMP_ERROR_MESSAGE_LENGTH_MISMATCH,
                length_offset,
                parser->chunk_start,
                header->csid,
                "message length %u in chunk header does not match open message length %u",
                header->message_length,
                stream->message_length
            );
            return RTMP_ERR_PROTOCOL;
        }

        chunk_length = stream->remaining < parser->chunk_size
                          ? stream->remaining
                          : parser->chunk_size;

        event->message_stream_id = stream->message_stream_id;
        event->message_type = stream->message_type;
        event->message_length = stream->message_length;
        event->timestamp = stream->last_timestamp;
        event->timestamp_field = stream->last_timestamp_field;
        event->timestamp_source = RTMP_TIMESTAMP_INHERITED;
        event->message_offset = stream->received;
        event->fragment_index = stream->chunk_index;
        event->message_type_known = message_type_is_known(stream->message_type);
    } else {
        uint32_t timestamp = 0;
        rtmp_timestamp_source source = RTMP_TIMESTAMP_ABSOLUTE;

        if (header->fmt == 0) {
            timestamp = header->extended
                            ? read_be32(parser->header + header->basic_length +
                                             header->message_header_length)
                            : header->timestamp_field;
            stream->message_stream_id = header->message_stream_id;
            stream->message_length = header->message_length;
            stream->message_type = header->message_type;
            stream->last_effective_delta = timestamp;
            source = RTMP_TIMESTAMP_ABSOLUTE;
        } else if (header->fmt == 1 || header->fmt == 2) {
            uint32_t delta = header->extended
                                 ? read_be32(parser->header +
                                                  header->basic_length +
                                                  header->message_header_length)
                                 : header->timestamp_field;
            timestamp = stream->last_timestamp + delta;
            stream->last_effective_delta = delta;
            source = RTMP_TIMESTAMP_DELTA;
            if (header->fmt == 1) {
                stream->message_length = header->message_length;
                stream->message_type = header->message_type;
            }
        } else {
            timestamp = stream->last_timestamp + stream->last_effective_delta;
            source = RTMP_TIMESTAMP_INHERITED;
        }

        stream->has_header = 1;
        stream->last_fmt = header->fmt;
        stream->last_timestamp = timestamp;
        stream->last_timestamp_field = header->timestamp_field;
        stream->remaining = stream->message_length;
        stream->received = 0;
        stream->chunk_index = 0;

        chunk_length = stream->message_length < parser->chunk_size
                           ? stream->message_length
                           : parser->chunk_size;

        event->message_stream_id = stream->message_stream_id;
        event->message_type = stream->message_type;
        event->message_length = stream->message_length;
        event->timestamp = timestamp;
        event->timestamp_source = (uint8_t)source;
        event->message_offset = 0;
        event->fragment_index = 0;
        event->message_type_known = message_type_is_known(stream->message_type);
    }

    event->chunk_payload_length = chunk_length;
    event->empty_message = (stream->message_length == 0);

    parser->pending.stream_slot = (uint32_t)(stream - parser->streams);
    parser->pending.payload_remaining = chunk_length;
    parser->phase = RTMP_PHASE_PAYLOAD;
    return RTMP_OK;
}

static void complete_chunk(rtmp_parser *parser) {
    rtmp_pending_chunk *pending = &parser->pending;
    rtmp_chunk_event *event = &pending->event;
    rtmp_stream_state *stream = &parser->streams[pending->stream_slot];

    int message_complete = (stream->remaining == 0);
    event->payload_end = parser->total_bytes;
    event->message_start = (event->fragment_index == 0);
    event->message_complete = (uint8_t)message_complete;

    if (message_complete) {
        event->boundary = event->fragment_index == 0
                              ? RTMP_BOUNDARY_SINGLE
                              : RTMP_BOUNDARY_LAST;
        event->message_chunk_count = stream->chunk_index + 1u;
    } else {
        event->boundary = event->fragment_index == 0
                              ? RTMP_BOUNDARY_FIRST
                              : RTMP_BOUNDARY_MIDDLE;
        event->message_chunk_count = stream->chunk_index + 1u;
    }
    stream->chunk_index += 1;

    if (message_complete && event->csid == 2 &&
        event->message_length == 4 &&
        (event->message_type == 1 || event->message_type == 2)) {
        if (pending->control_length != 4) {
            set_parser_error(
                parser,
                RTMP_ERR_PROTOCOL,
                RTMP_ERROR_INVALID_HEADER,
                event->payload_offset,
                event->offset,
                event->csid,
                "protocol control message payload was truncated"
            );
            return;
        }

        uint32_t control_value = read_be32(pending->control_capture);
        if (event->message_type == 1) {
            if (control_value < RTMP_MIN_CHUNK_SIZE ||
                control_value > RTMP_MAX_CHUNK_SIZE) {
                set_parser_error(
                    parser,
                    RTMP_ERR_PROTOCOL,
                    RTMP_ERROR_INVALID_CHUNK_SIZE,
                    event->payload_offset,
                    event->offset,
                    event->csid,
                    "invalid Set Chunk Size %u; accepted range is %u..%u",
                    control_value,
                    RTMP_MIN_CHUNK_SIZE,
                    RTMP_MAX_CHUNK_SIZE
                );
                return;
            }
            parser->chunk_size = control_value;
        } else {
            event->abort_target_csid = control_value;
            rtmp_stream_state *target = find_stream(parser, control_value, 0);
            if (target != NULL) {
                target->remaining = 0;
                target->received = 0;
                target->chunk_index = 0;
            }
        }
    }

    if (parser->on_chunk != NULL) {
        parser->on_chunk(event, parser->user_data);
    }

    memset(pending, 0, sizeof(*pending));
    parser->phase = RTMP_PHASE_HEADER;
    parser->header_length = 0;
}

rtmp_parser *rtmp_parser_new(const rtmp_config *config) {
    rtmp_parser *parser = calloc(1, sizeof(*parser));
    if (parser == NULL) {
        return NULL;
    }

    parser->chunk_size = RTMP_DEFAULT_CHUNK_SIZE;
    parser->generation = 1;
    parser->phase = RTMP_PHASE_HEADER;
    copy_connection_id(parser, config != NULL ? config->connection_id : NULL);

    if (config != NULL) {
        parser->generation = config->generation != 0 ? config->generation : 1;
        parser->on_chunk = config->on_chunk;
        parser->on_payload = config->on_payload;
        parser->user_data = config->user_data;
    }

    return parser;
}

void rtmp_parser_free(rtmp_parser *parser) {
    free(parser);
}

rtmp_status rtmp_parser_feed(rtmp_parser *parser, const void *data, size_t length) {
    if (parser == NULL) {
        return RTMP_ERR_INVALID_ARGUMENT;
    }
    if (parser->fatal) {
        return parser->error.status;
    }
    if (data == NULL || length == 0) {
        return RTMP_OK;
    }

    const uint8_t *cursor = (const uint8_t *)data;
    size_t available = length;

    while (available > 0 && !parser->fatal) {
        if (parser->phase == RTMP_PHASE_HEADER) {
            if (parser->header_length == 0) {
                parser->chunk_start = parser->total_bytes;
            }
            if (parser->header_length >= RTMP_HEADER_CAP) {
                set_parser_error(
                    parser,
                    RTMP_ERR_PROTOCOL,
                    RTMP_ERROR_HEADER_TOO_LONG,
                    parser->total_bytes,
                    parser->chunk_start,
                    0,
                    "RTMP chunk header exceeds %d bytes",
                    RTMP_HEADER_CAP
                );
                return RTMP_ERR_PROTOCOL;
            }

            parser->header[parser->header_length++] = *cursor++;
            available -= 1;
            parser->total_bytes += 1;

            parsed_header header;
            int parse_result = inspect_header(
                parser->header,
                parser->header_length,
                &header
            );
            if (parse_result == HEADER_PARSE_MORE) {
                continue;
            }
            if (parse_result != HEADER_PARSE_OK) {
                set_parser_error(
                    parser,
                    RTMP_ERR_PROTOCOL,
                    RTMP_ERROR_INVALID_HEADER,
                    parser->total_bytes,
                    parser->chunk_start,
                    0,
                    "invalid RTMP chunk header"
                );
                return RTMP_ERR_PROTOCOL;
            }

            rtmp_status status = begin_chunk(parser, &header);
            if (status != RTMP_OK) {
                return status;
            }
        }

        rtmp_pending_chunk *pending = &parser->pending;
        if (pending->payload_remaining == 0) {
            complete_chunk(parser);
            if (parser->fatal) {
                return parser->error.status;
            }
            continue;
        }

        size_t take = available;
        if (take > pending->payload_remaining) {
            take = pending->payload_remaining;
        }

        rtmp_chunk_event *event = &pending->event;
        rtmp_stream_state *stream = &parser->streams[pending->stream_slot];

        if (parser->on_payload != NULL) {
            rtmp_payload_slice slice;
            memset(&slice, 0, sizeof(slice));
            slice.offset = parser->total_bytes;
            slice.csid = event->csid;
            slice.message_stream_id = event->message_stream_id;
            slice.message_type = event->message_type;
            slice.timestamp = event->timestamp;
            slice.message_length = event->message_length;
            slice.message_offset = stream->received;
            parser->on_payload(&slice, cursor, take, parser->user_data);
        }

        if (event->csid == 2 && event->message_length == 4 &&
            (event->message_type == 1 || event->message_type == 2) &&
            pending->control_length < 4) {
            size_t capture = take;
            if (capture > (size_t)(4 - pending->control_length)) {
                capture = 4 - pending->control_length;
            }
            memcpy(pending->control_capture + pending->control_length, cursor, capture);
            pending->control_length = (uint8_t)(pending->control_length + capture);
        }

        parser->total_bytes += take;
        cursor += take;
        available -= take;
        stream->received += (uint32_t)take;
        stream->remaining -= (uint32_t)take;
        pending->payload_remaining -= (uint32_t)take;
        event->payload_end = parser->total_bytes;

        if (pending->payload_remaining == 0) {
            complete_chunk(parser);
            if (parser->fatal) {
                return parser->error.status;
            }
        }
    }

    return parser->fatal ? parser->error.status : RTMP_OK;
}

rtmp_status rtmp_parser_finish(rtmp_parser *parser) {
    if (parser == NULL) {
        return RTMP_ERR_INVALID_ARGUMENT;
    }
    if (parser->fatal) {
        return parser->error.status;
    }

    if (parser->phase == RTMP_PHASE_HEADER && parser->header_length > 0) {
        set_parser_error(
            parser,
            RTMP_ERR_TRUNCATED,
            RTMP_ERROR_TRUNCATED_HEADER,
            parser->total_bytes,
            parser->chunk_start,
            0,
            "truncated RTMP chunk header at end of connection"
        );
        return RTMP_ERR_TRUNCATED;
    }

    if (parser->phase == RTMP_PHASE_PAYLOAD &&
        parser->pending.payload_remaining != 0) {
        rtmp_chunk_event *event = &parser->pending.event;
        set_parser_error(
            parser,
            RTMP_ERR_TRUNCATED,
            RTMP_ERROR_TRUNCATED_PAYLOAD,
            parser->total_bytes,
            event->offset,
            event->csid,
            "truncated RTMP chunk payload at end of connection"
        );
        return RTMP_ERR_TRUNCATED;
    }

    return RTMP_OK;
}

void rtmp_parser_reconnect(rtmp_parser *parser, const char *connection_id) {
    if (parser == NULL) {
        return;
    }

    rtmp_chunk_callback on_chunk = parser->on_chunk;
    rtmp_payload_callback on_payload = parser->on_payload;
    void *user_data = parser->user_data;
    uint32_t generation = parser->generation + 1u;
    char previous_id[RTMP_CONNECTION_ID_CAP];
    memcpy(previous_id, parser->connection_id, sizeof(previous_id));

    memset(parser, 0, sizeof(*parser));
    parser->on_chunk = on_chunk;
    parser->on_payload = on_payload;
    parser->user_data = user_data;
    parser->generation = generation;
    parser->chunk_size = RTMP_DEFAULT_CHUNK_SIZE;
    parser->phase = RTMP_PHASE_HEADER;
    copy_connection_id(parser, connection_id != NULL ? connection_id : previous_id);
}

uint32_t rtmp_parser_generation(const rtmp_parser *parser) {
    return parser != NULL ? parser->generation : 0;
}

const rtmp_error *rtmp_parser_last_error(const rtmp_parser *parser) {
    return parser != NULL ? &parser->error : NULL;
}

size_t rtmp_parser_state_bytes(const rtmp_parser *parser) {
    return parser != NULL ? sizeof(*parser) : sizeof(rtmp_parser);
}

const char *rtmp_status_name(rtmp_status status) {
    switch (status) {
        case RTMP_OK: return "ok";
        case RTMP_ERR_INVALID_ARGUMENT: return "invalid_argument";
        case RTMP_ERR_PROTOCOL: return "protocol_error";
        case RTMP_ERR_TRUNCATED: return "truncated";
        case RTMP_ERR_LIMIT: return "limit";
        case RTMP_ERR_INTERNAL: return "internal";
    }
    return "unknown";
}

const char *rtmp_error_code_name(rtmp_error_code code) {
    switch (code) {
        case RTMP_ERROR_NONE: return "none";
        case RTMP_ERROR_TRUNCATED_HEADER: return "truncated_header";
        case RTMP_ERROR_TRUNCATED_PAYLOAD: return "truncated_payload";
        case RTMP_ERROR_TYPE3_WITHOUT_HEADER: return "type3_without_header";
        case RTMP_ERROR_MESSAGE_LENGTH_MISMATCH: return "message_length_mismatch";
        case RTMP_ERROR_INVALID_CHUNK_SIZE: return "invalid_chunk_size";
        case RTMP_ERROR_TOO_MANY_STREAMS: return "too_many_streams";
        case RTMP_ERROR_HEADER_TOO_LONG: return "header_too_long";
        case RTMP_ERROR_INVALID_HEADER: return "invalid_header";
        case RTMP_ERROR_INVALID_ARGUMENT: return "invalid_argument";
    }
    return "unknown";
}

const char *rtmp_boundary_name(rtmp_boundary boundary) {
    switch (boundary) {
        case RTMP_BOUNDARY_FIRST: return "first";
        case RTMP_BOUNDARY_MIDDLE: return "middle";
        case RTMP_BOUNDARY_LAST: return "last";
        case RTMP_BOUNDARY_SINGLE: return "single";
    }
    return "unknown";
}

const char *rtmp_timestamp_source_name(rtmp_timestamp_source source) {
    switch (source) {
        case RTMP_TIMESTAMP_ABSOLUTE: return "absolute";
        case RTMP_TIMESTAMP_DELTA: return "delta";
        case RTMP_TIMESTAMP_INHERITED: return "inherited";
    }
    return "unknown";
}

const char *rtmp_message_type_name(uint8_t message_type) {
    switch (message_type) {
        case 1: return "set_chunk_size";
        case 2: return "abort_message";
        case 3: return "acknowledgement";
        case 4: return "user_control";
        case 5: return "window_acknowledgement_size";
        case 6: return "set_peer_bandwidth";
        case 8: return "audio";
        case 9: return "video";
        case 12: return "data_amf0";
        case 15: return "flex_stream";
        case 16: return "shared_object_amf3";
        case 17: return "command_amf3";
        case 18: return "data_amf0";
        case 20: return "command_amf0";
        case 22: return "aggregate";
        default: return "unknown";
    }
}
