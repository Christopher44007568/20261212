#ifndef RTMP_CHUNK_H
#define RTMP_CHUNK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RTMP_CHUNK_SCHEMA "rtmp-chunk-record/1"
#define RTMP_CONNECTION_ID_CAP 64
#define RTMP_STREAM_TABLE_CAPACITY 2048

#define RTMP_DEFAULT_CHUNK_SIZE 128u
#define RTMP_MIN_CHUNK_SIZE 128u
#define RTMP_MAX_CHUNK_SIZE 65536u

typedef enum rtmp_status {
    RTMP_OK = 0,
    RTMP_ERR_INVALID_ARGUMENT = 1,
    RTMP_ERR_PROTOCOL = 2,
    RTMP_ERR_TRUNCATED = 3,
    RTMP_ERR_LIMIT = 4,
    RTMP_ERR_INTERNAL = 5
} rtmp_status;

typedef enum rtmp_error_code {
    RTMP_ERROR_NONE = 0,
    RTMP_ERROR_TRUNCATED_HEADER,
    RTMP_ERROR_TRUNCATED_PAYLOAD,
    RTMP_ERROR_TYPE3_WITHOUT_HEADER,
    RTMP_ERROR_MESSAGE_LENGTH_MISMATCH,
    RTMP_ERROR_INVALID_CHUNK_SIZE,
    RTMP_ERROR_TOO_MANY_STREAMS,
    RTMP_ERROR_HEADER_TOO_LONG,
    RTMP_ERROR_INVALID_HEADER,
    RTMP_ERROR_INVALID_ARGUMENT
} rtmp_error_code;

typedef enum rtmp_boundary {
    RTMP_BOUNDARY_FIRST = 0,
    RTMP_BOUNDARY_MIDDLE = 1,
    RTMP_BOUNDARY_LAST = 2,
    RTMP_BOUNDARY_SINGLE = 3
} rtmp_boundary;

typedef enum rtmp_timestamp_source {
    RTMP_TIMESTAMP_ABSOLUTE = 0,
    RTMP_TIMESTAMP_DELTA = 1,
    RTMP_TIMESTAMP_INHERITED = 2
} rtmp_timestamp_source;

typedef struct rtmp_chunk_event {
    uint64_t sequence;
    uint64_t offset;
    uint64_t header_end;
    uint64_t payload_offset;
    uint64_t payload_end;

    uint32_t connection_generation;
    const char *connection_id;

    uint32_t csid;
    uint32_t message_stream_id;
    uint8_t fmt;
    uint8_t header_length;
    uint8_t message_type;
    uint8_t boundary;
    uint8_t timestamp_source;
    uint8_t extended_timestamp;
    uint8_t message_type_known;

    uint32_t timestamp;
    uint32_t timestamp_field;
    uint32_t message_length;
    uint32_t chunk_payload_length;
    uint32_t message_offset;
    uint32_t fragment_index;
    uint32_t message_chunk_count;

    uint8_t message_start;
    uint8_t message_complete;
    uint8_t empty_message;
    uint32_t abort_target_csid;
} rtmp_chunk_event;

typedef struct rtmp_payload_slice {
    uint64_t offset;
    uint32_t csid;
    uint32_t message_stream_id;
    uint32_t message_type;
    uint32_t timestamp;
    uint32_t message_length;
    uint32_t message_offset;
} rtmp_payload_slice;

typedef void (*rtmp_chunk_callback)(const rtmp_chunk_event *event, void *user_data);
typedef void (*rtmp_payload_callback)(
    const rtmp_payload_slice *slice,
    const uint8_t *data,
    size_t length,
    void *user_data
);

typedef struct rtmp_config {
    const char *connection_id;
    uint32_t generation;
    rtmp_chunk_callback on_chunk;
    rtmp_payload_callback on_payload;
    void *user_data;
} rtmp_config;

typedef struct rtmp_error {
    rtmp_status status;
    rtmp_error_code code;
    uint64_t offset;
    uint64_t chunk_offset;
    uint32_t csid;
    char message[128];
} rtmp_error;

typedef struct rtmp_parser rtmp_parser;

rtmp_parser *rtmp_parser_new(const rtmp_config *config);
void rtmp_parser_free(rtmp_parser *parser);

rtmp_status rtmp_parser_feed(rtmp_parser *parser, const void *data, size_t length);
rtmp_status rtmp_parser_finish(rtmp_parser *parser);
void rtmp_parser_reconnect(rtmp_parser *parser, const char *connection_id);

uint32_t rtmp_parser_generation(const rtmp_parser *parser);
const rtmp_error *rtmp_parser_last_error(const rtmp_parser *parser);
size_t rtmp_parser_state_bytes(const rtmp_parser *parser);

const char *rtmp_status_name(rtmp_status status);
const char *rtmp_error_code_name(rtmp_error_code code);
const char *rtmp_boundary_name(rtmp_boundary boundary);
const char *rtmp_timestamp_source_name(rtmp_timestamp_source source);
const char *rtmp_message_type_name(uint8_t message_type);

#ifdef __cplusplus
}
#endif

#endif
