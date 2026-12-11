#ifndef RTP_PARSER_H
#define RTP_PARSER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RTP_REASON_NONE 0u
#define RTP_REASON_TRUNCATED_HEADER (1u << 0)
#define RTP_REASON_BAD_VERSION (1u << 1)
#define RTP_REASON_TRUNCATED_CSRCS (1u << 2)
#define RTP_REASON_TRUNCATED_EXTENSION (1u << 3)
#define RTP_REASON_TRUNCATED_PADDING (1u << 4)
#define RTP_REASON_INVALID_PADDING_LENGTH (1u << 5)
#define RTP_REASON_DUPLICATE (1u << 6)
#define RTP_REASON_INVALID_ARGUMENT (1u << 7)
#define RTP_REASON_OUT_OF_MEMORY (1u << 8)

#define RTP_OK 0
#define RTP_BAD_PACKET 1
#define RTP_INVALID_ARG 2
#define RTP_NO_MEMORY 3

typedef struct rtp_range {
    size_t start;
    size_t end;
} rtp_range;

typedef struct rtp_packet_info {
    uint32_t ssrc;
    uint16_t sequence_number;
    uint32_t timestamp;
    uint8_t payload_type;
    bool marker;

    bool stream_id_present;
    bool sequence_number_present;
    bool timestamp_present;
    bool payload_type_present;

    bool extension_present;
    bool padding_present;

    rtp_range extension_range;
    rtp_range padding_range;
    rtp_range payload_range;

    uint32_t reasons;
} rtp_packet_info;

typedef struct rtp_parser rtp_parser;

rtp_parser *rtp_parser_new(void);
void rtp_parser_free(rtp_parser *parser);

/*
 * Parses one RTP datagram. The parser never copies or inspects payload bytes.
 * When padding is marked, only the final padding-length byte is read.
 *
 * Duplicate detection is maintained independently for each SSRC. A malformed
 * packet does not modify stream state. Returning RTP_BAD_PACKET still fills all
 * fields that can be established without reading outside the datagram.
 */
int rtp_parse_packet(rtp_parser *parser,
                     const uint8_t *packet,
                     size_t packet_length,
                     rtp_packet_info *info);

size_t rtp_stream_state_size(void);
const char *rtp_reason_name(uint32_t reason_bit);

#ifdef __cplusplus
}
#endif

#endif
