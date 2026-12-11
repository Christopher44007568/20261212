#include "rtp_parser.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_RTP_DATAGRAM 65535u
#define LENGTH_PREFIX_SIZE 4u

typedef struct read_buffer {
    uint8_t bytes[MAX_RTP_DATAGRAM];
    size_t length;
} read_buffer;

static int read_exact(FILE *input, uint8_t *destination, size_t length)
{
    size_t done = 0;
    while (done < length) {
        size_t count = fread(destination + done, 1, length - done, input);
        if (count == 0) {
            return ferror(input) ? -1 : (done == 0 ? 1 : -1);
        }
        done += count;
    }
    return 0;
}

static int read_frame(FILE *input, read_buffer *buffer, int *at_eof)
{
    uint8_t prefix[LENGTH_PREFIX_SIZE];
    int result = read_exact(input, prefix, sizeof(prefix));
    if (result == 1) {
        *at_eof = 1;
        return 0;
    }
    if (result != 0) {
        return -1;
    }

    uint32_t length = ((uint32_t)prefix[0] << 24) |
                      ((uint32_t)prefix[1] << 16) |
                      ((uint32_t)prefix[2] << 8) |
                      (uint32_t)prefix[3];
    if (length > MAX_RTP_DATAGRAM) {
        return -1;
    }

    buffer->length = length;
    if (length == 0) {
        return 0;
    }

    result = read_exact(input, buffer->bytes, length);
    if (result != 0) {
        return -1;
    }
    return 0;
}

static void append_reason(char *output, size_t output_size, uint32_t reasons)
{
    static const uint32_t reason_bits[] = {
        RTP_REASON_TRUNCATED_HEADER,
        RTP_REASON_BAD_VERSION,
        RTP_REASON_TRUNCATED_CSRCS,
        RTP_REASON_TRUNCATED_EXTENSION,
        RTP_REASON_TRUNCATED_PADDING,
        RTP_REASON_INVALID_PADDING_LENGTH,
        RTP_REASON_DUPLICATE,
        RTP_REASON_INVALID_ARGUMENT,
        RTP_REASON_OUT_OF_MEMORY,
    };

    size_t used = 0;
    for (size_t i = 0; i < sizeof(reason_bits) / sizeof(reason_bits[0]); ++i) {
        if ((reasons & reason_bits[i]) == 0) {
            continue;
        }

        int written = snprintf(output + used,
                               output_size - used,
                               "%s%s",
                               used == 0 ? "" : ",",
                               rtp_reason_name(reason_bits[i]));
        if (written < 0 || (size_t)written >= output_size - used) {
            return;
        }
        used += (size_t)written;
    }
}

static void print_range(FILE *output, const char *name, rtp_range range)
{
    fprintf(output, " %s=[%zu,%zu)", name, range.start, range.end);
}

static void print_packet(const rtp_packet_info *info)
{
    char reasons[192];
    reasons[0] = '\0';
    append_reason(reasons, sizeof(reasons), info->reasons);

    if (info->stream_id_present) {
        printf("stream_id=0x%08" PRIx32, info->ssrc);
    } else {
        printf("stream_id=unavailable");
    }

    if (info->sequence_number_present) {
        printf(" seq=%" PRIu16, info->sequence_number);
    } else {
        printf(" seq=unavailable");
    }

    if (info->timestamp_present) {
        printf(" timestamp=%" PRIu32, info->timestamp);
    } else {
        printf(" timestamp=unavailable");
    }

    if (info->payload_type_present) {
        printf(" payload_type=%" PRIu32, (uint32_t)info->payload_type);
    } else {
        printf(" payload_type=unavailable");
    }

    printf(" marker=%d", info->marker ? 1 : 0);
    print_range(stdout, "extension", info->extension_range);
    print_range(stdout, "padding", info->padding_range);
    print_range(stdout, "payload", info->payload_range);
    printf(" reasons=%s\n", reasons[0] == '\0' ? "none" : reasons);
}

int main(int argc, char **argv)
{
    FILE *input = stdin;
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--help") == 0)) {
        fprintf(stderr,
                "Usage: %s [file]\n"
                "Input frames use a 32-bit big-endian length prefix.\n",
                argc > 0 ? argv[0] : "rtp_tool");
        return argc == 2 && strcmp(argv[1], "--help") == 0 ? 0 : 2;
    }

    if (argc == 2) {
        input = fopen(argv[1], "rb");
        if (input == NULL) {
            perror("fopen");
            return 2;
        }
    }

    rtp_parser *parser = rtp_parser_new();
    if (parser == NULL) {
        fclose(input);
        fprintf(stderr, "parser allocation failed\n");
        return 1;
    }

    read_buffer *buffer = malloc(sizeof(*buffer));
    if (buffer == NULL) {
        rtp_parser_free(parser);
        fclose(input);
        fprintf(stderr, "input buffer allocation failed\n");
        return 1;
    }

    int at_eof = 0;
    int exit_status = 0;
    while (!at_eof) {
        if (read_frame(input, buffer, &at_eof) != 0) {
            fprintf(stderr, "truncated or invalid length-prefixed frame\n");
            exit_status = 2;
            break;
        }
        if (at_eof) {
            break;
        }

        rtp_packet_info info;
        int status = rtp_parse_packet(parser, buffer->bytes,
                                      buffer->length, &info);
        print_packet(&info);
        if (status == RTP_NO_MEMORY) {
            exit_status = 1;
            break;
        }
        if (status == RTP_INVALID_ARG) {
            exit_status = 2;
            break;
        }
    }

    free(buffer);
    rtp_parser_free(parser);
    if (input != stdin) {
        fclose(input);
    }
    return exit_status;
}
