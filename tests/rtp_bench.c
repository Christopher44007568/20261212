#define _POSIX_C_SOURCE 199309L

#include "rtp_parser.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define PACKET_SIZE 64u
#define STREAM_COUNT 256u
#define ITERATIONS 4000000u

static uint64_t monotonic_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

int main(void)
{
    uint8_t *packets = malloc((size_t)STREAM_COUNT * PACKET_SIZE);
    if (packets == NULL) {
        return 1;
    }

    for (uint32_t stream = 0; stream < STREAM_COUNT; ++stream) {
        uint8_t *packet = packets + (size_t)stream * PACKET_SIZE;
        packet[0] = 0xb0;
        packet[1] = 0x60;
        packet[2] = 0;
        packet[3] = (uint8_t)stream;
        packet[4] = 0;
        packet[5] = 0;
        packet[6] = 0;
        packet[7] = 1;
        packet[8] = 0x0a;
        packet[9] = 0x0b;
        packet[10] = 0x0c;
        packet[11] = (uint8_t)stream;
        packet[12] = 0xbe;
        packet[13] = 0xde;
        packet[14] = 0;
        packet[15] = 1;
        for (uint32_t i = 16; i < 20; ++i) {
            packet[i] = (uint8_t)i;
        }
        for (uint32_t i = 20; i < PACKET_SIZE; ++i) {
            packet[i] = (uint8_t)i;
        }
        packet[PACKET_SIZE - 1] = 4;
    }

    rtp_parser *parser = rtp_parser_new();
    if (parser == NULL) {
        free(packets);
        return 1;
    }

    volatile uint32_t checksum = 0;
    const uint64_t started = monotonic_seconds();
    for (uint32_t iteration = 0; iteration < ITERATIONS; ++iteration) {
        const uint32_t stream = iteration & (STREAM_COUNT - 1u);
        const uint32_t per_stream_index = iteration / STREAM_COUNT;
        uint8_t *packet = packets + (size_t)stream * PACKET_SIZE;
        packet[2] = (uint8_t)(per_stream_index >> 8);
        packet[3] = (uint8_t)per_stream_index;

        rtp_packet_info info;
        int status = rtp_parse_packet(parser, packet, PACKET_SIZE, &info);
        if (status != RTP_OK ||
            info.extension_range.start != 12 ||
            info.extension_range.end != 20 ||
            info.payload_range.start != 20 ||
            info.payload_range.end != 60 ||
            info.padding_range.start != 60 ||
            info.padding_range.end != 64) {
            rtp_parser_free(parser);
            free(packets);
            return 2;
        }
        checksum += info.sequence_number + info.ssrc;
    }
    const uint64_t ended = monotonic_seconds();

    const double seconds = (double)(ended - started) / 1000000000.0;
    const uint64_t bytes = (uint64_t)ITERATIONS * PACKET_SIZE;
    const double megabytes_per_second =
        ((double)bytes / (1024.0 * 1024.0)) / seconds;

    printf("parsed %" PRIu64 " bytes in %.3f s\n", bytes, seconds);
    printf("throughput %.1f MiB/s (%.1f MB/s)\n",
           megabytes_per_second,
           (double)bytes / 1000000.0 / seconds);
    printf("stream state size %zu bytes; checksum %" PRIu32 "\n",
           rtp_stream_state_size(), checksum);

    rtp_parser_free(parser);
    free(packets);
    return megabytes_per_second >= 600.0 ? 0 : 3;
}
