#define _POSIX_C_SOURCE 199309L

#include "../dhcp_parser.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TARGET_MBS 250.0

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(void) {
    printf("parser state: %zu bytes (limit 65536)\n", sizeof(dhcp_parser_t));
    if (sizeof(dhcp_parser_t) >= 64 * 1024) {
        printf("FAIL: state too large\n");
        return 1;
    }

    /* one realistic discover message */
    uint8_t msg[512];
    size_t len = 0;
    for (size_t i = 0; i < DHCP_HEADER_LEN; i++)
        msg[len++] = (uint8_t)(i * 31 + 7);
    static const uint8_t cookie[4] = {99, 130, 83, 99};
    memcpy(msg + len, cookie, 4);
    len += 4;
    msg[len++] = 53;
    msg[len++] = 1;
    msg[len++] = 1;
    msg[len++] = 55;
    msg[len++] = 6;
    memcpy(msg + len, "\1\3\6\17\63\72", 6);
    len += 6;
    msg[len++] = 12;
    msg[len++] = 8;
    memcpy(msg + len, "hostname", 8);
    len += 8;
    msg[len++] = 43;
    msg[len++] = 32;
    for (int i = 0; i < 32; i++)
        msg[len++] = (uint8_t)i;
    msg[len++] = 255;

    /* stream of back-to-back messages, parsed per message */
    const size_t total = 256ull * 1024 * 1024;
    uint8_t *stream = malloc(total);
    if (!stream)
        return 1;
    size_t off = 0;
    while (off + len <= total) {
        memcpy(stream + off, msg, len);
        off += len;
    }

    double best = 0;
    for (int rep = 0; rep < 3; rep++) {
        double t0 = now_sec();
        size_t pos = 0;
        uint64_t opt_total = 0;
        while (pos < off) {
            dhcp_parser_t p;
            dhcp_parser_init(&p);
            size_t used = dhcp_parser_feed(&p, stream + pos, off - pos);
            dhcp_parser_finish(&p);
            opt_total += p.result.option_count;
            dhcp_result_free(&p.result);
            pos += used;
        }
        double dt = now_sec() - t0;
        double mbs = (double)off / (1024.0 * 1024.0) / dt;
        if (mbs > best)
            best = mbs;
        if (opt_total == 0)
            return 1;
    }
    printf("throughput: %.0f MB/s (target >= %.0f MB/s)\n", best, TARGET_MBS);
    free(stream);
    if (best < TARGET_MBS) {
        printf("FAIL: below target\n");
        return 1;
    }
    printf("PASS\n");
    return 0;
}
