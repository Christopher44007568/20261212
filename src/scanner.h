#ifndef SCANNER_H
#define SCANNER_H

#include <stdint.h>

#include "plb.h"

typedef struct {
    uint64_t id;
    uint64_t point_count;
    uint64_t valid_segments;
    uint64_t invalid_points;
    int64_t first_invalid;   /* -1 when every point is finite */
    int64_t last_invalid;    /* -1 when every point is finite */
    int tail;                /* PLB_TAIL_* */
    double total_length;
} PolyStats;

/* Called once per polyline block, in stream order. */
typedef int (*PolyStatsFn)(const PolyStats *stats, void *ctx);

/*
 * Streams one .plb file. Returns 0 on success and emits one callback per
 * polyline. A truncated file, bad magic or I/O failure returns -1.
 *
 * State is fully local to one block: every block starts from a cleared
 * accumulator and counters, so a single-point or empty block can never
 * inherit the length of the previous batch.
 */
int scan_file(const char *path, PolyStatsFn fn, void *ctx);

const char *tail_name(int tail);

#endif
