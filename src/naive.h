#ifndef NAIVE_H
#define NAIVE_H

#include "scanner.h"

/*
 * Reference "per-segment path": each coordinate and each segment is
 * handled through an independently invoked helper with no cross-segment
 * fusion, and every 16-byte record is pulled with its own unbuffered
 * read(). It produces the identical PolyStats stream as scan_file(); the
 * 8x requirement compares fused buffered batches against this baseline.
 */
int scan_file_naive(const char *path, PolyStatsFn fn, void *ctx);

#endif
