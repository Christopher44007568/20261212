#ifndef PLB_H
#define PLB_H

#include <stdint.h>

/*
 * Polyline batch file format (little-endian), version 1.
 *
 *   bytes 0..7   magic "PLBPOLY1"
 *   zero or more polyline blocks:
 *     u64 id
 *     u64 point_count        (0 is legal: an empty polyline)
 *     point_count * (f64 x, f64 y)
 *
 * A point is invalid when either coordinate is non-finite (NaN or
 * +/-infinity). Non-finite bytes are kept on the stream and only tested
 * with isfinite(); they are never converted to zero.
 */
#define PLB_MAGIC "PLBPOLY1"
#define PLB_MAGIC_LEN 8

#define PLB_TAIL_EMPTY 0
#define PLB_TAIL_FINITE 1
#define PLB_TAIL_NON_FINITE 2

#endif
