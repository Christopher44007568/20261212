#define _POSIX_C_SOURCE 200809L

#include "naive.h"

#include <fcntl.h>
#include <math.h>
#include <string.h>
#include <unistd.h>

#include "kahan.h"
#include "plb.h"

static uint64_t naive_decode_u64(const unsigned char *p)
{
    uint64_t v = 0;
    for (int i = 7; i >= 0; i--)
        v = (v << 8) | p[i];
    return v;
}

/* No inline attribute: kept as a real per-record call boundary so this
 * translation unit genuinely walks the path segment by segment. */
__attribute__((noinline))
static int naive_read_record(int fd, void *buf, size_t n)
{
    unsigned char *dst = (unsigned char *)buf;
    while (n > 0) {
        ssize_t got = read(fd, dst, n);
        if (got < 0)
            return -1;
        if (got == 0)
            return 0;
        dst += got;
        n -= (size_t)got;
    }
    return 1;
}

__attribute__((noinline))
static double naive_segment_length(double px, double py,
                                   double x, double y)
{
    return hypot(x - px, y - py);
}

__attribute__((noinline))
static void naive_apply_segment(PolyStats *st, Kahan *acc,
                                double px, double py, int pfinite,
                                double x, double y, int finite,
                                uint64_t index)
{
    if (pfinite && finite) {
        kahan_add(acc, naive_segment_length(px, py, x, y));
        st->valid_segments++;
    }
    if (!finite) {
        st->invalid_points++;
        if (st->first_invalid < 0)
            st->first_invalid = (int64_t)index;
        st->last_invalid = (int64_t)index;
    }
}

static double naive_decode_f64(const unsigned char *p)
{
    uint64_t bits = naive_decode_u64(p);
    double v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

int scan_file_naive(const char *path, PolyStatsFn fn, void *ctx)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0)
        return -1;

    unsigned char magic[PLB_MAGIC_LEN];
    if (naive_read_record(fd, magic, PLB_MAGIC_LEN) != 1) {
        close(fd);
        return -1;
    }
    if (memcmp(magic, PLB_MAGIC, PLB_MAGIC_LEN) != 0) {
        close(fd);
        return -1;
    }

    for (;;) {
        unsigned char head[16];
        int rc = naive_read_record(fd, head, sizeof(head));
        if (rc == 0)
            break;
        if (rc < 0) {
            close(fd);
            return -1;
        }

        PolyStats st;
        memset(&st, 0, sizeof(st));
        st.first_invalid = -1;
        st.last_invalid = -1;
        st.tail = PLB_TAIL_EMPTY;
        st.id = naive_decode_u64(head);
        st.point_count = naive_decode_u64(head + 8);

        Kahan acc;
        kahan_init(&acc);

        double prev_x = 0.0;
        double prev_y = 0.0;
        int prev_finite = 0;

        for (uint64_t i = 0; i < st.point_count; i++) {
            unsigned char point[16];
            if (naive_read_record(fd, point, sizeof(point)) != 1) {
                close(fd);
                return -1;
            }
            double x = naive_decode_f64(point);
            double y = naive_decode_f64(point + 8);
            int finite = isfinite(x) && isfinite(y);

            if (i > 0) {
                naive_apply_segment(&st, &acc, prev_x, prev_y,
                                    prev_finite, x, y, finite, i);
            } else if (!finite) {
                st.invalid_points = 1;
                st.first_invalid = 0;
                st.last_invalid = 0;
            }

            prev_x = x;
            prev_y = y;
            prev_finite = finite;
            st.tail = finite ? PLB_TAIL_FINITE : PLB_TAIL_NON_FINITE;
        }

        st.total_length = acc.sum;
        if (fn(&st, ctx) != 0) {
            close(fd);
            return -1;
        }
    }

    close(fd);
    return 0;
}
