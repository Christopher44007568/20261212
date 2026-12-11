#include "scanner.h"

#include <math.h>
#include <string.h>

#include "buf_reader.h"
#include "kahan.h"

static uint64_t decode_u64(const unsigned char *p)
{
    uint64_t v = 0;
    for (int i = 7; i >= 0; i--)
        v = (v << 8) | p[i];
    return v;
}

static double decode_f64(const unsigned char *p)
{
    uint64_t bits = decode_u64(p);
    double v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

/*
 * Advances one segment. A segment counts only when BOTH endpoints are
 * finite: a non-finite coordinate is tested in place and never replaced
 * by zero, and the finite segment on the far side of a bad point is
 * retained rather than silently dropped. Duplicate finite points add a
 * valid zero-length segment.
 */
static void step_segment(PolyStats *st, Kahan *acc,
                         double px, double py, int pfinite,
                         double x, double y, int finite,
                         uint64_t index)
{
    if (pfinite && finite) {
        double dx = x - px;
        double dy = y - py;
        kahan_add(acc, hypot(dx, dy));
        st->valid_segments++;
    }
    if (!finite) {
        st->invalid_points++;
        if (st->first_invalid < 0)
            st->first_invalid = (int64_t)index;
        st->last_invalid = (int64_t)index;
    }
}

const char *tail_name(int tail)
{
    switch (tail) {
    case PLB_TAIL_FINITE:
        return "finite";
    case PLB_TAIL_NON_FINITE:
        return "non_finite";
    default:
        return "empty";
    }
}

int scan_file(const char *path, PolyStatsFn fn, void *ctx)
{
    BufReader br;
    if (br_open(&br, path) != 0)
        return -1;

    unsigned char magic[PLB_MAGIC_LEN];
    int rc = br_read_exact(&br, magic, PLB_MAGIC_LEN);
    if (rc != 1) {
        br_close(&br);
        return -1;
    }
    if (memcmp(magic, PLB_MAGIC, PLB_MAGIC_LEN) != 0) {
        br_close(&br);
        return -1;
    }

    for (;;) {
        unsigned char head[16];
        rc = br_read_exact(&br, head, sizeof(head));
        if (rc == 0)
            break;                 /* clean end of file */
        if (rc < 0) {
            br_close(&br);
            return -1;
        }

        PolyStats st;
        memset(&st, 0, sizeof(st));
        st.first_invalid = -1;
        st.last_invalid = -1;
        st.tail = PLB_TAIL_EMPTY;

        st.id = decode_u64(head);
        st.point_count = decode_u64(head + 8);

        Kahan acc;
        kahan_init(&acc);

        double prev_x = 0.0;
        double prev_y = 0.0;
        int prev_finite = 0;

        for (uint64_t i = 0; i < st.point_count; i++) {
            unsigned char point[16];
            if (br_read_exact(&br, point, sizeof(point)) != 1) {
                br_close(&br);
                return -1;
            }
            double x = decode_f64(point);
            double y = decode_f64(point + 8);
            int finite = isfinite(x) && isfinite(y);

            if (i > 0) {
                step_segment(&st, &acc, prev_x, prev_y, prev_finite,
                             x, y, finite, i);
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
            br_close(&br);
            return -1;
        }
    }

    if (br_close(&br) != 0)
        return -1;
    return 0;
}
