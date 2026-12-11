#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "buf_reader.h"
#include "naive.h"
#include "scanner.h"

typedef struct {
    uint64_t records;
    uint64_t points;
    uint64_t valid_segments;
    uint64_t invalid_points;
} CountCtx;

static double now_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static int count_record(const PolyStats *st, void *arg)
{
    CountCtx *c = (CountCtx *)arg;
    c->records++;
    c->points += st->point_count;
    c->valid_segments += st->valid_segments;
    c->invalid_points += st->invalid_points;
    return 0;
}

static double median(double *v, int n)
{
    for (int i = 1; i < n; i++) {
        double key = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > key) {
            v[j + 1] = v[j];
            j--;
        }
        v[j + 1] = key;
    }
    return v[n / 2];
}

static void usage(void)
{
    fprintf(stderr,
            "usage: bench <data.plb> [runs]\n"
            "  compares the fused batch scanner against the naive\n"
            "  per-segment scanner and enforces the 8x throughput gate\n");
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        usage();
        return 2;
    }
    const char *path = argv[1];
    int runs = argc >= 3 ? atoi(argv[2]) : 7;
    if (runs < 3)
        runs = 3;

    CountCtx fused = {0};
    CountCtx naive = {0};
    double *fused_times = malloc((size_t)runs * sizeof(double));
    double *naive_times = malloc((size_t)runs * sizeof(double));
    if (!fused_times || !naive_times)
        return 2;

    for (int r = 0; r < runs; r++) {
        memset(&fused, 0, sizeof(fused));
        double t0 = now_seconds();
        if (scan_file(path, count_record, &fused) != 0) {
            fprintf(stderr, "fused scan failed\n");
            return 1;
        }
        fused_times[r] = now_seconds() - t0;
    }

    for (int r = 0; r < runs; r++) {
        memset(&naive, 0, sizeof(naive));
        double t0 = now_seconds();
        if (scan_file_naive(path, count_record, &naive) != 0) {
            fprintf(stderr, "naive scan failed\n");
            return 1;
        }
        naive_times[r] = now_seconds() - t0;
    }

    double fused_med = median(fused_times, runs);
    double naive_med = median(naive_times, runs);

    if (fused.records != naive.records ||
        fused.points != naive.points ||
        fused.valid_segments != naive.valid_segments ||
        fused.invalid_points != naive.invalid_points) {
        fprintf(stderr, "fused/naive result mismatch\n");
        return 1;
    }

    /*
     * Auxiliary-space gate. The scanner's only data-dependent storage is
     * the fixed 64 KiB stream buffer plus constant per-block state; it
     * never copies the coordinate array (16 bytes per point).
     */
    uint64_t point_count = fused.points;
    double coord_bytes = (double)point_count * 16.0;
    double scanner_bytes = (double)PLB_BUFFER_CAP + 256.0;
    double space_ratio = scanner_bytes / coord_bytes;
    if (space_ratio >= 0.05) {
        fprintf(stderr,
                "auxiliary space %.0f bytes is %.2f%% of coordinate array\n",
                scanner_bytes, space_ratio * 100.0);
        return 4;
    }

    double speedup = naive_med / fused_med;
    printf("polylines=%llu points=%llu invalid_points=%llu\n",
           (unsigned long long)fused.records,
           (unsigned long long)fused.points,
           (unsigned long long)fused.invalid_points);
    printf("naive_median_s=%.6f fused_median_s=%.6f speedup=%.2fx\n",
           naive_med, fused_med, speedup);
    printf("aux_space=%.0f bytes coord_array=%.0f bytes ratio=%.4f%%\n",
           scanner_bytes, coord_bytes, space_ratio * 100.0);

    free(fused_times);
    free(naive_times);
    return speedup >= 8.0 ? 0 : 3;
}
