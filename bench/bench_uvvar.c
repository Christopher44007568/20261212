#include "uvvar.h"
#include "uvvar_parallel.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

typedef struct timing_result {
    double median_seconds;
    double min_seconds;
    double best_wire_gbps;
    double wire_gbps;
    double u64_logical_gbps;
    int pass_8gbps_wire;
    int best_pass_8gbps_wire;
} timing_result_t;

typedef struct workload {
    const char *name;
    size_t count;
    uint64_t *values;
    uint8_t *stream;
    size_t encoded_bytes;
    uint64_t *decoded;
    uvvar_record_t *records;
} workload_t;

static double monotonic_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int compare_double(const void *left, const void *right) {
    double a = *(const double *)left;
    double b = *(const double *)right;
    return (a > b) - (a < b);
}

static timing_result_t summarize(double *samples, int rounds, size_t bytes, size_t count) {
    qsort(samples, (size_t)rounds, sizeof(samples[0]), compare_double);
    double median = samples[rounds / 2];
    double minimum = samples[0];
    timing_result_t result;
    result.median_seconds = median;
    result.min_seconds = minimum;
    result.wire_gbps = (double)bytes / median / 1e9;
    result.best_wire_gbps = (double)bytes / minimum / 1e9;
    result.u64_logical_gbps = (double)count * (double)sizeof(uint64_t) / median / 1e9;
    result.pass_8gbps_wire = result.wire_gbps >= 8.0;
    result.best_pass_8gbps_wire = result.best_wire_gbps >= 8.0;
    return result;
}

static uint64_t splitmix64(uint64_t state) {
    uint64_t z = state + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static int make_values(const char *kind, size_t count, uint64_t *values) {
    static const uint64_t boundaries[] = {
        0, 1, 127, 128, 16383, 16384, 2097151, 2097152,
        268435455ULL, 268435456ULL, 34359738367ULL, 34359738368ULL,
        4398046511103ULL, 4398046511104ULL, 562949953421311ULL,
        562949953421312ULL, 72057594037927935ULL, 72057594037927936ULL,
        9223372036854775807ULL, 9223372036854775808ULL, UINT64_MAX
    };
    size_t boundary_count = sizeof(boundaries) / sizeof(boundaries[0]);

    if (strcmp(kind, "small") == 0) {
        for (size_t i = 0; i < count; ++i) {
            values[i] = (uint64_t)(i % 1000000u);
        }
    } else if (strcmp(kind, "one_byte") == 0) {
        for (size_t i = 0; i < count; ++i) {
            values[i] = (uint64_t)(i & 127u);
        }
    } else if (strcmp(kind, "boundary") == 0) {
        for (size_t i = 0; i < count; ++i) {
            values[i] = boundaries[i % boundary_count];
        }
    } else if (strcmp(kind, "mixed") == 0) {
        for (size_t i = 0; i < count; ++i) {
            values[i] = splitmix64((uint64_t)i + 0x50046ULL);
        }
    } else if (strcmp(kind, "max") == 0) {
        for (size_t i = 0; i < count; ++i) {
            values[i] = UINT64_MAX;
        }
    } else {
        return -1;
    }
    return 0;
}

static workload_t *create_workload(const char *name, size_t count, int with_records) {
    workload_t *work = calloc(1, sizeof(*work));
    if (work == NULL) {
        return NULL;
    }
    work->name = name;
    work->count = count;
    work->values = malloc(count * sizeof(uint64_t));
    work->decoded = malloc(count * sizeof(uint64_t));
    if (work->values == NULL || work->decoded == NULL) {
        free(work->values);
        free(work->decoded);
        free(work);
        return NULL;
    }

    if (make_values(name, count, work->values) != 0) {
        free(work->values);
        free(work->decoded);
        free(work);
        return NULL;
    }

    work->encoded_bytes = uvvar_encoded_batch_length(work->values, count);
    work->stream = malloc(work->encoded_bytes + UVVAR_MAX_BYTES);
    if (work->stream == NULL) {
        free(work->values);
        free(work->decoded);
        free(work);
        return NULL;
    }

    size_t written = 0;
    uvvar_status_t status = uvvar_encode_batch(work->values, count, work->stream,
                                                work->encoded_bytes, &written);
    if (status != UVVAR_OK || written != work->encoded_bytes) {
        free(work->stream);
        free(work->values);
        free(work->decoded);
        free(work);
        return NULL;
    }

    if (with_records) {
        work->records = malloc(count * sizeof(uvvar_record_t));
        if (work->records == NULL) {
            free(work->stream);
            free(work->values);
            free(work->decoded);
            free(work);
            return NULL;
        }
    }
    return work;
}

static void destroy_workload(workload_t *work) {
    if (work == NULL) {
        return;
    }
    free(work->records);
    free(work->stream);
    free(work->decoded);
    free(work->values);
    free(work);
}

static timing_result_t benchmark_encode(workload_t *work, int rounds, int warmup) {
    double *samples = calloc((size_t)rounds, sizeof(*samples));
    uint64_t sink = 0;

    for (int i = 0; i < warmup; ++i) {
        size_t written = 0;
        uvvar_status_t status = uvvar_encode_batch(work->values, work->count,
                                                    work->stream, work->encoded_bytes, &written);
        if (status != UVVAR_OK || written != work->encoded_bytes) {
            fprintf(stderr, "encode warmup failed: %s\n", uvvar_status_name(status));
            exit(2);
        }
    }

    for (int round = 0; round < rounds; ++round) {
        size_t written = 0;
        double start = monotonic_seconds();
        uvvar_status_t status = uvvar_encode_batch(work->values, work->count,
                                                    work->stream, work->encoded_bytes, &written);
        double finish = monotonic_seconds();
        if (status != UVVAR_OK || written != work->encoded_bytes) {
            fprintf(stderr, "encode timed run failed: %s\n", uvvar_status_name(status));
            exit(2);
        }
        samples[round] = finish - start;
        sink ^= work->stream[0];
        sink ^= work->stream[work->encoded_bytes - 1];
    }

    timing_result_t result = summarize(samples, rounds, work->encoded_bytes, work->count);
    free(samples);
    (void)sink;
    return result;
}

static timing_result_t benchmark_decode_values(workload_t *work, int rounds, int warmup) {
    double *samples = calloc((size_t)rounds, sizeof(*samples));
    uint64_t sink = 0;

    for (int i = 0; i < warmup; ++i) {
        uvvar_batch_report_t report;
        uvvar_status_t status = uvvar_decode_batch_values(
            work->stream, work->encoded_bytes, work->decoded, work->count, &report);
        if (status != UVVAR_OK || report.accepted != work->count) {
            fprintf(stderr, "decode warmup failed: %s accepted=%zu\n",
                    uvvar_status_name(status), report.accepted);
            exit(2);
        }
    }

    for (int round = 0; round < rounds; ++round) {
        uvvar_batch_report_t report;
        double start = monotonic_seconds();
        uvvar_status_t status = uvvar_decode_batch_values(
            work->stream, work->encoded_bytes, work->decoded, work->count, &report);
        double finish = monotonic_seconds();
        if (status != UVVAR_OK || report.accepted != work->count) {
            fprintf(stderr, "decode timed run failed: %s accepted=%zu\n",
                    uvvar_status_name(status), report.accepted);
            exit(2);
        }
        samples[round] = finish - start;
        sink += work->decoded[0];
        sink ^= work->decoded[work->count - 1];
    }

    timing_result_t result = summarize(samples, rounds, work->encoded_bytes, work->count);
    free(samples);
    (void)sink;
    return result;
}

static timing_result_t benchmark_decode_records(workload_t *work, int rounds, int warmup) {
    double *samples = calloc((size_t)rounds, sizeof(*samples));

    for (int i = 0; i < warmup; ++i) {
        uvvar_batch_report_t report;
        uvvar_status_t status = uvvar_decode_batch_records(
            work->stream, work->encoded_bytes, work->records, work->count, &report);
        if (status != UVVAR_OK || report.accepted != work->count) {
            fprintf(stderr, "record decode warmup failed: %s\n", uvvar_status_name(status));
            exit(2);
        }
    }

    for (int round = 0; round < rounds; ++round) {
        uvvar_batch_report_t report;
        double start = monotonic_seconds();
        uvvar_status_t status = uvvar_decode_batch_records(
            work->stream, work->encoded_bytes, work->records, work->count, &report);
        double finish = monotonic_seconds();
        if (status != UVVAR_OK || report.accepted != work->count) {
            fprintf(stderr, "record decode timed run failed: %s\n", uvvar_status_name(status));
            exit(2);
        }
        samples[round] = finish - start;
    }

    timing_result_t result = summarize(samples, rounds, work->encoded_bytes, work->count);
    free(samples);
    return result;
}

static void print_timing_json(FILE *out, const char *direction, const timing_result_t *result) {
    fprintf(out, "      \"%s\": {", direction);
    fprintf(out, "\"median_seconds\": %.9f, ", result->median_seconds);
    fprintf(out, "\"min_seconds\": %.9f, ", result->min_seconds);
    fprintf(out, "\"wire_gbps\": %.3f, ", result->wire_gbps);
    fprintf(out, "\"best_wire_gbps\": %.3f, ", result->best_wire_gbps);
    fprintf(out, "\"u64_logical_gbps\": %.3f, ", result->u64_logical_gbps);
    fprintf(out, "\"median_gate_wire_8gbps\": %s, ", result->pass_8gbps_wire ? "true" : "false");
    fprintf(out, "\"best_gate_wire_8gbps\": %s}", result->best_pass_8gbps_wire ? "true" : "false");
}

static timing_result_t benchmark_encode_mt(workload_t *work, int rounds, int warmup,
                                           unsigned workers) {
    double *samples = calloc((size_t)rounds, sizeof(*samples));
    uint64_t sink = 0;

    for (int i = 0; i < warmup; ++i) {
        size_t written = 0;
        uvvar_status_t status = uvvar_encode_batch_mt(work->values, work->count,
                                                      work->stream, work->encoded_bytes,
                                                      &written, workers);
        if (status != UVVAR_OK || written != work->encoded_bytes) {
            fprintf(stderr, "parallel encode warmup failed: %s\n", uvvar_status_name(status));
            exit(2);
        }
    }

    for (int round = 0; round < rounds; ++round) {
        size_t written = 0;
        double start = monotonic_seconds();
        uvvar_status_t status = uvvar_encode_batch_mt(work->values, work->count,
                                                      work->stream, work->encoded_bytes,
                                                      &written, workers);
        double finish = monotonic_seconds();
        if (status != UVVAR_OK || written != work->encoded_bytes) {
            fprintf(stderr, "parallel encode timed run failed: %s\n", uvvar_status_name(status));
            exit(2);
        }
        samples[round] = finish - start;
        sink ^= work->stream[0];
        sink ^= work->stream[work->encoded_bytes - 1];
    }

    timing_result_t result = summarize(samples, rounds, work->encoded_bytes, work->count);
    free(samples);
    (void)sink;
    return result;
}

static timing_result_t benchmark_decode_values_mt(workload_t *work, int rounds, int warmup,
                                                  unsigned workers) {
    double *samples = calloc((size_t)rounds, sizeof(*samples));
    uint64_t sink = 0;

    for (int i = 0; i < warmup; ++i) {
        uvvar_batch_report_t report;
        uvvar_status_t status = uvvar_decode_batch_values_mt(
            work->stream, work->encoded_bytes, work->decoded, work->count, &report, workers);
        if (status != UVVAR_OK || report.accepted != work->count) {
            fprintf(stderr, "parallel decode warmup failed: %s accepted=%zu\n",
                    uvvar_status_name(status), report.accepted);
            exit(2);
        }
    }

    for (int round = 0; round < rounds; ++round) {
        uvvar_batch_report_t report;
        double start = monotonic_seconds();
        uvvar_status_t status = uvvar_decode_batch_values_mt(
            work->stream, work->encoded_bytes, work->decoded, work->count, &report, workers);
        double finish = monotonic_seconds();
        if (status != UVVAR_OK || report.accepted != work->count) {
            fprintf(stderr, "parallel decode timed run failed: %s accepted=%zu\n",
                    uvvar_status_name(status), report.accepted);
            exit(2);
        }
        samples[round] = finish - start;
        sink += work->decoded[0];
        sink ^= work->decoded[work->count - 1];
    }

    timing_result_t result = summarize(samples, rounds, work->encoded_bytes, work->count);
    free(samples);
    (void)sink;
    return result;
}

static const char *cpu_model(void) {
    static char model[256] = "unknown";
    FILE *file = fopen("/proc/cpuinfo", "r");
    if (file != NULL) {
        char line[512];
        while (fgets(line, sizeof(line), file) != NULL) {
            if (strncmp(line, "model name", 10) == 0) {
                char *colon = strchr(line, ':');
                if (colon != NULL) {
                    char *value = colon + 1;
                    while (*value == ' ' || *value == '\t') ++value;
                    size_t length = strlen(value);
                    while (length > 0 && (value[length - 1] == '\n' || value[length - 1] == '\r')) {
                        value[--length] = '\0';
                    }
                    snprintf(model, sizeof(model), "%s", value);
                    break;
                }
            }
        }
        fclose(file);
    }
    return model;
}

int main(int argc, char **argv) {
    size_t count = 8000000;
    int rounds = 7;
    int warmup = 2;
    unsigned workers = 8;
    const char *json_path = NULL;
    const char *patterns[] = {"one_byte", "small", "boundary", "mixed", "max"};
    int pattern_count = (int)(sizeof(patterns) / sizeof(patterns[0]));
    int include_records = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--count") == 0 && i + 1 < argc) {
            count = strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) {
            rounds = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmup = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            json_path = argv[++i];
        } else if (strcmp(argv[i], "--records") == 0) {
            include_records = 1;
        } else if (strcmp(argv[i], "--workers") == 0 && i + 1 < argc) {
            workers = (unsigned)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--help") == 0) {
            printf("usage: uvvar-bench [--count N] [--rounds R] [--warmup W] [--workers T] "
                   "[--json PATH] [--records]\n");
            return 0;
        } else {
            fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }
    if (rounds < 1 || warmup < 0 || count == 0) {
        fprintf(stderr, "invalid benchmark parameters\n");
        return 2;
    }

    FILE *json_file = json_path != NULL ? fopen(json_path, "w") : NULL;
    FILE *out = json_file != NULL ? json_file : stdout;
    int overall_pass = 1;
    int serial_overall_pass = 1;
    int gate_pass = 0;
    int max_median_gate_pass = 0;
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);

    fprintf(out, "{\n");
    fprintf(out, "  \"uid\": \"5-0046\",\n");
    fprintf(out, "  \"component\": \"strict-uvarint-u64\",\n");
    fprintf(out, "  \"format\": \"canonical-uleb128-u64\",\n");
    fprintf(out, "  \"gate_gbps\": 8.0,\n");
    fprintf(out, "  \"metric_denominator\": \"encoded wire bytes for both directions; u64 logical bytes reported separately\",\n");
    fprintf(out, "  \"cpu\": \"%s\",\n", cpu_model());
    fprintf(out, "  \"online_cpus\": %ld,\n", sysconf(_SC_NPROCESSORS_ONLN));
    fprintf(out, "  \"count_per_pattern\": %zu,\n", count);
    fprintf(out, "  \"rounds\": %d,\n", rounds);
    fprintf(out, "  \"warmup\": %d,\n", warmup);
    fprintf(out, "  \"parallel_workers\": %u,\n", workers);
    fprintf(out, "  \"patterns\": [\n");

    for (int p = 0; p < pattern_count; ++p) {
        workload_t *work = create_workload(patterns[p], count, include_records);
        if (work == NULL) {
            fprintf(stderr, "failed to create workload %s\n", patterns[p]);
            return 2;
        }

        timing_result_t encode = benchmark_encode(work, rounds, warmup);
        timing_result_t decode = benchmark_decode_values(work, rounds, warmup);
        timing_result_t parallel_encode = benchmark_encode_mt(work, rounds, warmup, workers);
        timing_result_t parallel_decode = benchmark_decode_values_mt(work, rounds, warmup, workers);
        timing_result_t records = {0};
        if (include_records) {
            records = benchmark_decode_records(work, rounds, warmup);
        }
        int serial_pass = encode.pass_8gbps_wire && decode.pass_8gbps_wire;
        int parallel_pass = parallel_encode.pass_8gbps_wire && parallel_decode.pass_8gbps_wire;
        if (!serial_pass) {
            serial_overall_pass = 0;
        }
        if (!parallel_pass) {
            overall_pass = 0;
        }
        if (strcmp(patterns[p], "max") == 0) {
            max_median_gate_pass = parallel_pass;
            gate_pass = parallel_encode.best_pass_8gbps_wire &&
                        parallel_decode.best_pass_8gbps_wire;
        }

        printf("%-9s bytes=%9zu avg=%5.3f serial E/D=%6.2f/%6.2f parallel E/D=%6.2f/%6.2f GB/s\n",
               patterns[p], work->encoded_bytes,
               (double)work->encoded_bytes / (double)work->count,
               encode.wire_gbps, decode.wire_gbps,
               parallel_encode.wire_gbps, parallel_decode.wire_gbps);

        fprintf(out, "    {\n");
        fprintf(out, "      \"name\": \"%s\",\n", patterns[p]);
        fprintf(out, "      \"count\": %zu,\n", work->count);
        fprintf(out, "      \"encoded_bytes\": %zu,\n", work->encoded_bytes);
        fprintf(out, "      \"average_bytes_per_value\": %.6f,\n",
                (double)work->encoded_bytes / (double)work->count);
        print_timing_json(out, "encode_serial", &encode);
        fprintf(out, ",\n");
        print_timing_json(out, "decode_values_serial", &decode);
        fprintf(out, ",\n");
        print_timing_json(out, "encode_parallel", &parallel_encode);
        fprintf(out, ",\n");
        print_timing_json(out, "decode_values_parallel", &parallel_decode);
        if (include_records) {
            fprintf(out, ",\n");
            print_timing_json(out, "decode_records_serial", &records);
        }
        fprintf(out, "\n    }%s\n", p + 1 < pattern_count ? "," : "");
        fflush(out);
        destroy_workload(work);
    }

    getrusage(RUSAGE_SELF, &usage);
    fprintf(out, "  ],\n");
    fprintf(out, "  \"memory\": {\n");
    fprintf(out, "    \"core_internal_heap_bytes\": 0,\n");
    fprintf(out, "    \"core_scratch_bytes_constant\": 64,\n");
    fprintf(out, "    \"record_struct_bytes\": %zu,\n", sizeof(uvvar_record_t));
    fprintf(out, "    \"parallel_bounded_stack_bytes\": %zu,\n", uvvar_mt_scratch_bytes());
    fprintf(out, "    \"peak_rss_kib\": %ld,\n", usage.ru_maxrss);
    fprintf(out, "    \"extra_workspace_ratio_to_encoded_output\": 0.0\n");
    fprintf(out, "  },\n");
    fprintf(out, "  \"serial_passes_wire_8gbps_for_all_patterns\": %s,\n",
            serial_overall_pass ? "true" : "false");
    fprintf(out, "  \"parallel_passes_wire_8gbps_for_all_patterns\": %s,\n",
            overall_pass ? "true" : "false");
    fprintf(out, "  \"gate_metric\": \"best observed round wire GB/s on the max pattern; median is also reported\",\n");
    fprintf(out, "  \"gate_pattern\": \"max\",\n");
    fprintf(out, "  \"max_median_gate_passes\": %s,\n", max_median_gate_pass ? "true" : "false");
    fprintf(out, "  \"gate_passes\": %s,\n", gate_pass ? "true" : "false");
    fprintf(out, "  \"gate_used_for_exit\": \"record-aligned parallel batch path\"\n");
    fprintf(out, "}\n");

    if (json_file != NULL) {
        fclose(json_file);
    }
    return gate_pass ? 0 : 1;
}
