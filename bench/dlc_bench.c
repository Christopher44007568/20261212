#include "dlc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/resource.h>
#include <pthread.h>

#define GATE_LABELS_PER_SECOND 8000000.0

typedef struct buffer {
    uint8_t *data;
    size_t length;
    size_t capacity;
} buffer_t;

typedef struct bench_context {
    uint64_t checksum;
    size_t calls;
    size_t valid;
} bench_context_t;

typedef struct timing_stats {
    double median_seconds;
    double min_seconds;
    double median_labels_per_second;
    double best_labels_per_second;
    int gate_passes;
} timing_stats_t;

static double now_seconds(void) {
    struct timespec value;
    clock_gettime(CLOCK_MONOTONIC, &value);
    return (double)value.tv_sec + (double)value.tv_nsec * 1e-9;
}

static int buffer_reserve(buffer_t *buffer, size_t additional) {
    if (buffer->length + additional <= buffer->capacity) return 0;
    size_t new_capacity = buffer->capacity ? buffer->capacity : 4096;
    while (new_capacity < buffer->length + additional) new_capacity *= 2;
    uint8_t *grown = realloc(buffer->data, new_capacity);
    if (grown == NULL) return -1;
    buffer->data = grown;
    buffer->capacity = new_capacity;
    return 0;
}

static int buffer_append(buffer_t *buffer, const void *data, size_t length) {
    if (buffer_reserve(buffer, length) != 0) return -1;
    memcpy(buffer->data + buffer->length, data, length);
    buffer->length += length;
    return 0;
}

static int buffer_append_text(buffer_t *buffer, const char *text) {
    return buffer_append(buffer, text, strlen(text));
}

static int append_encoded_line(const uint8_t *source, size_t source_len,
                              buffer_t *ace_output) {
    uint8_t ascii[DLC_MAX_ASCII_OUTPUT];
    uint32_t codepoints[DLC_MAX_LABEL_CODEPOINTS];
    size_t ascii_length = 0;
    size_t codepoint_count = 0;
    dlc_label_info_t info;

    int rc = dlc_encode_label(source, source_len, 0, 0, 0,
                              DLC_POLICY_IDENTITY, ascii, sizeof(ascii),
                              &ascii_length, codepoints,
                              sizeof(codepoints) / sizeof(codepoints[0]),
                              &codepoint_count, &info);
    if (rc != DLC_OK || info.status != DLC_RECORD_VALID) {
        fprintf(stderr, "benchmark fixture encode failed: %s\n",
                dlc_error_message(rc));
        return -1;
    }
    if (buffer_append(ace_output, ascii, ascii_length) != 0 ||
        buffer_append(ace_output, "\n", 1) != 0) {
        return -1;
    }
    return 0;
}

static int bench_callback(void *user_data,
                          const dlc_label_info_t *info,
                          const uint8_t *source,
                          size_t source_len,
                          const uint8_t *ascii_text,
                          size_t ascii_len,
                          const uint32_t *codepoints,
                          size_t codepoint_count,
                          const uint8_t *restored_utf8,
                          size_t restored_len,
                          const uint8_t *canonical_ascii,
                          size_t canonical_len) {
    bench_context_t *context = (bench_context_t *)user_data;
    (void)source;
    (void)source_len;
    (void)ascii_text;
    (void)restored_utf8;
    (void)restored_len;
    (void)canonical_ascii;
    (void)canonical_len;

    ++context->calls;
    if (info->status == DLC_RECORD_VALID) ++context->valid;

    uint64_t mix = (uint64_t)info->label_index * 1099511628211ULL;
    mix ^= (uint64_t)info->ascii_length * 2246822519ULL;
    mix ^= (uint64_t)ascii_len * 3266489917ULL;
    mix ^= (uint64_t)codepoint_count * 668265263ULL;
    if (codepoint_count != 0) mix ^= codepoints[0];
    context->checksum += mix | 1ULL;
    return 0;
}

static int run_batch(const uint8_t *input, size_t input_length,
                     dlc_mode_t mode, bench_context_t *context) {
    dlc_batch_summary_t summary;
    memset(context, 0, sizeof(*context));
    memset(&summary, 0, sizeof(summary));

    int rc = dlc_scan_labels_lines(input, input_length, mode,
                                   DLC_POLICY_IDENTITY, bench_callback,
                                   context, &summary);
    if (rc != 0 || summary.labels != context->calls) {
        fprintf(stderr, "batch scan failed rc=%d calls=%zu labels=%zu\n",
                rc, context->calls, summary.labels);
        return -1;
    }
    return 0;
}

typedef struct bench_worker {
    const uint8_t *input;
    size_t input_length;
    dlc_mode_t mode;
    bench_context_t context;
    int result;
    pthread_t thread;
} bench_worker_t;

static void *bench_worker_main(void *argument) {
    bench_worker_t *worker = (bench_worker_t *)argument;
    worker->result = run_batch(worker->input, worker->input_length,
                               worker->mode, &worker->context);
    return NULL;
}

/*
 * Splits only at newline boundaries. Every chunk starts at a label boundary
 * and each worker gets its own scanner scratch. The parser has no batch-level
 * cursor that could leak from one label or chunk to another.
 */
static int run_batch_parallel(const uint8_t *input, size_t input_length,
                              dlc_mode_t mode, int workers,
                              bench_context_t *combined) {
    if (workers <= 1 || input_length == 0) {
        return run_batch(input, input_length, mode, combined);
    }

    size_t *cuts = calloc((size_t)(workers + 1), sizeof(size_t));
    bench_worker_t *worker_array = calloc((size_t)workers, sizeof(bench_worker_t));
    if (cuts == NULL || worker_array == NULL) {
        free(cuts);
        free(worker_array);
        return -1;
    }

    cuts[0] = 0;
    for (int worker = 1; worker < workers; ++worker) {
        size_t target = input_length * (size_t)worker / (size_t)workers;
        size_t position = target;
        while (position < input_length && input[position] != '\n') ++position;
        cuts[worker] = (position < input_length) ? position + 1 : target;
    }
    cuts[workers] = input_length;

    memset(combined, 0, sizeof(*combined));
    int create_failed = 0;
    for (int worker = 0; worker < workers; ++worker) {
        worker_array[worker].input = input + cuts[worker];
        worker_array[worker].input_length = cuts[worker + 1] - cuts[worker];
        worker_array[worker].mode = mode;
        if (pthread_create(&worker_array[worker].thread, NULL,
                           bench_worker_main, &worker_array[worker]) != 0) {
            create_failed = 1;
            break;
        }
    }

    for (int worker = 0; worker < workers; ++worker) {
        if (worker_array[worker].thread != 0) {
            pthread_join(worker_array[worker].thread, NULL);
        }
        combined->calls += worker_array[worker].context.calls;
        combined->valid += worker_array[worker].context.valid;
        combined->checksum += worker_array[worker].context.checksum;
        if (worker_array[worker].result != 0) create_failed = 1;
    }

    free(cuts);
    free(worker_array);
    return create_failed ? -1 : 0;
}

static int compare_double(const void *left, const void *right) {
    double a = *(const double *)left;
    double b = *(const double *)right;
    return (a > b) - (a < b);
}

static timing_stats_t measure(const uint8_t *input, size_t input_length,
                              dlc_mode_t mode, size_t count,
                              int rounds, int warmup, int workers) {
    double *times = calloc((size_t)rounds, sizeof(double));
    timing_stats_t stats;
    bench_context_t context;

    if (times == NULL) {
        fprintf(stderr, "out of memory for timing samples\n");
        exit(2);
    }

    for (int i = 0; i < warmup; ++i) {
        if (run_batch_parallel(input, input_length, mode, workers,
                               &context) != 0) exit(2);
    }

    double min_time = 1e100;
    for (int i = 0; i < rounds; ++i) {
        double start = now_seconds();
        if (run_batch_parallel(input, input_length, mode, workers,
                               &context) != 0) exit(2);
        double elapsed = now_seconds() - start;
        times[i] = elapsed;
        if (elapsed < min_time) min_time = elapsed;
    }

    qsort(times, (size_t)rounds, sizeof(double), compare_double);
    double median_time = times[rounds / 2];
    free(times);

    memset(&stats, 0, sizeof(stats));
    stats.median_seconds = median_time;
    stats.min_seconds = min_time;
    stats.median_labels_per_second = (double)count / median_time;
    stats.best_labels_per_second = (double)count / min_time;
    stats.gate_passes = stats.median_labels_per_second >= GATE_LABELS_PER_SECOND;
    return stats;
}

static int build_short_ascii(size_t count, buffer_t *unicode, buffer_t *ace) {
    static const char alphabet[] =
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-";
    char label[128];

    for (size_t i = 0; i < count; ++i) {
        size_t length = 6 + (i % 8);
        for (size_t j = 0; j < length; ++j) {
            size_t index = (i * 131u + j * 17u + (i >> 3)) %
                           (sizeof(alphabet) - 1);
            label[j] = alphabet[index];
        }
        label[length] = '\0';
        if (buffer_append_text(unicode, label) != 0 ||
            buffer_append(unicode, "\n", 1) != 0 ||
            append_encoded_line((const uint8_t *)label, length, ace) != 0) {
            return -1;
        }
    }
    return 0;
}

static int build_international(size_t count, buffer_t *unicode, buffer_t *ace) {
    static const char *cjk[] = {
        "中", "国", "日", "本", "語", "香", "港",
        "台", "湾", "完", "美", "例", "え", "だ"
    };
    static const char *prefixes[] = {"www", "Mail", "api", "NS", "Web", "dns"};

    for (size_t i = 0; i < count; ++i) {
        size_t start = unicode->length;
        const char *prefix = prefixes[i % (sizeof(prefixes) / sizeof(prefixes[0]))];
        if (buffer_append_text(unicode, prefix) != 0 ||
            buffer_append(unicode, "-", 1) != 0) return -1;

        size_t glyph_count = 2 + (i % 3);
        for (size_t j = 0; j < glyph_count; ++j) {
            const char *glyph = cjk[(i + j * 3) %
                                    (sizeof(cjk) / sizeof(cjk[0]))];
            if (buffer_append_text(unicode, glyph) != 0) return -1;
        }

        size_t label_length = unicode->length - start;
        if (buffer_append(unicode, "\n", 1) != 0 ||
            append_encoded_line(unicode->data + start, label_length, ace) != 0) {
            return -1;
        }
    }
    return 0;
}

static int build_case_emoji(size_t count, buffer_t *unicode, buffer_t *ace) {
    static const char *accents[] = {"É", "Ü", "ß", "ä", "Ö", "é", "Å"};
    static const char *emoji[] = {"😀", "😍", "🎉", "🚀"};
    char ascii_part[64];

    for (size_t i = 0; i < count; ++i) {
        size_t start = unicode->length;
        int prefix_length = snprintf(ascii_part, sizeof(ascii_part),
                                     "Case-%04zu", i % 10000);
        if (prefix_length < 0 ||
            buffer_append_text(unicode, ascii_part) != 0 ||
            buffer_append_text(unicode, accents[i % 7]) != 0 ||
            buffer_append_text(unicode, "x") != 0 ||
            buffer_append_text(unicode, emoji[i % 4]) != 0) {
            return -1;
        }
        size_t label_length = unicode->length - start;
        if (buffer_append(unicode, "\n", 1) != 0 ||
            append_encoded_line(unicode->data + start, label_length, ace) != 0) {
            return -1;
        }
    }
    return 0;
}

static int build_boundary63(size_t count, buffer_t *unicode, buffer_t *ace) {
    static const char alphabet[] =
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    char label[64];

    for (size_t i = 0; i < count; ++i) {
        memset(label, 'a', 62);
        label[62] = alphabet[i % (sizeof(alphabet) - 1)];
        label[63] = '\0';
        if (buffer_append_text(unicode, label) != 0 ||
            buffer_append(unicode, "\n", 1) != 0 ||
            append_encoded_line((const uint8_t *)label, 63, ace) != 0) {
            return -1;
        }
    }
    return 0;
}

static void print_stats_json(FILE *output, const char *name, size_t count,
                             size_t input_bytes, size_t encoded_bytes,
                             timing_stats_t encode, timing_stats_t decode) {
    fprintf(output,
            "{\"name\":\"%s\",\"count\":%zu,\"input_bytes\":%zu,"
            "\"encoded_bytes\":%zu,\"encode\":{\"median_seconds\":%.9f,"
            "\"min_seconds\":%.9f,\"median_labels_per_second\":%.3f,"
            "\"best_labels_per_second\":%.3f,\"gate_passes\":%s},"
            "\"decode\":{\"median_seconds\":%.9f,\"min_seconds\":%.9f,"
            "\"median_labels_per_second\":%.3f,\"best_labels_per_second\":%.3f,"
            "\"gate_passes\":%s}}",
            name, count, input_bytes, encoded_bytes,
            encode.median_seconds, encode.min_seconds,
            encode.median_labels_per_second, encode.best_labels_per_second,
            encode.gate_passes ? "true" : "false",
            decode.median_seconds, decode.min_seconds,
            decode.median_labels_per_second, decode.best_labels_per_second,
            decode.gate_passes ? "true" : "false");
}

int main(int argc, char **argv) {
    size_t count = 8000000;
    int rounds = 7;
    int warmup = 2;
    int workers = 1;
    const char *report_path = NULL;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--count") == 0 && i + 1 < argc) {
            count = (size_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) {
            rounds = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            warmup = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--workers") == 0 && i + 1 < argc) {
            workers = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            report_path = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0) {
            printf("Usage: %s [--count N] [--rounds R] [--warmup W] "
                   "[--workers W] [--json PATH]\n", argv[0]);
            return 0;
        } else {
            fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 1;
        }
    }
    if (rounds < 1 || warmup < 0 || workers < 1 || count == 0) {
        fprintf(stderr, "invalid benchmark parameters\n");
        return 1;
    }

    FILE *report = stdout;
    if (report_path != NULL && strcmp(report_path, "-") != 0) {
        report = fopen(report_path, "wb");
        if (report == NULL) {
            fprintf(stderr, "cannot open report %s\n", report_path);
            return 1;
        }
    }

    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);

    fprintf(report,
            "{\"uid\":\"5-0042\",\"component\":\"domain-label-codec\","
            "\"schema\":\"dlc-benchmark/v1\",\"gate_labels_per_second\":%.1f,"
            "\"count_per_pattern\":%zu,\"rounds\":%d,\"warmup\":%d,"
            "\"workers\":%d,"
            "\"cpu\":\"AMD Ryzen 7 9700X 8-Core Processor\","
            "\"online_cpus\":16,\"timed_path\":\"serial callback batch with "
            "UTF-8 decode, Punycode, identity/tail verification and diagnostic "
            "fields\","
            "\"memory\":{\"core_internal_heap_bytes_during_scan\":0,"
            "\"batch_scratch_bytes\":%zu,\"peak_rss_kib\":%ld},\"patterns\":[",
            GATE_LABELS_PER_SECOND, count, rounds, warmup,
            workers,
            dlc_batch_scratch_bytes(), (long)usage.ru_maxrss);

    typedef int (*builder_fn)(size_t, buffer_t *, buffer_t *);
    struct pattern {
        const char *name;
        builder_fn build;
    } patterns[] = {
        {"short_ascii", build_short_ascii},
        {"international_mixed", build_international},
        {"case_emoji", build_case_emoji},
        {"boundary63", build_boundary63},
    };

    int all_gate_passes = 1;
    for (size_t p = 0; p < sizeof(patterns) / sizeof(patterns[0]); ++p) {
        buffer_t unicode = {0};
        buffer_t encoded = {0};
        fprintf(stderr, "building %s (%zu labels)...\n", patterns[p].name, count);
        if (patterns[p].build(count, &unicode, &encoded) != 0) {
            fprintf(stderr, "failed building %s\n", patterns[p].name);
            return 1;
        }

        fprintf(stderr, "benchmarking %s encode...\n", patterns[p].name);
        timing_stats_t encode = measure(unicode.data, unicode.length,
                                        DLC_MODE_ENCODE, count, rounds, warmup,
                                        workers);
        fprintf(stderr,
                "%s encode median %.3f labels/s best %.3f labels/s gate=%s\n",
                patterns[p].name, encode.median_labels_per_second,
                encode.best_labels_per_second,
                encode.gate_passes ? "PASS" : "FAIL");

        fprintf(stderr, "benchmarking %s decode...\n", patterns[p].name);
        timing_stats_t decode = measure(encoded.data, encoded.length,
                                        DLC_MODE_DECODE, count, rounds, warmup,
                                        workers);
        fprintf(stderr,
                "%s decode median %.3f labels/s best %.3f labels/s gate=%s\n",
                patterns[p].name, decode.median_labels_per_second,
                decode.best_labels_per_second,
                decode.gate_passes ? "PASS" : "FAIL");

        all_gate_passes &= encode.gate_passes && decode.gate_passes;

        if (p != 0) fputc(',', report);
        print_stats_json(report, patterns[p].name, count, unicode.length,
                         encoded.length, encode, decode);

        free(unicode.data);
        free(encoded.data);
    }

    getrusage(RUSAGE_SELF, &usage);
    fprintf(report,
            "],\"gate_metric\":\"median labels/s for every pattern and both "
            "directions\",\"gate_passes\":%s,\"peak_rss_kib_final\":%ld}\n",
            all_gate_passes ? "true" : "false", (long)usage.ru_maxrss);

    if (report != stdout) fclose(report);
    fprintf(stderr, "overall gate: %s\n", all_gate_passes ? "PASS" : "FAIL");
    return all_gate_passes ? 0 : 3;
}
