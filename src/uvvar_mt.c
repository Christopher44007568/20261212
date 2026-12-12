#include "uvvar_parallel.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static unsigned choose_workers(unsigned requested, size_t jobs, size_t bytes) {
    unsigned workers = requested;
    if (workers == UVVAR_MT_AUTO) {
        long online = sysconf(_SC_NPROCESSORS_ONLN);
        workers = online > 0 ? (unsigned)online : 4u;
        if (workers > 16u) {
            workers = 16u;
        }
    }
    if (workers > UVVAR_MT_MAX_WORKERS) {
        workers = UVVAR_MT_MAX_WORKERS;
    }
    if (jobs != 0 && workers > jobs) {
        workers = (unsigned)jobs;
    }
    if (bytes < (1u << 20) && workers > 1u) {
        workers = 1u;
    }
    return workers;
}

typedef struct encode_worker {
    const uint64_t *values;
    size_t count;
    uint8_t *output;
    size_t bytes;
} encode_worker_t;

static void *encode_length_worker(void *argument) {
    encode_worker_t *worker = (encode_worker_t *)argument;
    worker->bytes = uvvar_encoded_batch_length(worker->values, worker->count);
    return NULL;
}

static void *encode_write_worker(void *argument) {
    encode_worker_t *worker = (encode_worker_t *)argument;
    worker->bytes = uvvar_encode_batch_into(worker->values, worker->count, worker->output);
    return NULL;
}

uvvar_status_t uvvar_encode_batch_mt(const uint64_t *values,
                                    size_t count,
                                    uint8_t *output,
                                    size_t output_capacity,
                                    size_t *written,
                                    unsigned requested_workers) {
    if (written == NULL || output == NULL) {
        return UVVAR_E_INVALID_ARGUMENT;
    }
    if (count != 0 && values == NULL) {
        return UVVAR_E_INVALID_ARGUMENT;
    }
    if (count == 0) {
        *written = 0;
        return UVVAR_OK;
    }

    unsigned workers = choose_workers(requested_workers, count, count * sizeof(uint64_t));
    if (workers == 1 || count < 65536) {
        return uvvar_encode_batch(values, count, output, output_capacity, written);
    }

    size_t boundary_storage[UVVAR_MT_MAX_WORKERS + 1];
    encode_worker_t worker_storage[UVVAR_MT_MAX_WORKERS];
    pthread_t thread_storage[UVVAR_MT_MAX_WORKERS];
    size_t *boundary = boundary_storage;
    encode_worker_t *worker_state = worker_storage;
    pthread_t *threads = thread_storage;

    for (unsigned t = 0; t <= workers; ++t) {
        boundary[t] = (size_t)t * count / workers;
    }

    int created = 0;
    for (unsigned t = 0; t < workers; ++t) {
        worker_state[t].values = values + boundary[t];
        worker_state[t].count = boundary[t + 1] - boundary[t];
        if (pthread_create(&threads[t], NULL, encode_length_worker, &worker_state[t]) != 0) {
            break;
        }
        ++created;
    }
    for (int t = 0; t < created; ++t) {
        pthread_join(threads[t], NULL);
    }

    if (created != (int)workers) {
        return uvvar_encode_batch(values, count, output, output_capacity, written);
    }

    size_t required = 0;
    for (unsigned t = 0; t < workers; ++t) {
        required += worker_state[t].bytes;
    }
    if (output_capacity < required) {
        *written = 0;
        return UVVAR_E_OUTPUT_TOO_SMALL;
    }

    size_t offset = 0;
    for (unsigned t = 0; t < workers; ++t) {
        worker_state[t].output = output + offset;
        offset += worker_state[t].bytes;
    }

    created = 0;
    for (unsigned t = 0; t < workers; ++t) {
        if (pthread_create(&threads[t], NULL, encode_write_worker, &worker_state[t]) != 0) {
            break;
        }
        ++created;
    }
    for (int t = 0; t < created; ++t) {
        pthread_join(threads[t], NULL);
    }

    if (created != (int)workers) {
        return uvvar_encode_batch(values, count, output, output_capacity, written);
    }

    size_t actual = 0;
    for (unsigned t = 0; t < workers; ++t) {
        actual += worker_state[t].bytes;
    }

    *written = actual;
    return actual == required ? UVVAR_OK : UVVAR_E_INVALID_ARGUMENT;
}

typedef struct decode_worker {
    const uint8_t *input;
    size_t length;
    size_t base_offset;
    uint64_t *values;
    size_t capacity;
    uvvar_batch_report_t report;
    uvvar_status_t status;
} decode_worker_t;

static void *decode_values_worker(void *argument) {
    decode_worker_t *worker = (decode_worker_t *)argument;
    worker->status = uvvar_decode_batch_values(worker->input,
                                                worker->length,
                                                worker->values,
                                                worker->capacity,
                                                &worker->report);
    return NULL;
}

static size_t count_terminator_bytes(const uint8_t *input, size_t length) {
    static const uint64_t continuation_bits = 0x8080808080808080ULL;
    size_t count = 0;
    size_t word_count = length / sizeof(uint64_t);

    for (size_t i = 0; i < word_count; ++i) {
        uint64_t word;
        memcpy(&word, input + i * sizeof(uint64_t), sizeof(word));
        unsigned continuation_bytes =
            (unsigned)__builtin_popcountll(word & continuation_bits);
        count += sizeof(uint64_t) - continuation_bytes;
    }

    for (size_t i = word_count * sizeof(uint64_t); i < length; ++i) {
        if ((input[i] & 0x80U) == 0) {
            ++count;
        }
    }
    return count;
}

uvvar_status_t uvvar_decode_batch_values_mt(const uint8_t *input,
                                             size_t input_length,
                                             uint64_t *values,
                                             size_t value_capacity,
                                             uvvar_batch_report_t *report,
                                             unsigned requested_workers) {
    uvvar_batch_report_t local_report;
    if (report == NULL) {
        report = &local_report;
    }
    memset(report, 0, sizeof(*report));
    report->first_bad_offset = UVVAR_NO_BAD_OFFSET;
    report->first_bad_start = UVVAR_NO_BAD_OFFSET;

    if (input == NULL && input_length != 0) {
        report->status = UVVAR_E_INVALID_ARGUMENT;
        report->error_kind = UVVAR_E_INVALID_ARGUMENT;
        return UVVAR_E_INVALID_ARGUMENT;
    }
    if (values == NULL && value_capacity != 0) {
        report->status = UVVAR_E_INVALID_ARGUMENT;
        report->error_kind = UVVAR_E_INVALID_ARGUMENT;
        return UVVAR_E_INVALID_ARGUMENT;
    }
    if (input_length == 0 || value_capacity == 0) {
        return uvvar_decode_batch_values(input, input_length, values, value_capacity, report);
    }

    unsigned workers = choose_workers(requested_workers, input_length, input_length);
    if (workers == 1 || input_length < (1u << 20)) {
        return uvvar_decode_batch_values(input, input_length, values, value_capacity, report);
    }
    if ((size_t)workers > input_length) {
        workers = (unsigned)input_length;
    }

    size_t cut_storage[UVVAR_MT_MAX_WORKERS + 1];
    size_t slot_storage[UVVAR_MT_MAX_WORKERS];
    size_t terminator_storage[UVVAR_MT_MAX_WORKERS];
    decode_worker_t worker_storage[UVVAR_MT_MAX_WORKERS];
    pthread_t thread_storage[UVVAR_MT_MAX_WORKERS];
    size_t *cut = cut_storage;
    size_t *slot = slot_storage;
    size_t *terminators = terminator_storage;
    decode_worker_t *worker_state = worker_storage;
    pthread_t *threads = thread_storage;

    cut[0] = 0;
    cut[workers] = input_length;
    for (unsigned t = 1; t < workers; ++t) {
        size_t target = (input_length * (size_t)t) / workers;
        size_t q = target;
        while (q < input_length && (input[q] & 0x80U) != 0) {
            ++q;
        }
        cut[t] = (q == input_length) ? input_length : q + 1;
        if (cut[t] < cut[t - 1]) {
            cut[t] = cut[t - 1];
        }
    }

    size_t terminators_before = 0;
    for (unsigned t = 0; t < workers; ++t) {
        slot[t] = terminators_before;
        terminators[t] = count_terminator_bytes(input + cut[t], cut[t + 1] - cut[t]);
        terminators_before += terminators[t];
    }

    if (value_capacity < terminators_before) {
        report->status = UVVAR_E_OUTPUT_TOO_SMALL;
        report->error_kind = UVVAR_E_OUTPUT_TOO_SMALL;
        return UVVAR_E_OUTPUT_TOO_SMALL;
    }

    int created = 0;
    for (unsigned t = 0; t < workers; ++t) {
        worker_state[t].input = input + cut[t];
        worker_state[t].length = cut[t + 1] - cut[t];
        worker_state[t].base_offset = cut[t];
        worker_state[t].values = values + slot[t];
        worker_state[t].capacity = value_capacity - slot[t];
        if (pthread_create(&threads[t], NULL, decode_values_worker, &worker_state[t]) != 0) {
            break;
        }
        ++created;
    }
    for (int t = 0; t < created; ++t) {
        pthread_join(threads[t], NULL);
    }

    if (created != (int)workers) {
        return uvvar_decode_batch_values(input, input_length, values, value_capacity, report);
    }

    for (unsigned t = 0; t < workers; ++t) {
        if (worker_state[t].report.first_bad_offset != UVVAR_NO_BAD_OFFSET) {
            worker_state[t].report.first_bad_offset += cut[t];
        }
        if (worker_state[t].report.first_bad_start != UVVAR_NO_BAD_OFFSET) {
            worker_state[t].report.first_bad_start += cut[t];
        }
        worker_state[t].report.consumed += cut[t];
    }

    int error_worker = -1;
    for (unsigned t = 0; t < workers; ++t) {
        if (worker_state[t].status != UVVAR_OK) {
            if (error_worker < 0 ||
                worker_state[t].report.first_bad_offset <
                    worker_state[error_worker].report.first_bad_offset) {
                error_worker = (int)t;
            }
        }
    }

    uvvar_status_t result;
    if (error_worker >= 0) {
        *report = worker_state[error_worker].report;
        size_t strict_accepted = 0;
        for (int t = 0; t < error_worker; ++t) {
            strict_accepted += worker_state[t].report.accepted;
        }
        strict_accepted += worker_state[error_worker].report.accepted;
        report->accepted = strict_accepted;
        result = (uvvar_status_t)report->status;
    } else {
        size_t accepted = 0;
        for (unsigned t = 0; t < workers; ++t) {
            accepted += worker_state[t].report.accepted;
        }
        report->accepted = accepted;
        report->consumed = input_length;
        report->first_bad_offset = UVVAR_NO_BAD_OFFSET;
        report->first_bad_start = UVVAR_NO_BAD_OFFSET;
        report->status = UVVAR_OK;
        report->error_kind = UVVAR_OK;
        result = UVVAR_OK;
    }

    return result;
}

size_t uvvar_mt_scratch_bytes(void) {
    return (size_t)UVVAR_MT_MAX_WORKERS *
               (sizeof(decode_worker_t) + sizeof(encode_worker_t) +
                sizeof(pthread_t) +
                3u * sizeof(size_t)) +
           (size_t)(UVVAR_MT_MAX_WORKERS + 1) * sizeof(size_t);
}
