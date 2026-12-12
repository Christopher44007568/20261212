#include "uvvar.h"
#include "uvvar_parallel.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t splitmix64(uint64_t state) {
    uint64_t z = state + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

int main(void) {
    const size_t count = 200000;
    uint64_t *values = malloc(count * sizeof(*values));
    uint64_t *serial_values = malloc(count * sizeof(*serial_values));
    uint64_t *parallel_values = malloc(count * sizeof(*parallel_values));
    assert(values != NULL && serial_values != NULL && parallel_values != NULL);

    for (size_t i = 0; i < count; ++i) {
        values[i] = splitmix64((uint64_t)i + 50046ULL);
    }

    size_t encoded_capacity = uvvar_encoded_batch_length(values, count);
    uint8_t *serial_stream = malloc(encoded_capacity);
    uint8_t *parallel_stream = malloc(encoded_capacity);
    assert(serial_stream != NULL && parallel_stream != NULL);

    size_t serial_written = 0;
    uvvar_status_t status = uvvar_encode_batch(values, count, serial_stream,
                                               encoded_capacity, &serial_written);
    assert(status == UVVAR_OK && serial_written == encoded_capacity);

    size_t parallel_written = 0;
    status = uvvar_encode_batch_mt(values, count, parallel_stream, encoded_capacity,
                                     &parallel_written, 8);
    assert(status == UVVAR_OK && parallel_written == encoded_capacity);
    assert(memcmp(serial_stream, parallel_stream, encoded_capacity) == 0);

    uvvar_batch_report_t serial_report;
    status = uvvar_decode_batch_values(serial_stream, encoded_capacity, serial_values,
                                       count, &serial_report);
    assert(status == UVVAR_OK && serial_report.accepted == count);
    assert(memcmp(values, serial_values, count * sizeof(*values)) == 0);

    uvvar_batch_report_t parallel_report;
    status = uvvar_decode_batch_values_mt(parallel_stream, encoded_capacity,
                                            parallel_values, count, &parallel_report, 8);
    assert(status == UVVAR_OK && parallel_report.accepted == count);
    assert(parallel_report.consumed == encoded_capacity);
    assert(parallel_report.first_bad_offset == UVVAR_NO_BAD_OFFSET);
    assert(memcmp(values, parallel_values, count * sizeof(*values)) == 0);

    status = uvvar_decode_batch_values_mt(parallel_stream, encoded_capacity,
                                            parallel_values, count, &parallel_report,
                                            UVVAR_MT_AUTO);
    assert(status == UVVAR_OK && parallel_report.accepted == count);
    assert(memcmp(values, parallel_values, count * sizeof(*values)) == 0);

    /* A large valid prefix followed by a two-byte truncated tail. */
    size_t bad_length = encoded_capacity + 2;
    uint8_t *bad_stream = malloc(bad_length);
    assert(bad_stream != NULL);
    memcpy(bad_stream, serial_stream, encoded_capacity);
    bad_stream[encoded_capacity] = 0x80;
    bad_stream[encoded_capacity + 1] = 0x80;

    uvvar_batch_report_t bad_report;
    status = uvvar_decode_batch_values_mt(bad_stream, bad_length, parallel_values,
                                           count, &bad_report, 8);
    assert(status == UVVAR_E_TRUNCATED);
    assert(bad_report.accepted == count);
    assert(bad_report.first_bad_start == encoded_capacity);
    assert(bad_report.first_bad_offset == bad_length);
    assert(memcmp(values, parallel_values, count * sizeof(*values)) == 0);

    free(bad_stream);
    free(parallel_stream);
    free(serial_stream);
    free(parallel_values);
    free(serial_values);
    free(values);

    puts("mt_tests: ok");
    return 0;
}
