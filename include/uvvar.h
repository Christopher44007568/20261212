#ifndef UVVAR_H
#define UVVAR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Canonical unsigned LEB128 for uint64_t.
 *
 * Each wire byte carries seven payload bits. Bit 7 is the continuation bit.
 * The canonical encoding is the shortest encoding, uses at most ten bytes,
 * and the tenth byte may contain only bit 63 (its payload must be 0x01).
 */
#define UVVAR_MAX_BYTES 10u
#define UVVAR_U64_MAX UINT64_MAX
#define UVVAR_NO_BAD_OFFSET ((size_t)-1)

typedef enum uvvar_status {
    UVVAR_OK = 0,
    UVVAR_E_TRUNCATED = 1,
    UVVAR_E_NONCANONICAL = 2,
    UVVAR_E_TOO_LONG = 3,
    UVVAR_E_VALUE_OVERFLOW = 4,
    UVVAR_E_INVALID_ARGUMENT = 5,
    UVVAR_E_OUTPUT_TOO_SMALL = 6
} uvvar_status_t;

typedef enum uvvar_canonical {
    UVVAR_NON_CANONICAL = 0,
    UVVAR_CANONICAL = 1
} uvvar_canonical_t;

typedef struct uvvar_record {
    uint64_t value;
    size_t start;
    size_t end;
    uint32_t length;
    uint8_t canonical;
} uvvar_record_t;

typedef struct uvvar_batch_report {
    size_t accepted;
    size_t consumed;
    size_t first_bad_offset;
    size_t first_bad_start;
    int status;
    int error_kind;
} uvvar_batch_report_t;

const char *uvvar_status_name(int status);

size_t uvvar_encoded_length(uint64_t value);
size_t uvvar_encoded_batch_length(const uint64_t *values, size_t count);

uvvar_status_t uvvar_encode_one(uint64_t value,
                                uint8_t *output,
                                size_t output_capacity,
                                size_t *written);

/*
 * Computes the exact canonical length, checks capacity, and encodes the whole
 * batch. The length scan is part of this call's cost.
 */
uvvar_status_t uvvar_encode_batch(const uint64_t *values,
                                  size_t count,
                                  uint8_t *output,
                                  size_t output_capacity,
                                  size_t *written);

/*
 * Low-level write path. The caller must reserve at least
 * uvvar_encoded_batch_length(values, count) bytes.
 */
size_t uvvar_encode_batch_into(const uint64_t *values,
                               size_t count,
                               uint8_t *output);

uvvar_status_t uvvar_decode_one(const uint8_t *input,
                                size_t input_length,
                                size_t position,
                                uint64_t *value,
                                size_t *bytes_read,
                                size_t *error_offset);

uvvar_status_t uvvar_decode_batch_values(const uint8_t *input,
                                         size_t input_length,
                                         uint64_t *values,
                                         size_t value_capacity,
                                         uvvar_batch_report_t *report);

uvvar_status_t uvvar_decode_batch_records(const uint8_t *input,
                                          size_t input_length,
                                          uvvar_record_t *records,
                                          size_t record_capacity,
                                          uvvar_batch_report_t *report);

#ifdef __cplusplus
}
#endif

#endif
