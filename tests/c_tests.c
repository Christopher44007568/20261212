#include "uvvar.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static void check_encode_decode(uint64_t value, const uint8_t *expected, size_t expected_length) {
    uint8_t encoded[UVVAR_MAX_BYTES];
    size_t written = 999;
    uvvar_status_t status = uvvar_encode_one(value, encoded, sizeof(encoded), &written);
    assert(status == UVVAR_OK);
    assert(written == expected_length);
    assert(memcmp(encoded, expected, expected_length) == 0);

    uint64_t decoded = 0xdeadbeefULL;
    size_t read = 999;
    size_t bad = 12345;
    status = uvvar_decode_one(encoded, written, 0, &decoded, &read, &bad);
    assert(status == UVVAR_OK);
    assert(decoded == value);
    assert(read == expected_length);
    assert(bad == UVVAR_NO_BAD_OFFSET);
}

static void check_bad(const uint8_t *bytes, size_t length, uvvar_status_t expected,
                      size_t expected_bad_offset) {
    uint64_t value = 0;
    size_t read = 0;
    size_t bad = 999;
    uvvar_status_t status = uvvar_decode_one(bytes, length, 0, &value, &read, &bad);
    assert(status == expected);
    assert(bad == expected_bad_offset);

    uvvar_batch_report_t report;
    uvvar_record_t records[16];
    status = uvvar_decode_batch_records(bytes, length, records, 16, &report);
    assert(status == expected);
    assert(report.first_bad_offset == expected_bad_offset);
    assert(report.accepted == 0);
}

int main(void) {
    const uint8_t zero[] = {0x00};
    const uint8_t one[] = {0x01};
    const uint8_t max_u64[] = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01};
    const uint8_t max_i64_plus_one_minus_one[] = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f};

    check_encode_decode(0, zero, sizeof(zero));
    check_encode_decode(1, one, sizeof(one));
    check_encode_decode(127, (const uint8_t[]){0x7f}, 1);
    check_encode_decode(128, (const uint8_t[]){0x80, 0x01}, 2);
    check_encode_decode(UINT64_MAX, max_u64, sizeof(max_u64));
    check_encode_decode(INT64_MAX, max_i64_plus_one_minus_one, sizeof(max_i64_plus_one_minus_one));

    check_bad((const uint8_t[]){0x80}, 1, UVVAR_E_TRUNCATED, 1);
    check_bad((const uint8_t[]){0x80, 0x80}, 2, UVVAR_E_TRUNCATED, 2);
    check_bad((const uint8_t[]){0x81, 0x00}, 2, UVVAR_E_NONCANONICAL, 1);
    check_bad((const uint8_t[]){0xff, 0x00}, 2, UVVAR_E_NONCANONICAL, 1);
    check_bad((const uint8_t[]){0x80, 0x81, 0x00}, 3, UVVAR_E_NONCANONICAL, 2);
    check_bad((const uint8_t[]){0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00},
              10, UVVAR_E_NONCANONICAL, 9);
    check_bad((const uint8_t[]){0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x02},
              10, UVVAR_E_VALUE_OVERFLOW, 9);
    check_bad((const uint8_t[]){0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff},
              10, UVVAR_E_TOO_LONG, 9);

    uint8_t stream[] = {0x01, 0x81, 0x00, 0x02};
    uvvar_record_t records[4];
    uvvar_batch_report_t report;
    uvvar_status_t status = uvvar_decode_batch_records(stream, sizeof(stream), records, 4, &report);
    assert(status == UVVAR_E_NONCANONICAL);
    assert(report.accepted == 1);
    assert(report.consumed == 1);
    assert(report.first_bad_start == 1);
    assert(report.first_bad_offset == 2);
    assert(records[0].value == 1);
    assert(records[0].start == 0);
    assert(records[0].end == 1);
    assert(records[0].length == 1);
    assert(records[0].canonical == UVVAR_CANONICAL);

    status = uvvar_decode_batch_records(NULL, 0, NULL, 0, &report);
    assert(status == UVVAR_OK);
    assert(report.accepted == 0);
    assert(report.consumed == 0);

    uint64_t values[] = {0, 1, 127, 128, UINT64_MAX, 0, 1, UINT64_MAX};
    uint8_t encoded[sizeof(values) * UVVAR_MAX_BYTES];
    size_t encoded_length = 0;
    status = uvvar_encode_batch(values, sizeof(values) / sizeof(values[0]),
                                encoded, sizeof(encoded), &encoded_length);
    assert(status == UVVAR_OK);
    uint64_t decoded[sizeof(values) / sizeof(values[0])];
    status = uvvar_decode_batch_values(encoded, encoded_length, decoded,
                                       sizeof(decoded) / sizeof(decoded[0]), &report);
    assert(status == UVVAR_OK);
    assert(report.accepted == sizeof(values) / sizeof(values[0]));
    assert(memcmp(values, decoded, sizeof(values)) == 0);

    puts("c_tests: ok");
    return 0;
}
