#include "uvvar.h"

#include <string.h>

const char *uvvar_status_name(int status) {
    switch ((uvvar_status_t)status) {
    case UVVAR_OK:
        return "ok";
    case UVVAR_E_TRUNCATED:
        return "truncated_tail";
    case UVVAR_E_NONCANONICAL:
        return "non_canonical";
    case UVVAR_E_TOO_LONG:
        return "too_long";
    case UVVAR_E_VALUE_OVERFLOW:
        return "value_overflow";
    case UVVAR_E_INVALID_ARGUMENT:
        return "invalid_argument";
    case UVVAR_E_OUTPUT_TOO_SMALL:
        return "output_too_small";
    }
    return "unknown";
}

size_t uvvar_encoded_length(uint64_t value) {
    if (value == 0) {
        return 1;
    }
    unsigned bit_length = 64u - (unsigned)__builtin_clzll(value);
    return (size_t)((bit_length + 6u) / 7u);
}

size_t uvvar_encoded_batch_length(const uint64_t *values, size_t count) {
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        total += uvvar_encoded_length(values[i]);
    }
    return total;
}

uvvar_status_t uvvar_encode_one(uint64_t value,
                               uint8_t *output,
                               size_t output_capacity,
                               size_t *written) {
    if (output == NULL || written == NULL) {
        return UVVAR_E_INVALID_ARGUMENT;
    }

    size_t length = uvvar_encoded_length(value);
    if (output_capacity < length) {
        return UVVAR_E_OUTPUT_TOO_SMALL;
    }

    uint8_t *cursor = output;
    do {
        uint8_t byte = (uint8_t)(value & 0x7fU);
        value >>= 7;
        if (value != 0) {
            byte |= 0x80U;
        }
        *cursor++ = byte;
    } while (value != 0);

    *written = length;
    return UVVAR_OK;
}

size_t uvvar_encode_batch_into(const uint64_t *values,
                               size_t count,
                               uint8_t *output) {
    size_t written = 0;
    for (size_t i = 0; i < count; ++i) {
        uint64_t value = values[i];
        do {
            uint8_t byte = (uint8_t)(value & 0x7fU);
            value >>= 7;
            if (value != 0) {
                byte |= 0x80U;
            }
            output[written++] = byte;
        } while (value != 0);
    }
    return written;
}

uvvar_status_t uvvar_encode_batch(const uint64_t *values,
                                  size_t count,
                                  uint8_t *output,
                                  size_t output_capacity,
                                  size_t *written) {
    if (written == NULL || output == NULL) {
        return UVVAR_E_INVALID_ARGUMENT;
    }
    if (count != 0 && values == NULL) {
        return UVVAR_E_INVALID_ARGUMENT;
    }

    size_t required = uvvar_encoded_batch_length(values, count);
    if (output_capacity < required) {
        *written = 0;
        return UVVAR_E_OUTPUT_TOO_SMALL;
    }

    size_t actual = uvvar_encode_batch_into(values, count, output);
    *written = actual;
    return actual == required ? UVVAR_OK : UVVAR_E_INVALID_ARGUMENT;
}

typedef struct parse_result {
    uint64_t value;
    size_t length;
    size_t error_offset;
    uvvar_status_t status;
} parse_result_t;

static inline uint64_t decode_low_groups(uint64_t word, size_t length) {
    uint64_t value = word & 0x7fULL;
    switch (length) {
    case 8:
        value |= (word >> 7) & (0x7fULL << 49);
        /* fall through */
    case 7:
        value |= (word >> 6) & (0x7fULL << 42);
        /* fall through */
    case 6:
        value |= (word >> 5) & (0x7fULL << 35);
        /* fall through */
    case 5:
        value |= (word >> 4) & (0x7fULL << 28);
        /* fall through */
    case 4:
        value |= (word >> 3) & (0x7fULL << 21);
        /* fall through */
    case 3:
        value |= (word >> 2) & (0x7fULL << 14);
        /* fall through */
    case 2:
        value |= (word >> 1) & (0x7fULL << 7);
        /* fall through */
    case 1:
    default:
        break;
    }
    return value;
}

static uvvar_status_t parse_record_fast(const uint8_t *input,
                                        size_t base_offset,
                                        parse_result_t *result) {
    static const uint64_t continuation_high_bits = 0x8080808080808080ULL;
    uint64_t word;
    memcpy(&word, input, sizeof(word));

    uint64_t terminator_bits = (~word) & continuation_high_bits;
    if (terminator_bits != 0) {
        unsigned first_terminator_bit = (unsigned)__builtin_ctzll(terminator_bits);
        size_t length = (size_t)(first_terminator_bit / 8u) + 1u;
        unsigned last_payload =
            (unsigned)((word >> (8u * (length - 1u))) & 0x7fULL);

        if (length > 1u && last_payload == 0u) {
            result->error_offset = base_offset + length - 1u;
            result->status = UVVAR_E_NONCANONICAL;
            return UVVAR_E_NONCANONICAL;
        }

        result->value = decode_low_groups(word, length);
        result->length = length;
        result->error_offset = UVVAR_NO_BAD_OFFSET;
        result->status = UVVAR_OK;
        return UVVAR_OK;
    }

    uint8_t byte8 = input[8];
    if ((byte8 & 0x80U) == 0) {
        unsigned payload = (unsigned)(byte8 & 0x7fU);
        if (payload == 0u) {
            result->error_offset = base_offset + 8u;
            result->status = UVVAR_E_NONCANONICAL;
            return UVVAR_E_NONCANONICAL;
        }

        result->value = decode_low_groups(word, 8) | ((uint64_t)payload << 56);
        result->length = 9;
        result->error_offset = UVVAR_NO_BAD_OFFSET;
        result->status = UVVAR_OK;
        return UVVAR_OK;
    }

    uint8_t byte9 = input[9];
    if ((byte9 & 0x80U) == 0) {
        unsigned payload = (unsigned)(byte9 & 0x7fU);
        if (payload > 1u) {
            result->error_offset = base_offset + 9u;
            result->status = UVVAR_E_VALUE_OVERFLOW;
            return UVVAR_E_VALUE_OVERFLOW;
        }
        if (payload == 0u) {
            result->error_offset = base_offset + 9u;
            result->status = UVVAR_E_NONCANONICAL;
            return UVVAR_E_NONCANONICAL;
        }

        result->value = decode_low_groups(word, 8)
                      | ((uint64_t)(byte8 & 0x7fU) << 56)
                      | (1ULL << 63);
        result->length = 10;
        result->error_offset = UVVAR_NO_BAD_OFFSET;
        result->status = UVVAR_OK;
        return UVVAR_OK;
    }

    result->error_offset = base_offset + 9u;
    result->status = UVVAR_E_TOO_LONG;
    return UVVAR_E_TOO_LONG;
}

static uvvar_status_t parse_record(const uint8_t *input,
                                    size_t available,
                                    size_t base_offset,
                                    parse_result_t *result) {
    if (available >= UVVAR_MAX_BYTES) {
        return parse_record_fast(input, base_offset, result);
    }

    uint64_t value = 0;
    unsigned shift = 0;

    for (size_t i = 0; ; ++i) {
        if (i >= available) {
            result->error_offset = base_offset + i;
            result->status = UVVAR_E_TRUNCATED;
            return UVVAR_E_TRUNCATED;
        }

        uint8_t byte = input[i];
        value |= (uint64_t)(byte & 0x7fU) << shift;

        if ((byte & 0x80U) == 0) {
            size_t length = i + 1;
            unsigned payload = (unsigned)(byte & 0x7fU);

            if (length == UVVAR_MAX_BYTES) {
                if (payload > 1u) {
                    result->error_offset = base_offset + i;
                    result->status = UVVAR_E_VALUE_OVERFLOW;
                    return UVVAR_E_VALUE_OVERFLOW;
                }
                if (payload == 0u) {
                    result->error_offset = base_offset + i;
                    result->status = UVVAR_E_NONCANONICAL;
                    return UVVAR_E_NONCANONICAL;
                }
            } else if (length > 1u && payload == 0u) {
                result->error_offset = base_offset + i;
                result->status = UVVAR_E_NONCANONICAL;
                return UVVAR_E_NONCANONICAL;
            }

            result->value = value;
            result->length = length;
            result->error_offset = UVVAR_NO_BAD_OFFSET;
            result->status = UVVAR_OK;
            return UVVAR_OK;
        }

        if (i == UVVAR_MAX_BYTES - 1u) {
            result->error_offset = base_offset + i;
            result->status = UVVAR_E_TOO_LONG;
            return UVVAR_E_TOO_LONG;
        }

        shift += 7u;
    }
}

uvvar_status_t uvvar_decode_one(const uint8_t *input,
                                size_t input_length,
                                size_t position,
                                uint64_t *value,
                                size_t *bytes_read,
                                size_t *error_offset) {
    if (input == NULL || value == NULL || bytes_read == NULL || position > input_length) {
        return UVVAR_E_INVALID_ARGUMENT;
    }

    parse_result_t parsed;
    uvvar_status_t status = parse_record(input + position,
                                         input_length - position,
                                         position,
                                         &parsed);
    if (error_offset != NULL) {
        *error_offset = parsed.error_offset;
    }
    if (status != UVVAR_OK) {
        return status;
    }

    *value = parsed.value;
    *bytes_read = parsed.length;
    return UVVAR_OK;
}

typedef enum decode_sink {
    DECODE_VALUES = 0,
    DECODE_RECORDS = 1
} decode_sink_t;

static uvvar_status_t decode_batch(const uint8_t *input,
                                   size_t input_length,
                                   uint64_t *values,
                                   size_t value_capacity,
                                   uvvar_record_t *records,
                                   size_t record_capacity,
                                   uvvar_batch_report_t *report,
                                   decode_sink_t sink) {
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

    size_t cursor = 0;
    size_t index = 0;

    while (cursor < input_length) {
        parse_result_t parsed;
        uvvar_status_t status = parse_record(input + cursor,
                                             input_length - cursor,
                                             cursor,
                                             &parsed);
        if (status != UVVAR_OK) {
            report->accepted = index;
            report->consumed = cursor;
            report->first_bad_start = cursor;
            report->first_bad_offset = parsed.error_offset;
            report->status = (int)status;
            report->error_kind = (int)status;
            return status;
        }

        if (sink == DECODE_VALUES && values != NULL) {
            if (index >= value_capacity) {
                report->accepted = index;
                report->consumed = cursor;
                report->status = UVVAR_E_OUTPUT_TOO_SMALL;
                report->error_kind = UVVAR_E_OUTPUT_TOO_SMALL;
                return UVVAR_E_OUTPUT_TOO_SMALL;
            }
            values[index] = parsed.value;
        }

        if (sink == DECODE_RECORDS && records != NULL) {
            if (index >= record_capacity) {
                report->accepted = index;
                report->consumed = cursor;
                report->status = UVVAR_E_OUTPUT_TOO_SMALL;
                report->error_kind = UVVAR_E_OUTPUT_TOO_SMALL;
                return UVVAR_E_OUTPUT_TOO_SMALL;
            }
            records[index].value = parsed.value;
            records[index].start = cursor;
            records[index].end = cursor + parsed.length;
            records[index].length = (uint32_t)parsed.length;
            records[index].canonical = UVVAR_CANONICAL;
        }

        ++index;
        cursor += parsed.length;
    }

    report->accepted = index;
    report->consumed = input_length;
    report->status = UVVAR_OK;
    report->error_kind = UVVAR_OK;
    return UVVAR_OK;
}

uvvar_status_t uvvar_decode_batch_values(const uint8_t *input,
                                         size_t input_length,
                                         uint64_t *values,
                                         size_t value_capacity,
                                         uvvar_batch_report_t *report) {
    if (values == NULL && value_capacity != 0) {
        return UVVAR_E_INVALID_ARGUMENT;
    }
    return decode_batch(input, input_length, values, value_capacity,
                        NULL, 0, report, DECODE_VALUES);
}

uvvar_status_t uvvar_decode_batch_records(const uint8_t *input,
                                          size_t input_length,
                                          uvvar_record_t *records,
                                          size_t record_capacity,
                                          uvvar_batch_report_t *report) {
    if (records == NULL && record_capacity != 0) {
        return UVVAR_E_INVALID_ARGUMENT;
    }
    return decode_batch(input, input_length, NULL, 0,
                         records, record_capacity, report, DECODE_RECORDS);
}
