#include "dlc.h"

#include <stdlib.h>
#include <string.h>

static const char DLC_PUNYCODE_DIGITS[] =
    "abcdefghijklmnopqrstuvwxyz0123456789";

const char *dlc_status_name(int status) {
    switch (status) {
        case DLC_OK: return "ok";
        case DLC_E_UTF8: return "utf8";
        case DLC_E_EMPTY_LABEL: return "empty_label";
        case DLC_E_TOO_LONG: return "too_long";
        case DLC_E_INVALID_CHARACTER: return "invalid_character";
        case DLC_E_PUNYCODE: return "punycode";
        case DLC_E_ROUNDTRIP: return "roundtrip_mismatch";
        case DLC_E_CAPACITY: return "capacity";
        case DLC_E_ARGUMENT: return "argument";
        case DLC_E_INTERNAL: return "internal";
        default: return "unknown";
    }
}

const char *dlc_error_message(int status) {
    switch (status) {
        case DLC_OK: return "valid";
        case DLC_E_UTF8: return "invalid UTF-8 sequence or unsupported Unicode scalar";
        case DLC_E_EMPTY_LABEL: return "label is empty";
        case DLC_E_TOO_LONG: return "label exceeds the configured length limit";
        case DLC_E_INVALID_CHARACTER: return "label contains an illegal domain character";
        case DLC_E_PUNYCODE: return "malformed Punycode variable-length integer or trailing data";
        case DLC_E_ROUNDTRIP: return "decoded label does not re-encode to the supplied ASCII identity";
        case DLC_E_CAPACITY: return "caller output buffer is too small";
        case DLC_E_ARGUMENT: return "invalid argument";
        case DLC_E_INTERNAL: return "internal codec failure";
        default: return "unknown codec error";
    }
}

int dlc_utf8_decode(const uint8_t *input,
                    size_t input_len,
                    uint32_t *codepoints,
                    size_t codepoint_capacity,
                    size_t *codepoint_count,
                    size_t *error_byte_offset,
                    uint32_t *error_codepoint_index) {
    size_t index = 0;
    size_t count = 0;

    if (codepoint_count != NULL) {
        *codepoint_count = 0;
    }
    if (error_byte_offset != NULL) {
        *error_byte_offset = 0;
    }
    if (error_codepoint_index != NULL) {
        *error_codepoint_index = 0;
    }
    if (input == NULL || codepoints == NULL || codepoint_count == NULL) {
        return DLC_E_ARGUMENT;
    }

    while (index < input_len) {
        uint8_t first = input[index];
        size_t sequence_length;
        uint32_t value;

        if (first < 0x80) {
            sequence_length = 1;
            value = first;
        } else if ((first & 0xE0) == 0xC0) {
            sequence_length = 2;
            value = first & 0x1F;
            if (first < 0xC2) {
                goto invalid_utf8;
            }
        } else if ((first & 0xF0) == 0xE0) {
            sequence_length = 3;
            value = first & 0x0F;
        } else if ((first & 0xF8) == 0xF0) {
            sequence_length = 4;
            value = first & 0x07;
            if (first > 0xF4) {
                goto invalid_utf8;
            }
        } else {
            goto invalid_utf8;
        }

        if (index + sequence_length > input_len) {
            if (error_byte_offset != NULL) {
                *error_byte_offset = index;
            }
            if (error_codepoint_index != NULL) {
                *error_codepoint_index = (uint32_t)count;
            }
            *codepoint_count = count;
            return DLC_E_UTF8;
        }

        for (size_t offset = 1; offset < sequence_length; ++offset) {
            uint8_t continuation = input[index + offset];
            if ((continuation & 0xC0) != 0x80) {
                if (error_byte_offset != NULL) {
                    *error_byte_offset = index + offset;
                }
                if (error_codepoint_index != NULL) {
                    *error_codepoint_index = (uint32_t)count;
                }
                *codepoint_count = count;
                return DLC_E_UTF8;
            }
            value = (value << 6) | (uint32_t)(continuation & 0x3F);
        }

        if ((sequence_length == 3 && value < 0x800) ||
            (sequence_length == 4 && value < 0x10000) ||
            value > 0x10FFFFu ||
            (value >= 0xD800u && value <= 0xDFFFu)) {
            goto invalid_utf8;
        }

        if (count >= codepoint_capacity) {
            if (error_byte_offset != NULL) {
                *error_byte_offset = index;
            }
            if (error_codepoint_index != NULL) {
                *error_codepoint_index = (uint32_t)count;
            }
            *codepoint_count = count;
            return DLC_E_CAPACITY;
        }

        codepoints[count++] = value;
        index += sequence_length;
    }

    *codepoint_count = count;
    return DLC_OK;

invalid_utf8:
    if (error_byte_offset != NULL) {
        *error_byte_offset = index;
    }
    if (error_codepoint_index != NULL) {
        *error_codepoint_index = (uint32_t)count;
    }
    *codepoint_count = count;
    return DLC_E_UTF8;
}

size_t dlc_utf8_encode_codepoint(uint32_t codepoint, uint8_t *output, size_t capacity) {
    if (codepoint < 0x80) {
        if (capacity < 1) return 0;
        output[0] = (uint8_t)codepoint;
        return 1;
    }
    if (codepoint < 0x800) {
        if (capacity < 2) return 0;
        output[0] = (uint8_t)(0xC0 | (codepoint >> 6));
        output[1] = (uint8_t)(0x80 | (codepoint & 0x3F));
        return 2;
    }
    if (codepoint < 0x10000) {
        if (capacity < 3) return 0;
        output[0] = (uint8_t)(0xE0 | (codepoint >> 12));
        output[1] = (uint8_t)(0x80 | ((codepoint >> 6) & 0x3F));
        output[2] = (uint8_t)(0x80 | (codepoint & 0x3F));
        return 3;
    }
    if (capacity < 4) return 0;
    output[0] = (uint8_t)(0xF0 | (codepoint >> 18));
    output[1] = (uint8_t)(0x80 | ((codepoint >> 12) & 0x3F));
    output[2] = (uint8_t)(0x80 | ((codepoint >> 6) & 0x3F));
    output[3] = (uint8_t)(0x80 | (codepoint & 0x3F));
    return 4;
}

static int append_bytes(char *output, size_t capacity, size_t *position,
                       const char *data, size_t length) {
    if (*position > capacity || length > capacity - *position) {
        return -1;
    }
    memcpy(output + *position, data, length);
    *position += length;
    return 0;
}

static int append_char(char *output, size_t capacity, size_t *position, char value) {
    return append_bytes(output, capacity, position, &value, 1);
}

static uint32_t punycode_t_parameter(uint32_t j, uint32_t bias) {
    int64_t value = (int64_t)36 * (int64_t)(j + 1u) - (int64_t)bias;
    if (value < 1u) return 1u;
    if (value > 26u) return 26u;
    return value;
}

static uint32_t punycode_adapt(uint64_t delta, int first, uint32_t number_of_codepoints) {
    uint32_t divisions = 0;

    if (first) {
        delta /= 700;
    } else {
        delta /= 2;
    }
    delta += delta / (uint64_t)number_of_codepoints;

    while (delta > 455) {
        delta /= 35;
        divisions += 36;
    }
    return divisions + (uint32_t)(36u * delta / (delta + 38u));
}

static int append_generalized_integer(uint64_t value,
                                      uint32_t bias,
                                      char *output,
                                      size_t capacity,
                                      size_t *position) {
    uint32_t j = 0;

    for (;;) {
        uint32_t t = punycode_t_parameter(j, bias);
        if (value < t) {
            return append_char(output, capacity, position,
                               DLC_PUNYCODE_DIGITS[value]);
        }

        uint64_t remainder = (value - t) % (uint64_t)(36u - t);
        uint32_t digit_index = t + (uint32_t)remainder;
        int rc = append_char(output, capacity, position,
                             DLC_PUNYCODE_DIGITS[digit_index]);
        if (rc != 0) return rc;

        value = (value - t) / (uint64_t)(36u - t);
        ++j;
    }
}

static int compare_uint32(const void *left, const void *right) {
    uint32_t a = *(const uint32_t *)left;
    uint32_t b = *(const uint32_t *)right;
    return (a > b) - (a < b);
}

size_t dlc_punycode_encode(const uint32_t *codepoints,
                           size_t codepoint_count,
                           char *output,
                           size_t output_capacity) {
    uint32_t extended[DLC_MAX_LABEL_CODEPOINTS];
    uint64_t deltas[DLC_MAX_LABEL_CODEPOINTS];
    size_t extended_count = 0;
    size_t delta_count = 0;
    size_t base_count = 0;
    size_t position = 0;

    if (codepoints == NULL || output == NULL ||
        codepoint_count > DLC_MAX_LABEL_CODEPOINTS) {
        return (size_t)-1;
    }

    for (size_t i = 0; i < codepoint_count; ++i) {
        if (codepoints[i] < 0x80) {
            ++base_count;
        } else {
            int present = 0;
            for (size_t j = 0; j < extended_count; ++j) {
                if (extended[j] == codepoints[i]) {
                    present = 1;
                    break;
                }
            }
            if (!present) {
                extended[extended_count++] = codepoints[i];
            }
        }
    }

    qsort(extended, extended_count, sizeof(uint32_t), compare_uint32);

    uint32_t previous_character = 0x80;
    int32_t previous_index = -1;

    for (size_t extended_index = 0; extended_index < extended_count; ++extended_index) {
        uint32_t character = extended[extended_index];
        uint32_t shorter_count = 0;

        for (size_t i = 0; i < codepoint_count; ++i) {
            if (codepoints[i] < character) {
                ++shorter_count;
            }
        }

        uint64_t delta = (uint64_t)(shorter_count + 1u) *
                         (uint64_t)(character - previous_character);
        int32_t scan_index = -1;
        int32_t scan_position = -1;

        for (;;) {
            ++scan_position;
            if ((size_t)scan_position >= codepoint_count) {
                break;
            }

            uint32_t current = codepoints[scan_position];
            if (current == character) {
                int32_t returned_index = scan_index + 1;
                delta += (uint64_t)(returned_index - previous_index);
                if (delta == 0) {
                    return (size_t)-1;
                }
                deltas[delta_count++] = delta - 1u;
                previous_index = returned_index;
                delta = 0;
                scan_index = returned_index;
            } else if (current < character) {
                ++scan_index;
            }
        }

        previous_character = character;
    }

    for (size_t i = 0; i < codepoint_count; ++i) {
        if (codepoints[i] < 0x80) {
            char basic = (char)codepoints[i];
            if (append_char(output, output_capacity, &position, basic) != 0) {
                return (size_t)-1;
            }
        }
    }

    if (base_count > 0) {
        if (append_char(output, output_capacity, &position, '-') != 0) {
            return (size_t)-1;
        }
    }

    uint32_t bias = 72;
    for (size_t i = 0; i < delta_count; ++i) {
        if (append_generalized_integer(deltas[i], bias, output,
                                       output_capacity, &position) != 0) {
            return (size_t)-1;
        }
        bias = punycode_adapt(deltas[i], i == 0,
                              (uint32_t)(base_count + i + 1u));
    }

    return position;
}

static int decode_generalized_integer(const uint8_t *input,
                                      size_t input_len,
                                      size_t *position,
                                      uint32_t initial_bias,
                                      uint64_t *value,
                                      size_t *error_offset) {
    uint64_t result = 0;
    unsigned __int128 weight = 1;
    uint32_t j = 0;
    uint32_t bias = initial_bias;

    for (;;) {
        if (*position >= input_len) {
            if (error_offset != NULL) *error_offset = input_len;
            return DLC_E_PUNYCODE;
        }

        uint8_t encoded = input[*position];
        size_t character_offset = *position;
        ++*position;

        uint32_t digit;
        if (encoded >= 'A' && encoded <= 'Z') {
            digit = (uint32_t)(encoded - 'A');
        } else if (encoded >= 'a' && encoded <= 'z') {
            digit = (uint32_t)(encoded - 'a');
        } else if (encoded >= '0' && encoded <= '9') {
            digit = (uint32_t)(encoded - '0' + 26);
        } else {
            if (error_offset != NULL) *error_offset = character_offset;
            return DLC_E_PUNYCODE;
        }

        uint32_t t = punycode_t_parameter(j, bias);
        result += (uint64_t)((unsigned __int128)digit * weight);
        if (result > 0x10FFFF00u) {
            if (error_offset != NULL) *error_offset = character_offset;
            return DLC_E_PUNYCODE;
        }

        if (digit < t) {
            *value = result;
            return DLC_OK;
        }

        weight *= (uint64_t)(36u - t);
        if (weight > ((unsigned __int128)UINT64_MAX)) {
            if (error_offset != NULL) *error_offset = character_offset;
            return DLC_E_PUNYCODE;
        }
        ++j;
    }
}

int dlc_punycode_decode(const uint8_t *input,
                        size_t input_len,
                        uint32_t *codepoints,
                        size_t codepoint_capacity,
                        size_t *codepoint_count,
                        size_t *error_offset) {
    size_t count = 0;
    size_t delimiter = (size_t)-1;

    if (codepoint_count != NULL) *codepoint_count = 0;
    if (error_offset != NULL) *error_offset = 0;
    if (input == NULL || codepoints == NULL || codepoint_count == NULL) {
        return DLC_E_ARGUMENT;
    }

    for (size_t i = 0; i < input_len; ++i) {
        if (input[i] >= 0x80) {
            if (error_offset != NULL) *error_offset = i;
            *codepoint_count = 0;
            return DLC_E_PUNYCODE;
        }
        if (input[i] == '-') {
            delimiter = i;
        }
    }

    size_t extended_start;
    size_t extended_len;
    uint32_t decoder_bias = 72;
    if (delimiter == (size_t)-1) {
        extended_start = 0;
        extended_len = input_len;
    } else {
        for (size_t i = 0; i < delimiter && count < codepoint_capacity; ++i) {
            codepoints[count++] = input[i];
        }
        if (delimiter > count) {
            *codepoint_count = count;
            return DLC_E_CAPACITY;
        }
        extended_start = delimiter + 1;
        extended_len = input_len - extended_start;
    }

    const uint8_t *extended = input + extended_start;
    size_t position = 0;
    uint32_t character = 0x80;
    int64_t insertion_position = -1;
    int first_number = 1;

    while (position < extended_len) {
        uint64_t delta;
        size_t number_error = 0;
        int rc = decode_generalized_integer(extended, extended_len, &position,
                                            decoder_bias, &delta, &number_error);
        if (rc != DLC_OK) {
            if (error_offset != NULL) {
                *error_offset = extended_start + number_error;
            }
            *codepoint_count = count;
            return rc;
        }

        insertion_position += (int64_t)delta + 1;
        character += (uint32_t)(insertion_position / (int64_t)(count + 1u));
        insertion_position %= (int64_t)(count + 1u);
        size_t insert_at = (size_t)insertion_position;

        if (character > 0x10FFFFu ||
            (character >= 0xD800u && character <= 0xDFFFu)) {
            if (error_offset != NULL) {
                *error_offset = extended_start + position;
            }
            *codepoint_count = count;
            return DLC_E_PUNYCODE;
        }
        if (count >= codepoint_capacity) {
            if (error_offset != NULL) *error_offset = extended_start + position;
            *codepoint_count = count;
            return DLC_E_CAPACITY;
        }

        for (size_t i = count; i > insert_at; --i) {
            codepoints[i] = codepoints[i - 1];
        }
        codepoints[insert_at] = character;
        ++count;

        decoder_bias = punycode_adapt(delta, first_number, (uint32_t)count);
        first_number = 0;
    }

    *codepoint_count = count;
    return DLC_OK;
}
