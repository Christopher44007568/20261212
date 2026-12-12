#include "dlc.h"

#include <string.h>

static int codepoints_all_ascii(const uint32_t *codepoints, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (codepoints[i] >= 0x80) return 0;
    }
    return 1;
}

static size_t codepoint_byte_offset(const uint8_t *source, size_t source_len,
                                    uint32_t codepoint_index) {
    size_t byte_offset = 0;
    uint32_t seen = 0;

    while (byte_offset < source_len && seen < codepoint_index) {
        uint8_t first = source[byte_offset];
        size_t sequence_length;
        if (first < 0x80) {
            sequence_length = 1;
        } else if ((first & 0xE0) == 0xC0) {
            sequence_length = 2;
        } else if ((first & 0xF0) == 0xE0) {
            sequence_length = 3;
        } else if ((first & 0xF8) == 0xF0) {
            sequence_length = 4;
        } else {
            return byte_offset;
        }
        if (byte_offset + sequence_length > source_len) return byte_offset;
        byte_offset += sequence_length;
        ++seen;
    }
    return byte_offset;
}

/*
 * Wire-label checks used by DLC_POLICY_DNS. The identity policy still reports
 * dns_valid=false for these cases but does not reinterpret the codec result.
 */
static int validate_dns_label(const uint32_t *codepoints, size_t count,
                               const uint8_t *source, size_t source_len,
                               dlc_label_info_t *info) {
    if (count == 0) {
        info->empty_input = 1;
        info->illegal_byte_offset = 0;
        info->illegal_codepoint_index = 0;
        return DLC_E_EMPTY_LABEL;
    }

    for (size_t i = 0; i < count; ++i) {
        uint32_t codepoint = codepoints[i];
        int illegal = codepoint == '.' ||
                      codepoint == 0x20 ||
                      codepoint < 0x20 ||
                      codepoint == 0x7F ||
                      (codepoint >= 0x80 && codepoint <= 0x9F);
        if (illegal) {
            info->illegal_codepoint_index = (uint32_t)i;
            info->illegal_byte_offset =
                (uint32_t)codepoint_byte_offset(source, source_len, (uint32_t)i);
            return DLC_E_INVALID_CHARACTER;
        }
    }
    return DLC_OK;
}

static int build_domain_ascii(const uint32_t *codepoints,
                              size_t count,
                              uint8_t *output,
                              size_t capacity,
                              size_t *output_length) {
    if (codepoints_all_ascii(codepoints, count)) {
        if (capacity < count) return DLC_E_CAPACITY;
        for (size_t i = 0; i < count; ++i) {
            output[i] = (uint8_t)codepoints[i];
        }
        *output_length = count;
        return DLC_OK;
    }

    if (capacity < DLC_ACE_PREFIX_LEN) return DLC_E_CAPACITY;
    memcpy(output, DLC_ACE_PREFIX, DLC_ACE_PREFIX_LEN);

    size_t puny_length = dlc_punycode_encode(
        codepoints, count, (char *)output + DLC_ACE_PREFIX_LEN,
        capacity - DLC_ACE_PREFIX_LEN);
    if (puny_length == (size_t)-1) return DLC_E_PUNYCODE;

    *output_length = DLC_ACE_PREFIX_LEN + puny_length;
    return DLC_OK;
}

static int write_utf8_codepoints(const uint32_t *codepoints,
                                 size_t count,
                                 uint8_t *output,
                                 size_t capacity,
                                 size_t *output_length) {
    size_t written = 0;
    for (size_t i = 0; i < count; ++i) {
        uint8_t encoded[4];
        size_t length = dlc_utf8_encode_codepoint(
            codepoints[i], encoded, sizeof(encoded));
        if (length == 0 || written + length > capacity) {
            return DLC_E_CAPACITY;
        }
        memcpy(output + written, encoded, length);
        written += length;
    }
    *output_length = written;
    return DLC_OK;
}

int dlc_encode_label(const uint8_t *source,
                     size_t source_len,
                     uint32_t label_index,
                     uint32_t item_index,
                     uint32_t codepoint_start,
                     dlc_policy_t policy,
                     uint8_t *ascii_output,
                     size_t ascii_capacity,
                     size_t *ascii_length,
                     uint32_t *codepoint_output,
                     size_t codepoint_capacity,
                     size_t *codepoint_count,
                     dlc_label_info_t *info) {
    size_t decoded_count = 0;
    size_t utf8_error_offset = 0;
    uint32_t utf8_error_codepoint = 0;
    int rc;

    if (info == NULL || source == NULL || ascii_output == NULL ||
        ascii_length == NULL || codepoint_output == NULL ||
        codepoint_count == NULL) {
        return DLC_E_ARGUMENT;
    }

    memset(info, 0, sizeof(*info));
    info->label_index = label_index;
    info->item_index = item_index;
    info->source_start_byte = 0;
    info->source_end_byte = (uint32_t)source_len;
    info->codepoint_start = codepoint_start;
    info->codepoint_end = codepoint_start;
    info->empty_input = (source_len == 0);
    info->status = DLC_RECORD_INVALID;

    if (source_len == 0) {
        info->error_code = (uint16_t)DLC_E_EMPTY_LABEL;
        info->illegal_byte_offset = 0;
        info->illegal_codepoint_index = 0;
        *ascii_length = 0;
        *codepoint_count = 0;
        return DLC_E_EMPTY_LABEL;
    }
    if (source_len > DLC_MAX_LABEL_BYTES) {
        info->error_code = (uint16_t)DLC_E_TOO_LONG;
        info->illegal_byte_offset = (uint32_t)source_len;
        info->illegal_codepoint_index = DLC_MAX_LABEL_CODEPOINTS;
        *ascii_length = 0;
        *codepoint_count = 0;
        return DLC_E_TOO_LONG;
    }

    rc = dlc_utf8_decode(source, source_len, codepoint_output,
                         codepoint_capacity, &decoded_count,
                         &utf8_error_offset, &utf8_error_codepoint);
    *codepoint_count = decoded_count;
    info->codepoint_count = (uint32_t)decoded_count;
    info->codepoint_end = codepoint_start + (uint32_t)decoded_count;

    if (rc != DLC_OK) {
        info->error_code = (uint16_t)rc;
        info->illegal_byte_offset = (uint32_t)utf8_error_offset;
        info->illegal_codepoint_index = utf8_error_codepoint;
        *ascii_length = 0;
        return rc;
    }
    if (decoded_count > DLC_MAX_LABEL_CODEPOINTS) {
        info->error_code = (uint16_t)DLC_E_TOO_LONG;
        info->illegal_byte_offset = (uint32_t)source_len;
        return DLC_E_TOO_LONG;
    }

    size_t encoded_length = 0;
    rc = build_domain_ascii(codepoint_output, decoded_count, ascii_output,
                            ascii_capacity, &encoded_length);
    if (rc != DLC_OK) {
        info->error_code = (uint16_t)rc;
        info->illegal_byte_offset = (uint32_t)source_len;
        *ascii_length = 0;
        return rc;
    }
    *ascii_length = encoded_length;
    info->ascii_length = (uint32_t)encoded_length;
    info->canonical_length = (uint32_t)encoded_length;

    /* Mandatory identity and tail verification before a label is accepted. */
    int roundtrip_ok = 1;
    if (codepoints_all_ascii(codepoint_output, decoded_count)) {
        if (encoded_length != source_len ||
            memcmp(ascii_output, source, source_len) != 0) {
            roundtrip_ok = 0;
        }
    } else {
        if (encoded_length <= DLC_ACE_PREFIX_LEN ||
            memcmp(ascii_output, DLC_ACE_PREFIX, DLC_ACE_PREFIX_LEN) != 0) {
            roundtrip_ok = 0;
        } else {
            const uint8_t *puny = ascii_output + DLC_ACE_PREFIX_LEN;
            size_t puny_length = encoded_length - DLC_ACE_PREFIX_LEN;
            uint32_t verified_codepoints[DLC_MAX_LABEL_CODEPOINTS];
            size_t verified_count = 0;
            size_t puny_error = 0;

            rc = dlc_punycode_decode(puny, puny_length, verified_codepoints,
                                      DLC_MAX_LABEL_CODEPOINTS,
                                      &verified_count, &puny_error);
            if (rc != DLC_OK || verified_count != decoded_count ||
                memcmp(verified_codepoints, codepoint_output,
                       decoded_count * sizeof(uint32_t)) != 0) {
                roundtrip_ok = 0;
            }
        }
    }

    int dns_rc = validate_dns_label(codepoint_output, decoded_count, source,
                                     source_len, info);
    int length_ok = encoded_length <= DLC_DNS_MAX_LABEL_OCTETS;
    info->dns_valid = (uint8_t)(dns_rc == DLC_OK && length_ok);

    if (!roundtrip_ok) {
        info->error_code = (uint16_t)DLC_E_ROUNDTRIP;
        info->roundtrip_verified = 0;
        info->canonical_ascii = 0;
        return DLC_E_ROUNDTRIP;
    }
    info->roundtrip_verified = 1;
    info->canonical_ascii = 1;

    if (policy == DLC_POLICY_DNS) {
        if (dns_rc != DLC_OK) {
            info->error_code = (uint16_t)dns_rc;
            return dns_rc;
        }
        if (!length_ok) {
            info->error_code = (uint16_t)DLC_E_TOO_LONG;
            info->illegal_byte_offset = (uint32_t)encoded_length;
            info->illegal_codepoint_index = (uint32_t)decoded_count;
            return DLC_E_TOO_LONG;
        }
    }

    info->status = DLC_RECORD_VALID;
    info->error_code = DLC_OK;
    return DLC_OK;
}

static int ascii_prefix_is_ace(const uint8_t *source, size_t source_len, int *exact) {
    if (source_len < DLC_ACE_PREFIX_LEN) return 0;

    static const char expected[4] = {'x', 'n', '-', '-'};
    int same = 1;
    int case_insensitive = 1;
    for (size_t i = 0; i < DLC_ACE_PREFIX_LEN; ++i) {
        uint8_t actual = source[i];
        char lower = (char)((actual >= 'A' && actual <= 'Z') ? actual + 32 : actual);
        if (actual != (uint8_t)expected[i]) same = 0;
        if (lower != expected[i]) case_insensitive = 0;
    }
    *exact = same;
    return case_insensitive;
}

int dlc_decode_label(const uint8_t *source,
                     size_t source_len,
                     uint32_t label_index,
                     uint32_t item_index,
                     uint32_t codepoint_start,
                     dlc_policy_t policy,
                     uint32_t *codepoint_output,
                     size_t codepoint_capacity,
                     size_t *codepoint_count,
                     uint8_t *restored_output,
                     size_t restored_capacity,
                     size_t *restored_length,
                     uint8_t *canonical_output,
                     size_t canonical_capacity,
                     size_t *canonical_length,
                     dlc_label_info_t *info) {
    size_t count = 0;
    size_t utf8_length = 0;
    size_t canonical_len = 0;
    int ace_exact = 0;
    int ace_prefix;
    int rc;

    if (info == NULL || source == NULL || codepoint_output == NULL ||
        codepoint_count == NULL || restored_output == NULL ||
        restored_length == NULL || canonical_output == NULL ||
        canonical_length == NULL) {
        return DLC_E_ARGUMENT;
    }

    memset(info, 0, sizeof(*info));
    info->label_index = label_index;
    info->item_index = item_index;
    info->source_start_byte = 0;
    info->source_end_byte = (uint32_t)source_len;
    info->codepoint_start = codepoint_start;
    info->codepoint_end = codepoint_start;
    info->empty_input = (source_len == 0);
    info->status = DLC_RECORD_INVALID;
    *codepoint_count = 0;
    *restored_length = 0;
    *canonical_length = 0;

    if (source_len == 0) {
        info->error_code = (uint16_t)DLC_E_EMPTY_LABEL;
        return DLC_E_EMPTY_LABEL;
    }
    if (source_len > DLC_MAX_LABEL_BYTES) {
        info->error_code = (uint16_t)DLC_E_TOO_LONG;
        info->illegal_byte_offset = (uint32_t)source_len;
        return DLC_E_TOO_LONG;
    }

    for (size_t i = 0; i < source_len; ++i) {
        if (source[i] >= 0x80) {
            info->error_code = (uint16_t)DLC_E_UTF8;
            info->illegal_byte_offset = (uint32_t)i;
            info->illegal_codepoint_index = (uint32_t)i;
            return DLC_E_UTF8;
        }
    }

    ace_prefix = ascii_prefix_is_ace(source, source_len, &ace_exact);
    if (ace_prefix && !ace_exact) {
        info->ace_prefix_case_error = 1;
        info->error_code = (uint16_t)DLC_E_INVALID_CHARACTER;
        info->illegal_byte_offset = 0;
        info->illegal_codepoint_index = 0;
        return DLC_E_INVALID_CHARACTER;
    }

    if (!ace_prefix) {
        if (codepoint_capacity < source_len) return DLC_E_CAPACITY;
        for (size_t i = 0; i < source_len; ++i) {
            codepoint_output[i] = source[i];
        }
        count = source_len;
        *codepoint_count = count;
        info->codepoint_count = (uint32_t)count;
        info->codepoint_end = codepoint_start + (uint32_t)count;
        info->restored_codepoint_count = (uint32_t)count;

        if (restored_capacity < source_len) return DLC_E_CAPACITY;
        memcpy(restored_output, source, source_len);
        *restored_length = source_len;
        utf8_length = source_len;

        if (canonical_capacity < source_len) return DLC_E_CAPACITY;
        memcpy(canonical_output, source, source_len);
        *canonical_length = source_len;
        canonical_len = source_len;
        info->ascii_length = (uint32_t)source_len;
        info->canonical_length = (uint32_t)canonical_len;
        info->roundtrip_verified = 1;
        info->canonical_ascii = 1;

        int dns_rc = validate_dns_label(codepoint_output, count, source,
                                        source_len, info);
        int length_ok = source_len <= DLC_DNS_MAX_LABEL_OCTETS;
        info->dns_valid = (uint8_t)(dns_rc == DLC_OK && length_ok);
        if (policy == DLC_POLICY_DNS) {
            if (dns_rc != DLC_OK) {
                info->error_code = (uint16_t)dns_rc;
                return dns_rc;
            }
            if (!length_ok) {
                info->error_code = (uint16_t)DLC_E_TOO_LONG;
                info->illegal_byte_offset = (uint32_t)source_len;
                return DLC_E_TOO_LONG;
            }
        }

        info->status = DLC_RECORD_VALID;
        info->error_code = DLC_OK;
        return DLC_OK;
    }

    const uint8_t *puny_source = source + DLC_ACE_PREFIX_LEN;
    size_t puny_source_len = source_len - DLC_ACE_PREFIX_LEN;
    size_t puny_error = 0;

    rc = dlc_punycode_decode(puny_source, puny_source_len, codepoint_output,
                             codepoint_capacity, &count, &puny_error);
    *codepoint_count = count;
    info->codepoint_count = (uint32_t)count;
    info->restored_codepoint_count = (uint32_t)count;
    info->codepoint_end = codepoint_start + (uint32_t)count;
    if (rc != DLC_OK) {
        info->error_code = (uint16_t)rc;
        info->illegal_byte_offset =
            (uint32_t)(DLC_ACE_PREFIX_LEN + puny_error);
        info->illegal_codepoint_index = (uint32_t)count;
        return rc;
    }
    if (count == 0) {
        info->empty_input = 1;
        info->error_code = (uint16_t)DLC_E_EMPTY_LABEL;
        return DLC_E_EMPTY_LABEL;
    }

    rc = write_utf8_codepoints(codepoint_output, count, restored_output,
                                restored_capacity, &utf8_length);
    if (rc != DLC_OK) {
        info->error_code = (uint16_t)rc;
        return rc;
    }
    *restored_length = utf8_length;

    rc = build_domain_ascii(codepoint_output, count, canonical_output,
                             canonical_capacity, &canonical_len);
    if (rc != DLC_OK) {
        info->error_code = (uint16_t)rc;
        return rc;
    }
    *canonical_length = canonical_len;
    info->canonical_length = (uint32_t)canonical_len;
    info->ascii_length = (uint32_t)source_len;

    if (canonical_len != source_len ||
        memcmp(canonical_output, source, source_len) != 0) {
        size_t mismatch = 0;
        while (mismatch < source_len && mismatch < canonical_len &&
               canonical_output[mismatch] == source[mismatch]) {
            ++mismatch;
        }
        info->error_code = (uint16_t)DLC_E_ROUNDTRIP;
        info->roundtrip_verified = 0;
        info->canonical_ascii = 0;
        info->illegal_byte_offset = (uint32_t)mismatch;
        info->illegal_codepoint_index = (uint32_t)mismatch;
        return DLC_E_ROUNDTRIP;
    }

    info->roundtrip_verified = 1;
    info->canonical_ascii = 1;

    int dns_rc = validate_dns_label(codepoint_output, count, restored_output,
                                     utf8_length, info);
    int length_ok = canonical_len <= DLC_DNS_MAX_LABEL_OCTETS;
    info->dns_valid = (uint8_t)(dns_rc == DLC_OK && length_ok);
    if (policy == DLC_POLICY_DNS) {
        if (dns_rc != DLC_OK) {
            info->error_code = (uint16_t)dns_rc;
            return dns_rc;
        }
        if (!length_ok) {
            info->error_code = (uint16_t)DLC_E_TOO_LONG;
            info->illegal_byte_offset = (uint32_t)canonical_len;
            return DLC_E_TOO_LONG;
        }
    }

    info->status = DLC_RECORD_VALID;
    info->error_code = DLC_OK;
    return DLC_OK;
}
