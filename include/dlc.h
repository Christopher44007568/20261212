#ifndef DOMAIN_LABEL_CODEC_H
#define DOMAIN_LABEL_CODEC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DLC_SCHEMA "domain-label-codec/v1"
#define DLC_ACE_PREFIX "xn--"
#define DLC_ACE_PREFIX_LEN 4u
#define DLC_DNS_MAX_LABEL_OCTETS 63u
#define DLC_MAX_LABEL_CODEPOINTS 4096u
#define DLC_MAX_LABEL_BYTES 16384u
#define DLC_MAX_ASCII_OUTPUT 16384u
#define DLC_MAX_UTF8_OUTPUT 16384u

typedef enum dlc_status {
    DLC_OK = 0,
    DLC_E_UTF8 = 1,
    DLC_E_EMPTY_LABEL = 2,
    DLC_E_TOO_LONG = 3,
    DLC_E_INVALID_CHARACTER = 4,
    DLC_E_PUNYCODE = 5,
    DLC_E_ROUNDTRIP = 6,
    DLC_E_CAPACITY = 7,
    DLC_E_ARGUMENT = 8,
    DLC_E_INTERNAL = 9
} dlc_status_t;

typedef enum dlc_mode {
    DLC_MODE_ENCODE = 1,
    DLC_MODE_DECODE = 2
} dlc_mode_t;

/*
 * IDENTITY preserves every decoded scalar, including ASCII case. It is the
 * strict codec mode used for forensic round trips.
 *
 * DNS additionally enforces the 63-octet wire-label limit and rejects label
 * separators and control characters. The codec still does not perform the
 * large IDNA2003/UTS#46 mapping tables; callers needing Nameprep should use
 * the Python reference or a full IDNA library for that separate policy.
 */
typedef enum dlc_policy {
    DLC_POLICY_IDENTITY = 0,
    DLC_POLICY_DNS = 1
} dlc_policy_t;

typedef enum dlc_record_status {
    DLC_RECORD_VALID = 0,
    DLC_RECORD_INVALID = 1
} dlc_record_status_t;

typedef struct dlc_label_info {
    uint32_t label_index;
    uint32_t item_index;

    /* Byte and Unicode-code-point spans in the complete batch input. */
    uint32_t source_start_byte;
    uint32_t source_end_byte;
    uint32_t codepoint_start;
    uint32_t codepoint_end;
    uint32_t codepoint_count;

    uint32_t ascii_length;
    uint32_t canonical_length;
    uint32_t restored_codepoint_count;

    uint16_t status;
    uint16_t error_code;

    /* Offsets are relative to this label's source span. */
    uint32_t illegal_byte_offset;
    uint32_t illegal_codepoint_index;

    uint8_t empty_input;
    uint8_t roundtrip_verified;
    uint8_t canonical_ascii;
    uint8_t dns_valid;
    uint8_t ace_prefix_case_error;
} dlc_label_info_t;

typedef struct dlc_batch_summary {
    size_t input_bytes;
    size_t items;
    size_t labels;
    size_t valid_labels;
    size_t invalid_labels;
    size_t empty_labels;
    size_t consumed_bytes;

    uint32_t first_error_label_index;
    uint32_t first_error_item_index;
    uint32_t first_error_byte_offset;
    int first_error_code;
} dlc_batch_summary_t;

typedef int (*dlc_label_callback)(
    void *user_data,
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
    size_t canonical_len);

const char *dlc_status_name(int status);
const char *dlc_error_message(int status);

/* Strict UTF-8 decoding. On failure, cp_count is the valid prefix length. */
int dlc_utf8_decode(const uint8_t *input,
                    size_t input_len,
                    uint32_t *codepoints,
                    size_t codepoint_capacity,
                    size_t *codepoint_count,
                    size_t *error_byte_offset,
                    uint32_t *error_codepoint_index);

size_t dlc_utf8_encode_codepoint(uint32_t codepoint,
                                 uint8_t *output,
                                 size_t capacity);

/*
 * RFC 3492 Punycode, with the same deterministic behavior as Python's
 * standard-library punycode codec for the vectors used by the differential
 * suite. Returns the number of bytes written, or (size_t)-1 on capacity or
 * algorithm failure.
 */
size_t dlc_punycode_encode(const uint32_t *codepoints,
                           size_t codepoint_count,
                           char *output,
                           size_t output_capacity);

int dlc_punycode_decode(const uint8_t *input,
                        size_t input_len,
                        uint32_t *codepoints,
                        size_t codepoint_capacity,
                        size_t *codepoint_count,
                        size_t *error_offset);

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
                     dlc_label_info_t *info);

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
                     dlc_label_info_t *info);

/*
 * Newline-delimited labels. A final newline terminates the last line and does
 * not create an artificial empty tail. Blank interior lines are real empty
 * labels.
 */
int dlc_scan_labels_lines(const uint8_t *input,
                          size_t input_len,
                          dlc_mode_t mode,
                          dlc_policy_t policy,
                          dlc_label_callback callback,
                          void *user_data,
                          dlc_batch_summary_t *summary);

/*
 * Newline-delimited domains. ASCII dots are the only label boundaries. A
 * trailing dot yields the terminal empty/root label and is not swallowed.
 */
int dlc_scan_domains_lines(const uint8_t *input,
                           size_t input_len,
                           dlc_mode_t mode,
                           dlc_policy_t policy,
                           dlc_label_callback callback,
                           void *user_data,
                           dlc_batch_summary_t *summary);

/* Size of the reusable fixed-size per-batch diagnostic scratch. */
size_t dlc_batch_scratch_bytes(void);

#ifdef __cplusplus
}
#endif

#endif
