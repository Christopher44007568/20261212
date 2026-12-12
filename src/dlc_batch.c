#include "dlc.h"

#include <string.h>

typedef struct dlc_scratch {
    uint32_t codepoints[DLC_MAX_LABEL_CODEPOINTS];
    uint8_t ascii[DLC_MAX_ASCII_OUTPUT];
    uint8_t restored_utf8[DLC_MAX_UTF8_OUTPUT];
    uint8_t canonical_ascii[DLC_MAX_ASCII_OUTPUT];
    uint32_t codepoint_cursor;
    size_t last_byte_end;
} dlc_scratch_t;

static uint32_t count_codepoint_boundaries(const uint8_t *input,
                                           size_t start,
                                           size_t end) {
    uint32_t count = 0;
    for (size_t i = start; i < end; ++i) {
        if ((input[i] & 0xC0u) != 0x80u) ++count;
    }
    return count;
}

static int emit_label(const uint8_t *input,
                      size_t input_len,
                      size_t label_start,
                      size_t label_end,
                      uint32_t label_index,
                      uint32_t item_index,
                      dlc_mode_t mode,
                      dlc_policy_t policy,
                      dlc_label_callback callback,
                      void *user_data,
                      dlc_batch_summary_t *summary,
                      dlc_scratch_t *scratch) {
    dlc_label_info_t info;
    size_t codepoint_count = 0;
    size_t restored_length = 0;
    size_t canonical_length = 0;
    int codec_rc;
    int callback_rc;

    (void)input_len;
    memset(&info, 0, sizeof(info));

    if (mode == DLC_MODE_ENCODE) {
        size_t ascii_length = 0;
        codec_rc = dlc_encode_label(
            input + label_start, label_end - label_start,
            label_index, item_index, 0, policy,
            scratch->ascii, sizeof(scratch->ascii), &ascii_length,
            scratch->codepoints, sizeof(scratch->codepoints) / sizeof(uint32_t),
            &codepoint_count, &info);
        info.ascii_length = (uint32_t)ascii_length;
        info.canonical_length = (uint32_t)ascii_length;
    } else {
        codec_rc = dlc_decode_label(
            input + label_start, label_end - label_start,
            label_index, item_index, 0, policy,
            scratch->codepoints, sizeof(scratch->codepoints) / sizeof(uint32_t),
            &codepoint_count,
            scratch->restored_utf8, sizeof(scratch->restored_utf8),
            &restored_length,
            scratch->canonical_ascii, sizeof(scratch->canonical_ascii),
            &canonical_length, &info);
    }

    info.source_start_byte = (uint32_t)label_start;
    info.source_end_byte = (uint32_t)label_end;

    uint32_t codepoint_start = scratch->codepoint_cursor;
    for (size_t i = scratch->last_byte_end; i < label_start; ++i) {
        if ((input[i] & 0xC0u) != 0x80u) ++codepoint_start;
    }
    uint32_t label_codepoints =
        count_codepoint_boundaries(input, label_start, label_end);
    info.codepoint_start = codepoint_start;
    info.codepoint_end = codepoint_start + label_codepoints;
    scratch->codepoint_cursor = info.codepoint_end;
    scratch->last_byte_end = label_end;

    if (summary != NULL) {
        ++summary->labels;
        if (info.status == DLC_RECORD_VALID && codec_rc == DLC_OK) {
            ++summary->valid_labels;
        } else {
            ++summary->invalid_labels;
            if (summary->first_error_code == DLC_OK) {
                summary->first_error_code = info.error_code;
                summary->first_error_label_index = label_index;
                summary->first_error_item_index = item_index;
                summary->first_error_byte_offset =
                    (uint32_t)(label_start + info.illegal_byte_offset);
            }
        }
        if (info.empty_input) ++summary->empty_labels;
    }

    const uint8_t *ascii_text;
    size_t ascii_len;
    const uint8_t *canonical_text;
    size_t canonical_len;
    const uint8_t *restored_text;

    if (mode == DLC_MODE_ENCODE) {
        ascii_text = scratch->ascii;
        ascii_len = info.ascii_length;
        canonical_text = scratch->ascii;
        canonical_len = info.canonical_length;
        restored_text = NULL;
    } else {
        ascii_text = input + label_start;
        ascii_len = label_end - label_start;
        canonical_text = scratch->canonical_ascii;
        canonical_len = info.canonical_length;
        restored_text = scratch->restored_utf8;
    }

    restored_text = (mode == DLC_MODE_DECODE) ? scratch->restored_utf8 : NULL;

    callback_rc = callback(user_data, &info,
                           input + label_start, label_end - label_start,
                           ascii_text, ascii_len,
                           scratch->codepoints, codepoint_count,
                           restored_text, restored_length,
                           canonical_text, canonical_len);
    return callback_rc;
}

static int scan_line_spans(const uint8_t *input, size_t input_len,
                           void *line_user,
                           int (*emit_line)(const uint8_t *, size_t, size_t, size_t,
                                            uint32_t, void *, dlc_scratch_t *),
                           dlc_scratch_t *scratch) {
    size_t line_start = 0;
    uint32_t item_index = 0;

    for (size_t position = 0; position < input_len; ++position) {
        if (input[position] != '\n') continue;

        size_t line_end = position;
        if (line_end > line_start && input[line_end - 1] == '\r') {
            --line_end;
        }

        int rc = emit_line(input, input_len, line_start, line_end,
                           item_index, line_user, scratch);
        if (rc != 0) return rc;

        ++item_index;
        line_start = position + 1;
    }

    if (line_start < input_len) {
        size_t line_end = input_len;
        if (line_end > line_start && input[line_end - 1] == '\r') {
            --line_end;
        }
        return emit_line(input, input_len, line_start, line_end,
                         item_index, line_user, scratch);
    }
    return 0;
}

typedef struct line_scan_context {
    dlc_mode_t mode;
    dlc_policy_t policy;
    dlc_label_callback callback;
    void *user_data;
    dlc_batch_summary_t *summary;
    size_t item_count;
} line_scan_context_t;

static int emit_labels_line(const uint8_t *input, size_t input_len,
                            size_t line_start, size_t line_end,
                            uint32_t item_index, void *user_data,
                            dlc_scratch_t *scratch) {
    line_scan_context_t *context = (line_scan_context_t *)user_data;
    ++context->item_count;

    return emit_label(input, input_len, line_start, line_end,
                      item_index, item_index, context->mode, context->policy,
                      context->callback, context->user_data,
                      context->summary, scratch);
}

static int emit_domain_line(const uint8_t *input, size_t input_len,
                            size_t line_start, size_t line_end,
                            uint32_t item_index, void *user_data,
                            dlc_scratch_t *scratch) {
    line_scan_context_t *context = (line_scan_context_t *)user_data;
    uint32_t label_index = 0;
    size_t label_start = line_start;
    ++context->item_count;

    for (size_t position = line_start; position < line_end; ++position) {
        if (input[position] != '.') continue;

        int rc = emit_label(input, input_len, label_start, position,
                            label_index++, item_index,
                            context->mode, context->policy,
                            context->callback, context->user_data,
                            context->summary, scratch);
        if (rc != 0) return rc;
        label_start = position + 1;
    }

    return emit_label(input, input_len, label_start, line_end,
                      label_index, item_index,
                      context->mode, context->policy,
                      context->callback, context->user_data,
                      context->summary, scratch);
}

static int scan_common(const uint8_t *input, size_t input_len,
                      dlc_mode_t mode, dlc_policy_t policy,
                      dlc_label_callback callback, void *user_data,
                      dlc_batch_summary_t *summary,
                      int (*emit_line)(const uint8_t *, size_t, size_t, size_t,
                                      uint32_t, void *, dlc_scratch_t *)) {
    dlc_scratch_t scratch;
    line_scan_context_t context;

    if (input == NULL || callback == NULL) return DLC_E_ARGUMENT;
    if (summary != NULL) memset(summary, 0, sizeof(*summary));

    memset(&scratch, 0, sizeof(scratch));
    memset(&context, 0, sizeof(context));
    context.mode = mode;
    context.policy = policy;
    context.callback = callback;
    context.user_data = user_data;
    context.summary = summary;

    if (summary != NULL) {
        summary->input_bytes = input_len;
        summary->first_error_code = DLC_OK;
    }

    int rc = scan_line_spans(input, input_len, &context, emit_line, &scratch);
    if (summary != NULL) {
        summary->consumed_bytes = input_len;
        summary->items = context.item_count;
    }
    return rc;
}

int dlc_scan_labels_lines(const uint8_t *input,
                          size_t input_len,
                          dlc_mode_t mode,
                          dlc_policy_t policy,
                          dlc_label_callback callback,
                          void *user_data,
                          dlc_batch_summary_t *summary) {
    return scan_common(input, input_len, mode, policy, callback, user_data,
                       summary, emit_labels_line);
}

int dlc_scan_domains_lines(const uint8_t *input,
                           size_t input_len,
                           dlc_mode_t mode,
                           dlc_policy_t policy,
                           dlc_label_callback callback,
                           void *user_data,
                           dlc_batch_summary_t *summary) {
    return scan_common(input, input_len, mode, policy, callback, user_data,
                       summary, emit_domain_line);
}

size_t dlc_batch_scratch_bytes(void) {
    return sizeof(dlc_scratch_t);
}
