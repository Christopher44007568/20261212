#include "dlc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum cli_format {
    CLI_FORMAT_JSONL = 0,
    CLI_FORMAT_JSON = 1
} cli_format_t;

typedef struct cli_context {
    FILE *output;
    cli_format_t format;
    dlc_mode_t mode;
    int first_record;
    size_t record_count;
} cli_context_t;

static void write_json_escaped(FILE *output, const uint8_t *data, size_t length) {
    fputc('"', output);
    for (size_t i = 0; i < length; ++i) {
        uint8_t value = data[i];
        switch (value) {
            case '"': fputs("\\\"", output); break;
            case '\\': fputs("\\\\", output); break;
            case '\b': fputs("\\b", output); break;
            case '\f': fputs("\\f", output); break;
            case '\n': fputs("\\n", output); break;
            case '\r': fputs("\\r", output); break;
            case '\t': fputs("\\t", output); break;
            default:
                if (value < 0x20) {
                    fprintf(output, "\\u%04x", value);
                } else {
                    fputc((int)value, output);
                }
                break;
        }
    }
    fputc('"', output);
}

/*
 * Source text may contain an invalid UTF-8 byte from a damaged batch. Keep
 * the emitted JSON valid by replacing undecodable bytes; source_hex preserves
 * the exact byte range.
 */
static void write_json_utf8_lossy(FILE *output, const uint8_t *data, size_t length) {
    fputc('"', output);
    size_t i = 0;
    while (i < length) {
        uint8_t first = data[i];
        size_t sequence_length;
        int valid = 1;

        if (first < 0x80) {
            switch (first) {
                case '"': fputs("\\\"", output); break;
                case '\\': fputs("\\\\", output); break;
                case '\b': fputs("\\b", output); break;
                case '\f': fputs("\\f", output); break;
                case '\n': fputs("\\n", output); break;
                case '\r': fputs("\\r", output); break;
                case '\t': fputs("\\t", output); break;
                default:
                    if (first < 0x20) fprintf(output, "\\u%04x", first);
                    else fputc((int)first, output);
                    break;
            }
            ++i;
            continue;
        }

        if (first < 0x80) {
            sequence_length = 1;
        } else if ((first & 0xE0) == 0xC0 && first >= 0xC2) {
            sequence_length = 2;
        } else if ((first & 0xF0) == 0xE0) {
            sequence_length = 3;
        } else if ((first & 0xF8) == 0xF0 && first <= 0xF4) {
            sequence_length = 4;
        } else {
            sequence_length = 1;
            valid = 0;
        }

        if (valid && i + sequence_length > length) valid = 0;
        for (size_t offset = 1; valid && offset < sequence_length; ++offset) {
            if ((data[i + offset] & 0xC0) != 0x80) valid = 0;
        }

        if (!valid || first < 0x80) {
            fputs("\\ufffd", output);
            ++i;
            continue;
        }

        for (size_t offset = 0; offset < sequence_length; ++offset) {
            fputc((int)data[i + offset], output);
        }
        i += sequence_length;
    }
    fputc('"', output);
}

static void write_hex(FILE *output, const uint8_t *data, size_t length) {
    static const char digits[] = "0123456789abcdef";
    fputc('"', output);
    for (size_t i = 0; i < length; ++i) {
        fputc(digits[data[i] >> 4], output);
        fputc(digits[data[i] & 0x0F], output);
    }
    fputc('"', output);
}

static void write_codepoints(FILE *output, const uint32_t *codepoints, size_t count) {
    fputc('[', output);
    for (size_t i = 0; i < count; ++i) {
        if (i != 0) fputc(',', output);
        fprintf(output, "%u", codepoints[i]);
    }
    fputc(']', output);
}

static const char *mode_name(dlc_mode_t mode) {
    return mode == DLC_MODE_ENCODE ? "encode" : "decode";
}

static int write_record(void *user_data,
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
    cli_context_t *context = (cli_context_t *)user_data;
    FILE *output = context->output;

    if (context->format == CLI_FORMAT_JSON) {
        if (!context->first_record) fputc(',', output);
        context->first_record = 0;
    }

    ++context->record_count;

    fputs("{\"schema\":\"domain-label-codec/record/v1\",", output);
    fprintf(output, "\"mode\":\"%s\",", mode_name(context->mode));
    fprintf(output, "\"label_index\":%u,", info->label_index);
    fprintf(output, "\"item_index\":%u,", info->item_index);
    fprintf(output, "\"status\":\"%s\",",
            info->status == DLC_RECORD_VALID ? "valid" : "invalid");
    fprintf(output, "\"empty_input\":%s,", info->empty_input ? "true" : "false");

    fputs("\"input\":", output);
    write_json_utf8_lossy(output, source, source_len);
    fputs(",\"source_hex\":", output);
    write_hex(output, source, source_len);

    fputs(",\"ascii_text\":", output);
    write_json_utf8_lossy(output, ascii_text, ascii_len);

    fputs(",\"original_codepoints\":", output);
    write_codepoints(output, codepoints, codepoint_count);
    fprintf(output, ",\"codepoint_count\":%zu", codepoint_count);

    if (context->mode == DLC_MODE_DECODE && restored_utf8 != NULL) {
        fputs(",\"restored_text\":", output);
        write_json_utf8_lossy(output, restored_utf8, restored_len);
    } else {
        fputs(",\"restored_text\":null", output);
    }

    fputs(",\"consumed_range\":{", output);
    fprintf(output,
            "\"start_byte\":%u,\"end_byte\":%u,"
            "\"start_codepoint\":%u,\"end_codepoint\":%u,"
            "\"unit\":\"utf8_byte\"}",
            info->source_start_byte, info->source_end_byte,
            info->codepoint_start, info->codepoint_end);
    fputs(",\"source_range\":{", output);
    fprintf(output,
            "\"start_byte\":%u,\"end_byte\":%u,"
            "\"start_codepoint\":%u,\"end_codepoint\":%u}",
            info->source_start_byte, info->source_end_byte,
            info->codepoint_start, info->codepoint_end);

    if (info->status == DLC_RECORD_VALID && info->error_code == DLC_OK) {
        fputs(",\"illegal_position\":null", output);
        fputs(",\"error\":null", output);
    } else {
        fputs(",\"illegal_position\":{", output);
        fprintf(output,
                "\"byte_offset\":%u,\"codepoint_index\":%u,"
                "\"code\":\"dlc_%s\",\"message\":",
                info->illegal_byte_offset, info->illegal_codepoint_index,
                dlc_status_name(info->error_code == DLC_OK ? DLC_E_INTERNAL
                                                            : info->error_code));
        const char *illegal_message = dlc_error_message(
            info->error_code == DLC_OK ? DLC_E_INTERNAL : info->error_code);
        write_json_escaped(output, (const uint8_t *)illegal_message,
                           strlen(illegal_message));
        fputc('}', output);

        fputs(",\"error\":{\"code\":\"dlc_", output);
        fputs(dlc_status_name(info->error_code == DLC_OK ? DLC_E_INTERNAL
                                                         : info->error_code),
              output);
        fputs("\",\"message\":", output);
        const char *error_message = dlc_error_message(
            info->error_code == DLC_OK ? DLC_E_INTERNAL : info->error_code);
        write_json_escaped(output, (const uint8_t *)error_message,
                           strlen(error_message));
        fputc('}', output);
    }

    fprintf(output, ",\"roundtrip_verified\":%s",
            info->roundtrip_verified ? "true" : "false");
    fprintf(output, ",\"canonical_ascii\":%s",
            info->canonical_ascii ? "true" : "false");
    fprintf(output, ",\"dns_valid\":%s", info->dns_valid ? "true" : "false");
    fprintf(output, ",\"ace_prefix_case_error\":%s",
            info->ace_prefix_case_error ? "true" : "false");

    fputs(",\"canonical_ascii_text\":", output);
    write_json_utf8_lossy(output, canonical_ascii, canonical_len);

    fputc('}', output);
    if (context->format == CLI_FORMAT_JSONL) fputc('\n', output);
    return 0;
}

static uint8_t *read_all(FILE *input, size_t *length) {
    size_t capacity = 4096;
    size_t used = 0;
    uint8_t *buffer = malloc(capacity);
    if (buffer == NULL) return NULL;

    for (;;) {
        if (used == capacity) {
            size_t new_capacity = capacity * 2;
            uint8_t *grown = realloc(buffer, new_capacity);
            if (grown == NULL) {
                free(buffer);
                return NULL;
            }
            buffer = grown;
            capacity = new_capacity;
        }
        size_t read_count = fread(buffer + used, 1, capacity - used, input);
        used += read_count;
        if (read_count == 0) break;
    }
    *length = used;
    return buffer;
}

static void print_usage(FILE *output, const char *program) {
    fprintf(output,
            "Usage: %s <encode|decode> [options]\n"
            "Options:\n"
            "  --input PATH       Read UTF-8/ASCII batch from PATH (default: stdin)\n"
            "  --output PATH      Write JSONL/JSON to PATH (default: stdout)\n"
            "  --mode MODE        labels (one label per line, default) or domains\n"
            "  --policy POLICY    identity (case-preserving, default) or dns\n"
            "  --format FORMAT    jsonl (default) or json envelope\n"
            "  --help             Show this help\n",
            program);
}

int main(int argc, char **argv) {
    const char *program = argc > 0 ? argv[0] : "dlc";
    dlc_mode_t mode = DLC_MODE_ENCODE;
    dlc_policy_t policy = DLC_POLICY_IDENTITY;
    const char *input_path = NULL;
    const char *output_path = NULL;
    const char *scan_mode_name = "labels";
    cli_format_t format = CLI_FORMAT_JSONL;
    int mode_set = 0;

    if (argc < 2) {
        print_usage(stderr, program);
        return 1;
    }
    if (strcmp(argv[1], "encode") == 0) {
        mode = DLC_MODE_ENCODE;
        mode_set = 1;
    } else if (strcmp(argv[1], "decode") == 0) {
        mode = DLC_MODE_DECODE;
        mode_set = 1;
    } else if (strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0) {
        print_usage(stdout, program);
        return 0;
    } else {
        fprintf(stderr, "dlc: unknown command '%s'\n", argv[1]);
        print_usage(stderr, program);
        return 1;
    }

    for (int i = 2; i < argc; ++i) {
        const char *argument = argv[i];
        if (strcmp(argument, "--help") == 0 || strcmp(argument, "-h") == 0) {
            print_usage(stdout, program);
            return 0;
        } else if (strcmp(argument, "--input") == 0 && i + 1 < argc) {
            input_path = argv[++i];
        } else if (strcmp(argument, "--output") == 0 && i + 1 < argc) {
            output_path = argv[++i];
        } else if (strcmp(argument, "--mode") == 0 && i + 1 < argc) {
            scan_mode_name = argv[++i];
        } else if (strcmp(argument, "--policy") == 0 && i + 1 < argc) {
            const char *value = argv[++i];
            if (strcmp(value, "identity") == 0) policy = DLC_POLICY_IDENTITY;
            else if (strcmp(value, "dns") == 0) policy = DLC_POLICY_DNS;
            else {
                fprintf(stderr, "dlc: unknown policy '%s'\n", value);
                return 1;
            }
        } else if (strcmp(argument, "--format") == 0 && i + 1 < argc) {
            const char *value = argv[++i];
            if (strcmp(value, "jsonl") == 0) format = CLI_FORMAT_JSONL;
            else if (strcmp(value, "json") == 0) format = CLI_FORMAT_JSON;
            else {
                fprintf(stderr, "dlc: unknown format '%s'\n", value);
                return 1;
            }
        } else {
            fprintf(stderr, "dlc: unknown or incomplete option '%s'\n", argument);
            print_usage(stderr, program);
            return 1;
        }
    }
    (void)mode_set;

    int domain_scan = strcmp(scan_mode_name, "domains") == 0;
    if (!domain_scan && strcmp(scan_mode_name, "labels") != 0) {
        fprintf(stderr, "dlc: unknown scan mode '%s'\n", scan_mode_name);
        return 1;
    }

    FILE *input = stdin;
    if (input_path != NULL && strcmp(input_path, "-") != 0) {
        input = fopen(input_path, "rb");
        if (input == NULL) {
            fprintf(stderr, "dlc: cannot open input '%s'\n", input_path);
            return 1;
        }
    }

    size_t input_length = 0;
    uint8_t *input_buffer = read_all(input, &input_length);
    if (input_buffer == NULL) {
        fprintf(stderr, "dlc: failed to read input\n");
        if (input != stdin) fclose(input);
        return 1;
    }
    if (input != stdin) fclose(input);

    FILE *output = stdout;
    if (output_path != NULL && strcmp(output_path, "-") != 0) {
        output = fopen(output_path, "wb");
        if (output == NULL) {
            fprintf(stderr, "dlc: cannot open output '%s'\n", output_path);
            free(input_buffer);
            return 1;
        }
    }

    cli_context_t context;
    memset(&context, 0, sizeof(context));
    context.output = output;
    context.format = format;
    context.mode = mode;
    context.first_record = 1;

    dlc_batch_summary_t summary;
    memset(&summary, 0, sizeof(summary));

    if (format == CLI_FORMAT_JSON) {
        fputs("{\"schema\":\"domain-label-codec/batch/v1\",", output);
        fprintf(output, "\"mode\":\"%s\",", mode_name(mode));
        fprintf(output, "\"input_format\":\"%s\",", scan_mode_name);
        fprintf(output, "\"policy\":\"%s\",",
                policy == DLC_POLICY_DNS ? "dns" : "identity");
        fprintf(output, "\"empty_input\":%s,", input_length == 0 ? "true" : "false");
        fprintf(output, "\"input_bytes\":%zu,", input_length);
        fputs("\"records\":[", output);
    }

    int scan_rc;
    if (domain_scan) {
        scan_rc = dlc_scan_domains_lines(input_buffer, input_length, mode, policy,
                                         write_record, &context, &summary);
    } else {
        scan_rc = dlc_scan_labels_lines(input_buffer, input_length, mode, policy,
                                        write_record, &context, &summary);
    }

    if (format == CLI_FORMAT_JSON) {
        fputs("],\"summary\":{", output);
        fprintf(output,
                "\"item_count\":%zu,\"label_count\":%zu,"
                "\"valid_count\":%zu,\"invalid_count\":%zu,"
                "\"empty_label_count\":%zu,\"consumed_bytes\":%zu",
                summary.items, summary.labels, summary.valid_labels,
                summary.invalid_labels, summary.empty_labels,
                summary.consumed_bytes);
        if (summary.first_error_code != DLC_OK) {
            fprintf(output,
                    ",\"first_error\":{\"label_index\":%u,\"item_index\":%u,"
                    "\"byte_offset\":%u,\"code\":\"dlc_%s\"}}}",
                    summary.first_error_label_index,
                    summary.first_error_item_index,
                    summary.first_error_byte_offset,
                    dlc_status_name(summary.first_error_code));
        } else {
            fputs(",\"first_error\":null}}", output);
        }
    } else if (summary.labels == 0) {
        fputs("{\"schema\":\"domain-label-codec/batch/v1\",\"type\":\"empty_batch\",",
              output);
        fprintf(output, "\"mode\":\"%s\",\"input_format\":\"%s\","
                        "\"policy\":\"%s\",\"empty_input\":true,"
                        "\"input_bytes\":%zu,\"label_count\":0}\n",
                mode_name(mode), scan_mode_name,
                policy == DLC_POLICY_DNS ? "dns" : "identity", input_length);
    }

    if (scan_rc != 0) {
        fprintf(stderr, "dlc: batch scanner failed with code %d\n", scan_rc);
        free(input_buffer);
        if (output != stdout) fclose(output);
        return 1;
    }
    if (ferror(output)) {
        fprintf(stderr, "dlc: output write failed\n");
        free(input_buffer);
        if (output != stdout) fclose(output);
        return 1;
    }
    if (output != stdout) {
        if (fclose(output) != 0) {
            free(input_buffer);
            return 1;
        }
    }

    free(input_buffer);
    return summary.invalid_labels > 0 ? 2 : 0;
}
