#include "rtmp_chunk.h"

#include <fcntl.h>
#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct cli_state {
    FILE *output;
    uint64_t chunks;
    uint64_t messages;
} cli_state;

static void write_json_escaped(FILE *output, const char *value) {
    fputc('"', output);
    for (const unsigned char *p = (const unsigned char *)value; *p != '\0'; ++p) {
        switch (*p) {
            case '"': fputs("\\\"", output); break;
            case '\\': fputs("\\\\", output); break;
            case '\b': fputs("\\b", output); break;
            case '\f': fputs("\\f", output); break;
            case '\n': fputs("\\n", output); break;
            case '\r': fputs("\\r", output); break;
            case '\t': fputs("\\t", output); break;
            default:
                if (*p < 0x20) {
                    fprintf(output, "\\u%04x", *p);
                } else {
                    fputc((int)*p, output);
                }
                break;
        }
    }
    fputc('"', output);
}

static const char *chunk_type_name(uint8_t fmt) {
    switch (fmt) {
        case 0: return "type_0_absolute_full";
        case 1: return "type_1_delta_length_type";
        case 2: return "type_2_delta";
        case 3: return "type_3_inherited";
        default: return "unknown";
    }
}

static void print_chunk_event(const rtmp_chunk_event *event, void *user_data) {
    cli_state *state = (cli_state *)user_data;
    FILE *out = state->output;

    state->chunks += 1;
    state->messages += event->message_complete ? 1 : 0;

    fputs("{", out);
    fputs("\"schema\":", out);
    write_json_escaped(out, RTMP_CHUNK_SCHEMA);
    fputs(",\"record_type\":\"chunk\"", out);
    fprintf(out, ",\"sequence\":%llu", (unsigned long long)event->sequence);
    fputs(",\"connection_id\":", out);
    write_json_escaped(out, event->connection_id != NULL ? event->connection_id : "");
    fprintf(out, ",\"connection_generation\":%u", event->connection_generation);

    fprintf(out, ",\"offset\":%llu", (unsigned long long)event->offset);
    fprintf(out, ",\"header_offset\":%llu", (unsigned long long)event->offset);
    fprintf(out, ",\"header_end\":%llu", (unsigned long long)event->header_end);
    fprintf(out, ",\"header_range\":[%llu,%llu]",
            (unsigned long long)event->offset,
            (unsigned long long)event->header_end);
    fprintf(out, ",\"payload_offset\":%llu", (unsigned long long)event->payload_offset);
    fprintf(out, ",\"payload_end\":%llu", (unsigned long long)event->payload_end);
    fprintf(out, ",\"payload_range\":[%llu,%llu]",
            (unsigned long long)event->payload_offset,
            (unsigned long long)event->payload_end);

    fprintf(out, ",\"csid\":%u", event->csid);
    fprintf(out, ",\"stream_id\":%u", event->csid);
    fprintf(out, ",\"message_stream_id\":%u", event->message_stream_id);
    fprintf(out, ",\"fmt\":%u", event->fmt);
    fputs(",\"chunk_type\":", out);
    write_json_escaped(out, chunk_type_name(event->fmt));
    fprintf(out, ",\"chunk_type_code\":%u", event->fmt);
    fprintf(out, ",\"header_length\":%u", event->header_length);

    fprintf(out, ",\"message_type\":%u", event->message_type);
    fputs(",\"message_type_name\":", out);
    write_json_escaped(out, rtmp_message_type_name(event->message_type));
    fprintf(out, ",\"message_type_known\":%s", event->message_type_known ? "true" : "false");

    fprintf(out, ",\"timestamp\":%u", event->timestamp);
    fprintf(out, ",\"timestamp_field\":%u", event->timestamp_field);
    fputs(",\"timestamp_source\":", out);
    write_json_escaped(out, rtmp_timestamp_source_name(
        (rtmp_timestamp_source)event->timestamp_source));
    fprintf(out, ",\"extended_timestamp\":%s", event->extended_timestamp ? "true" : "false");

    fprintf(out, ",\"message_length\":%u", event->message_length);
    fprintf(out, ",\"payload_length\":%u", event->chunk_payload_length);
    fprintf(out, ",\"chunk_payload_length\":%u", event->chunk_payload_length);
    fprintf(out, ",\"message_offset\":%u", event->message_offset);
    fprintf(out, ",\"fragment_index\":%u", event->fragment_index);
    fprintf(out, ",\"message_chunk_count\":%u", event->message_chunk_count);

    fputs(",\"message_boundary\":", out);
    write_json_escaped(out, rtmp_boundary_name((rtmp_boundary)event->boundary));
    fprintf(out, ",\"message_start\":%s", event->message_start ? "true" : "false");
    fprintf(out, ",\"message_complete\":%s", event->message_complete ? "true" : "false");
    fprintf(out, ",\"empty_message\":%s", event->empty_message ? "true" : "false");
    fprintf(out, ",\"abort_target_csid\":%u", event->abort_target_csid);
    fputs(",\"accepted\":true}\n", out);
}

static void print_error_json(
    FILE *output,
    const rtmp_error *error,
    const char *connection_id,
    uint32_t generation
) {
    fputs("{\"schema\":\"rtmp-chunk-error/1\",\"record_type\":\"error\"", output);
    fputs(",\"connection_id\":", output);
    write_json_escaped(output, connection_id != NULL ? connection_id : "");
    fprintf(output, ",\"connection_generation\":%u", generation);
    fprintf(output, ",\"code\":%d", error->code);
    fputs(",\"code_name\":", output);
    write_json_escaped(output, rtmp_error_code_name(error->code));
    fprintf(output, ",\"status\":%d", error->status);
    fputs(",\"status_name\":", output);
    write_json_escaped(output, rtmp_status_name(error->status));
    fprintf(output, ",\"offset\":%llu", (unsigned long long)error->offset);
    fprintf(output, ",\"chunk_offset\":%llu", (unsigned long long)error->chunk_offset);
    fprintf(output, ",\"csid\":%u", error->csid);
    fputs(",\"message\":", output);
    write_json_escaped(output, error->message);
    fputs("}\n", output);
}

static void print_usage(FILE *output, const char *program) {
    fprintf(output,
            "Usage: %s [options] [input-file]\n"
            "Parse RTMP chunk stream data and emit one JSON object per physical chunk.\n\n"
            "Options:\n"
            "  --connection ID       Connection identity in every record (default: rtmp-connection)\n"
            "  --generation N        Connection generation/reconnect epoch (default: 1)\n"
            "  --read-block N        Feed input in blocks of N bytes for fragmentation tests\n"
            "  --help                Show this help\n\n"
            "Input defaults to standard input. Use - for standard input explicitly.\n",
            program);
}

int main(int argc, char **argv) {
    const char *connection_id = "rtmp-connection";
    uint32_t generation = 1;
    size_t read_block = 1u << 20;
    const char *input_path = NULL;

    static const struct option options[] = {
        {"connection", required_argument, NULL, 'c'},
        {"generation", required_argument, NULL, 'g'},
        {"read-block", required_argument, NULL, 'b'},
        {"help", no_argument, NULL, 'h'},
        {NULL, 0, NULL, 0}
    };

    int option;
    while ((option = getopt_long(argc, argv, "c:g:b:h", options, NULL)) != -1) {
        switch (option) {
            case 'c':
                connection_id = optarg;
                break;
            case 'g': {
                char *end = NULL;
                unsigned long value = strtoul(optarg, &end, 10);
                if (end == optarg || *end != '\0' || value == 0 || value > UINT32_MAX) {
                    fprintf(stderr, "rtmp-chunk: invalid --generation value: %s\n", optarg);
                    return 2;
                }
                generation = (uint32_t)value;
                break;
            }
            case 'b': {
                char *end = NULL;
                unsigned long long value = strtoull(optarg, &end, 10);
                if (end == optarg || *end != '\0' || value == 0 || value > (1u << 24)) {
                    fprintf(stderr, "rtmp-chunk: invalid --read-block value: %s\n", optarg);
                    return 2;
                }
                read_block = (size_t)value;
                break;
            }
            case 'h':
                print_usage(stdout, argv[0]);
                return 0;
            default:
                print_usage(stderr, argv[0]);
                return 2;
        }
    }

    if (optind < argc) {
        input_path = argv[optind];
        if (strcmp(input_path, "-") == 0) {
            input_path = NULL;
        }
    }
    if (optind + 1 < argc) {
        fprintf(stderr, "rtmp-chunk: unexpected extra arguments\n");
        return 2;
    }

    int input_fd = STDIN_FILENO;
    if (input_path != NULL) {
        input_fd = open(input_path, O_RDONLY);
        if (input_fd < 0) {
            perror("rtmp-chunk: open input");
            return 1;
        }
    }

    rtmp_config config;
    memset(&config, 0, sizeof(config));
    config.connection_id = connection_id;
    config.generation = generation;
    config.on_chunk = print_chunk_event;

    cli_state state;
    memset(&state, 0, sizeof(state));
    state.output = stdout;
    config.user_data = &state;

    rtmp_parser *parser = rtmp_parser_new(&config);
    if (parser == NULL) {
        fprintf(stderr, "rtmp-chunk: failed to allocate parser\n");
        if (input_fd != STDIN_FILENO) {
            close(input_fd);
        }
        return 1;
    }

    uint8_t *buffer = malloc(read_block);
    if (buffer == NULL) {
        fprintf(stderr, "rtmp-chunk: failed to allocate read buffer\n");
        rtmp_parser_free(parser);
        if (input_fd != STDIN_FILENO) {
            close(input_fd);
        }
        return 1;
    }

    int exit_code = 0;
    uint64_t input_bytes = 0;
    for (;;) {
        ssize_t read_count = read(input_fd, buffer, read_block);
        if (read_count < 0) {
            perror("rtmp-chunk: read input");
            exit_code = 1;
            break;
        }
        if (read_count == 0) {
            break;
        }
        input_bytes += (uint64_t)read_count;
        rtmp_status status = rtmp_parser_feed(parser, buffer, (size_t)read_count);
        if (status != RTMP_OK) {
            const rtmp_error *error = rtmp_parser_last_error(parser);
            if (error != NULL) {
                print_error_json(stdout, error, connection_id, generation);
            }
            exit_code = 1;
            break;
        }
    }

    if (exit_code == 0) {
        rtmp_status status = rtmp_parser_finish(parser);
        if (status != RTMP_OK) {
            const rtmp_error *error = rtmp_parser_last_error(parser);
            if (error != NULL) {
                print_error_json(stdout, error, connection_id, generation);
            }
            exit_code = 1;
        }
    }

    if (fflush(stdout) != 0) {
        perror("rtmp-chunk: flush output");
        exit_code = 1;
    }

    fprintf(stderr,
            "parsed_bytes=%llu chunks=%llu messages=%llu state_bytes=%zu\n",
            (unsigned long long)input_bytes,
            (unsigned long long)state.chunks,
            (unsigned long long)state.messages,
            rtmp_parser_state_bytes(parser));

    free(buffer);
    rtmp_parser_free(parser);
    if (input_fd != STDIN_FILENO) {
        close(input_fd);
    }
    return exit_code;
}
