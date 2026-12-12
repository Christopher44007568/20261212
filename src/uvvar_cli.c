#include "uvvar.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint8_t *read_file(const char *path, size_t *length_out) {
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        fprintf(stderr, "cannot open %s\n", path);
        return NULL;
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        fprintf(stderr, "cannot seek %s\n", path);
        fclose(file);
        return NULL;
    }
    long signed_length = ftell(file);
    if (signed_length < 0) {
        fprintf(stderr, "cannot stat %s\n", path);
        fclose(file);
        return NULL;
    }
    rewind(file);
    size_t length = (size_t)signed_length;
    uint8_t *buffer = malloc(length == 0 ? 1 : length);
    if (buffer == NULL) {
        fprintf(stderr, "out of memory reading %s\n", path);
        fclose(file);
        return NULL;
    }
    size_t read = fread(buffer, 1, length, file);
    fclose(file);
    if (read != length) {
        fprintf(stderr, "short read from %s\n", path);
        free(buffer);
        return NULL;
    }
    *length_out = length;
    return buffer;
}

static int write_file(const char *path, const uint8_t *data, size_t length) {
    FILE *file = fopen(path, "wb");
    if (file == NULL) {
        fprintf(stderr, "cannot write %s\n", path);
        return 1;
    }
    if (length != 0 && fwrite(data, 1, length, file) != length) {
        fprintf(stderr, "short write to %s\n", path);
        fclose(file);
        return 1;
    }
    if (fclose(file) != 0) {
        fprintf(stderr, "close failed for %s\n", path);
        return 1;
    }
    return 0;
}

static int command_encode(const char *input_path, const char *output_path) {
    size_t input_length = 0;
    uint8_t *input = read_file(input_path, &input_length);
    if (input == NULL) {
        return 1;
    }
    if (input_length % sizeof(uint64_t) != 0) {
        fprintf(stderr, "input must be little-endian uint64 records, length %zu is not divisible by 8\n",
                input_length);
        free(input);
        return 1;
    }

    size_t count = input_length / sizeof(uint64_t);
    uint64_t *values = malloc(input_length);
    if (values == NULL) {
        fprintf(stderr, "out of memory for input values\n");
        free(input);
        return 1;
    }
    memcpy(values, input, input_length);
    free(input);
    input = NULL;

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
    for (size_t i = 0; i < count; ++i) {
        uint64_t raw = values[i];
        values[i] = (raw & 0xffULL)
                  | ((raw & 0xff00ULL) << 8)
                  | ((raw & 0xff0000ULL) << 16)
                  | ((raw & 0xff000000ULL) << 24)
                  | ((raw & 0xff00000000ULL) << 32)
                  | ((raw & 0xff0000000000ULL) << 40)
                  | ((raw & 0xff000000000000ULL) << 48)
                  | ((raw & 0xff00000000000000ULL) >> 56);
    }
#endif

    size_t output_capacity = uvvar_encoded_batch_length(values, count);
    uint8_t *output = malloc(output_capacity == 0 ? 1 : output_capacity);
    if (output == NULL) {
        fprintf(stderr, "out of memory for encoded output\n");
        free(input);
        return 1;
    }

    size_t written = 0;
    uvvar_status_t status = uvvar_encode_batch(values, count, output, output_capacity, &written);
    if (status != UVVAR_OK) {
        fprintf(stderr, "encode failed: %s\n", uvvar_status_name(status));
        free(output);
        free(input);
        return 1;
    }

    int result = write_file(output_path, output, written);
    if (result == 0) {
        printf("encoded %zu uint64 values to %zu bytes\n", count, written);
    }
    free(output);
    free(values);
    return result;
}

static int command_decode(const char *input_path, const char *output_path) {
    size_t stream_length = 0;
    uint8_t *stream = read_file(input_path, &stream_length);
    if (stream == NULL) {
        return 1;
    }

    /* Every canonical record is at least one byte, so this is a safe upper bound. */
    size_t capacity = stream_length;
    uint64_t *values = malloc(capacity == 0 ? 1 : capacity * sizeof(uint64_t));
    if (values == NULL) {
        fprintf(stderr, "out of memory for decoded values\n");
        free(stream);
        return 1;
    }

    uvvar_batch_report_t report;
    uvvar_status_t status = uvvar_decode_batch_values(stream, stream_length,
                                                       values, capacity, &report);
    if (status != UVVAR_OK) {
        fprintf(stderr,
                "decode failed: %s at record start %zu, detection offset %zu, accepted %zu\n",
                uvvar_status_name(status), report.first_bad_start,
                report.first_bad_offset, report.accepted);
        free(values);
        free(stream);
        return 1;
    }

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
    for (size_t i = 0; i < report.accepted; ++i) {
        uint64_t value = values[i];
        uint8_t *bytes = (uint8_t *)&values[i];
        bytes[0] = (uint8_t)value;
        bytes[1] = (uint8_t)(value >> 8);
        bytes[2] = (uint8_t)(value >> 16);
        bytes[3] = (uint8_t)(value >> 24);
        bytes[4] = (uint8_t)(value >> 32);
        bytes[5] = (uint8_t)(value >> 40);
        bytes[6] = (uint8_t)(value >> 48);
        bytes[7] = (uint8_t)(value >> 56);
    }
#endif

    int result = write_file(output_path, (const uint8_t *)values,
                            report.accepted * sizeof(uint64_t));
    if (result == 0) {
        printf("decoded %zu records from %zu bytes\n", report.accepted, stream_length);
    }
    free(values);
    free(stream);
    return result;
}

static void print_usage(const char *program) {
    fprintf(stderr,
            "usage:\n"
            "  %s encode <values.u64le> <stream.uv>\n"
            "  %s decode <stream.uv> <values.u64le>\n"
            "  %s help\n",
            program, program, program);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "encode") == 0) {
        if (argc != 4) {
            print_usage(argv[0]);
            return 2;
        }
        return command_encode(argv[2], argv[3]);
    }
    if (strcmp(argv[1], "decode") == 0) {
        if (argc != 4) {
            print_usage(argv[0]);
            return 2;
        }
        return command_decode(argv[2], argv[3]);
    }
    if (strcmp(argv[1], "help") == 0 || strcmp(argv[1], "--help") == 0 ||
        strcmp(argv[1], "-h") == 0) {
        print_usage(argv[0]);
        return 0;
    }
    fprintf(stderr, "unknown command: %s\n", argv[1]);
    print_usage(argv[0]);
    return 2;
}
