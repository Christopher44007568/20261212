#include "dlc.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static void check_encode_vector(const char *source, const char *expected_ascii) {
    uint8_t ascii[512];
    uint32_t codepoints[512];
    size_t ascii_length = 999;
    size_t codepoint_count = 999;
    dlc_label_info_t info;
    size_t source_length = strlen(source);

    int rc = dlc_encode_label((const uint8_t *)source, source_length,
                              7, 3, 11, DLC_POLICY_IDENTITY,
                              ascii, sizeof(ascii), &ascii_length,
                              codepoints, sizeof(codepoints) / sizeof(codepoints[0]),
                              &codepoint_count, &info);
    assert(rc == DLC_OK);
    assert(info.status == DLC_RECORD_VALID);
    assert(info.error_code == DLC_OK);
    assert(info.label_index == 7);
    assert(info.item_index == 3);
    assert(info.codepoint_start == 11);
    assert(info.roundtrip_verified == 1);
    assert(info.canonical_ascii == 1);
    assert(ascii_length == strlen(expected_ascii));
    assert(memcmp(ascii, expected_ascii, ascii_length) == 0);
}

static void check_decode_vector(const char *ace, const char *expected_utf8) {
    uint32_t codepoints[512];
    uint8_t restored[512];
    uint8_t canonical[512];
    size_t count = 0;
    size_t restored_length = 0;
    size_t canonical_length = 0;
    dlc_label_info_t info;

    int rc = dlc_decode_label((const uint8_t *)ace, strlen(ace),
                              0, 0, 0, DLC_POLICY_IDENTITY,
                              codepoints, sizeof(codepoints) / sizeof(codepoints[0]),
                              &count, restored, sizeof(restored),
                              &restored_length, canonical, sizeof(canonical),
                              &canonical_length, &info);
    assert(rc == DLC_OK);
    assert(info.status == DLC_RECORD_VALID);
    assert(info.roundtrip_verified == 1);
    assert(restored_length == strlen(expected_utf8));
    assert(memcmp(restored, expected_utf8, restored_length) == 0);
    assert(canonical_length == strlen(ace));
    assert(memcmp(canonical, ace, canonical_length) == 0);
}

typedef struct scan_collector {
    int calls;
    int valid;
    uint32_t label_indices[32];
    uint32_t starts[32];
    uint32_t ends[32];
    uint16_t statuses[32];
} scan_collector_t;

static int collect_callback(void *user_data,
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
    scan_collector_t *collector = (scan_collector_t *)user_data;
    (void)source;
    (void)source_len;
    (void)ascii_text;
    (void)ascii_len;
    (void)codepoints;
    (void)codepoint_count;
    (void)restored_utf8;
    (void)restored_len;
    (void)canonical_ascii;
    (void)canonical_len;

    if (collector->calls < 32) {
        collector->label_indices[collector->calls] = info->label_index;
        collector->starts[collector->calls] = info->source_start_byte;
        collector->ends[collector->calls] = info->source_end_byte;
        collector->statuses[collector->calls] = info->status;
    }
    ++collector->calls;
    if (info->status == DLC_RECORD_VALID) ++collector->valid;
    return 0;
}

static void test_known_vectors(void) {
    check_encode_vector("中国", "xn--fiqs8s");
    check_encode_vector("Aé", "xn--A-bga");
    check_encode_vector("ABC", "ABC");
    check_encode_vector("fäß", "xn--f-qfao");
    check_encode_vector("😀", "xn--e28h");
    check_encode_vector("München", "xn--Mnchen-3ya");
    check_encode_vector("Bücher", "xn--Bcher-kva");
    check_encode_vector("例え", "xn--r8jz45g");
    check_encode_vector("a中国b", "xn--ab-qy2c206a");
    check_encode_vector("éééééééééééééééééééé",
                        "xn--9caaaaaaaaaaaaaaaaaaaa");

    check_decode_vector("xn--fiqs8s", "中国");
    check_decode_vector("xn--A-bga", "Aé");
    check_decode_vector("xn--f-qfao", "fäß");
    check_decode_vector("xn--e28h", "😀");
    check_decode_vector("xn--Mnchen-3ya", "München");
    check_decode_vector("xn--r8jz45g", "例え");
}

static void test_error_positions(void) {
    uint8_t ascii[256];
    uint32_t codepoints[256];
    size_t ascii_length;
    size_t count;
    dlc_label_info_t info;

    int rc = dlc_encode_label((const uint8_t *)"\xff\xfe", 2, 0, 0, 0,
                              DLC_POLICY_IDENTITY, ascii, sizeof(ascii),
                              &ascii_length, codepoints, 256, &count, &info);
    assert(rc == DLC_E_UTF8);
    assert(info.status == DLC_RECORD_INVALID);
    assert(info.illegal_byte_offset == 0);
    assert(count == 0);

    rc = dlc_encode_label((const uint8_t *)"caf\xc3", 4, 0, 0, 0,
                           DLC_POLICY_IDENTITY, ascii, sizeof(ascii),
                           &ascii_length, codepoints, 256, &count, &info);
    assert(rc == DLC_E_UTF8);
    assert(info.illegal_byte_offset == 3);
    assert(count == 3);
    assert(codepoints[0] == 'c' && codepoints[2] == 'f');

    rc = dlc_decode_label((const uint8_t *)"xn--!", 5, 0, 0, 0,
                         DLC_POLICY_IDENTITY, codepoints, 256, &count,
                         ascii, sizeof(ascii), &ascii_length,
                         ascii, sizeof(ascii), &ascii_length, &info);
    assert(rc == DLC_E_PUNYCODE);
    assert(info.illegal_byte_offset == 4);

    rc = dlc_decode_label((const uint8_t *)"XN--FIQS8S", 10, 0, 0, 0,
                         DLC_POLICY_IDENTITY, codepoints, 256, &count,
                         ascii, sizeof(ascii), &ascii_length,
                         ascii, sizeof(ascii), &ascii_length, &info);
    assert(rc == DLC_E_INVALID_CHARACTER);
    assert(info.ace_prefix_case_error == 1);
    assert(info.illegal_byte_offset == 0);

    rc = dlc_encode_label((const uint8_t *)"", 0, 0, 0, 0,
                          DLC_POLICY_IDENTITY, ascii, sizeof(ascii),
                          &ascii_length, codepoints, 256, &count, &info);
    assert(rc == DLC_E_EMPTY_LABEL);
    assert(info.empty_input == 1);

    char long64[65];
    memset(long64, 'a', 64);
    long64[64] = '\0';
    rc = dlc_encode_label((const uint8_t *)long64, 64, 0, 0, 0,
                          DLC_POLICY_DNS, ascii, sizeof(ascii),
                          &ascii_length, codepoints, 256, &count, &info);
    assert(rc == DLC_E_TOO_LONG);
    char long63[64];
    memset(long63, 'b', 63);
    long63[63] = '\0';
    rc = dlc_encode_label((const uint8_t *)long63, 63, 0, 0, 0,
                          DLC_POLICY_DNS, ascii, sizeof(ascii),
                          &ascii_length, codepoints, 256, &count, &info);
    assert(rc == DLC_OK);
    assert(info.status == DLC_RECORD_VALID);
    assert(info.dns_valid == 1);
}

static void test_boundary_scanning(void) {
    scan_collector_t collector;
    dlc_batch_summary_t summary;
    const char domain_input[] = "a.b..c.";
    const char line_input[] = "a\n\nb\n";
    const char empty_input[] = "";

    memset(&collector, 0, sizeof(collector));
    memset(&summary, 0, sizeof(summary));
    int rc = dlc_scan_domains_lines((const uint8_t *)domain_input,
                                     strlen(domain_input), DLC_MODE_ENCODE,
                                     DLC_POLICY_IDENTITY, collect_callback,
                                     &collector, &summary);
    assert(rc == 0);
    assert(collector.calls == 5);
    assert(summary.labels == 5);
    assert(summary.empty_labels == 2);
    assert(summary.invalid_labels == 2);
    assert(collector.label_indices[0] == 0);
    assert(collector.starts[0] == 0 && collector.ends[0] == 1);
    assert(collector.label_indices[1] == 1);
    assert(collector.starts[1] == 2 && collector.ends[1] == 3);
    assert(collector.starts[2] == 4 && collector.ends[2] == 4);
    assert(collector.label_indices[2] == 2);
    assert(collector.starts[3] == 5 && collector.ends[3] == 6);
    assert(collector.label_indices[3] == 3);
    assert(collector.starts[4] == 7 && collector.ends[4] == 7);
    assert(collector.label_indices[4] == 4);

    memset(&collector, 0, sizeof(collector));
    memset(&summary, 0, sizeof(summary));
    rc = dlc_scan_labels_lines((const uint8_t *)line_input, strlen(line_input),
                                DLC_MODE_ENCODE, DLC_POLICY_IDENTITY,
                                collect_callback, &collector, &summary);
    assert(rc == 0);
    assert(collector.calls == 3);
    assert(summary.labels == 3);
    assert(summary.empty_labels == 1);
    assert(collector.starts[1] == 2 && collector.ends[1] == 2);

    memset(&collector, 0, sizeof(collector));
    memset(&summary, 0, sizeof(summary));
    rc = dlc_scan_labels_lines((const uint8_t *)empty_input, 0,
                                DLC_MODE_ENCODE, DLC_POLICY_IDENTITY,
                                collect_callback, &collector, &summary);
    assert(rc == 0);
    assert(collector.calls == 0);
    assert(summary.labels == 0);
    assert(summary.input_bytes == 0);
}

static void test_repeated_calls_are_independent(void) {
    const char *input = "中国\nAé\n";
    scan_collector_t first;
    scan_collector_t second;
    dlc_batch_summary_t summary_a;
    dlc_batch_summary_t summary_b;

    memset(&first, 0, sizeof(first));
    memset(&second, 0, sizeof(second));
    assert(dlc_scan_labels_lines((const uint8_t *)input, strlen(input),
                                 DLC_MODE_ENCODE, DLC_POLICY_IDENTITY,
                                 collect_callback, &first, &summary_a) == 0);
    assert(dlc_scan_labels_lines((const uint8_t *)input, strlen(input),
                                 DLC_MODE_ENCODE, DLC_POLICY_IDENTITY,
                                 collect_callback, &second, &summary_b) == 0);
    assert(first.calls == second.calls);
    assert(first.valid == second.valid);
    assert(first.starts[0] == second.starts[0]);
    assert(first.ends[1] == second.ends[1]);
}

int main(void) {
    test_known_vectors();
    test_error_positions();
    test_boundary_scanning();
    test_repeated_calls_are_independent();
    printf("dlc C unit tests passed: vectors, errors, ranges, empty state, "
           "boundaries and repeated calls\n");
    return 0;
}
