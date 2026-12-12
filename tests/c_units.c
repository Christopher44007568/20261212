#include <stdint.h>
#include <stdio.h>
#include <string.h>

int r565ap_pack_row(const uint8_t *rgba_row, uint32_t width,
                    uint8_t *color_row, uint8_t *alpha_row,
                    uint32_t alpha_row_bytes, uint32_t alpha_threshold);
int r565ap_restore_row(const uint8_t *color_row, const uint8_t *alpha_row,
                       uint32_t width, uint32_t alpha_row_bytes,
                       uint8_t *rgba_row, int alpha_polarity);
int r565ap_pack_rgba(const uint8_t *rgba, size_t pixel_count,
                     uint8_t *color, size_t color_capacity,
                     uint8_t *alpha, size_t alpha_capacity,
                     uint32_t width, uint32_t height,
                     uint32_t alpha_threshold, int alpha_layout);
int r565ap_restore_rgba(const uint8_t *color, size_t color_length,
                        const uint8_t *alpha, size_t alpha_length,
                        uint8_t *rgba, size_t rgba_capacity,
                        uint32_t width, uint32_t height,
                        int alpha_layout, int alpha_polarity);

static int failures = 0;

static void check_int(const char *name, int actual, int expected) {
    if (actual != expected) {
        printf("FAIL %s: actual=%d expected=%d\n", name, actual, expected);
        ++failures;
    }
}

static void check_bytes(const char *name, const uint8_t *actual,
                       const uint8_t *expected, size_t length) {
    if (memcmp(actual, expected, length) != 0) {
        size_t i;
        printf("FAIL %s: bytes\n", name);
        for (i = 0; i < length; ++i) {
            printf("  [%zu] actual=%02x expected=%02x\n", i, actual[i], expected[i]);
        }
        ++failures;
    }
}

static void test_known_colors_and_alpha_3x1(void) {
    /* Three columns make the final alpha byte contain five padding bits. */
    const uint8_t rgba[12] = {
        255, 0,   0,   255,
        0,   255, 0,   255,
        0,   0,   255, 0
    };
    uint8_t color[6] = {0};
    uint8_t alpha[1] = {0x5a};
    uint8_t restored[12] = {0};
    const uint8_t expected_color[6] = {0x00, 0xf8, 0xe0, 0x07, 0x1f, 0x00};
    const uint8_t expected_alpha[1] = {0x20}; /* x=2 is bit 5 in MSB-first row */
    const uint8_t expected_rgba[12] = {
        255, 0,   0,   255,
        0,   255, 0,   255,
        0,   0,   255, 0
    };

    check_int("pack 3x1", r565ap_pack_row(rgba, 3, color, alpha, 1, 128), 0);
    check_bytes("color 3x1", color, expected_color, sizeof(color));
    check_bytes("alpha 3x1 padding cleared", alpha, expected_alpha, sizeof(alpha));
    check_int("restore 3x1",
              r565ap_restore_row(color, alpha, 3, 1, restored, 1), 0);
    check_bytes("restored 3x1", restored, expected_rgba, sizeof(restored));
}

static void test_2x2_frame_isolation_layout(void) {
    const uint8_t rgba[16] = {
        255, 255, 255, 255,
        0,   0,   0,   255,
        255, 0,   0,   0,
        0,   0,   255, 0
    };
    uint8_t color[8] = {0};
    uint8_t alpha[2] = {0, 0};
    uint8_t restored[16] = {0};
    const uint8_t expected_alpha[2] = {0x00, 0xc0};

    check_int("pack 2x2",
              r565ap_pack_rgba(rgba, 4, color, sizeof(color),
                               alpha, sizeof(alpha), 2, 2, 128, 1), 0);
    check_bytes("alpha rows independent", alpha, expected_alpha, sizeof(alpha));
    check_int("restore 2x2",
              r565ap_restore_rgba(color, sizeof(color), alpha, sizeof(alpha),
                                  restored, sizeof(restored), 2, 2, 1, 1), 0);
    check_int("white restored", restored[0] == 255 && restored[1] == 255 &&
              restored[2] == 255 && restored[3] == 255, 1);
    check_int("black opaque restored", restored[4] == 0 && restored[5] == 0 &&
              restored[6] == 0 && restored[7] == 255, 1);
    check_int("transparent red restored", restored[8] == 255 &&
              restored[9] == 0 && restored[10] == 0 && restored[11] == 0, 1);
    check_int("transparent blue restored", restored[12] == 0 &&
              restored[13] == 0 && restored[14] == 255 && restored[15] == 0, 1);
}

static void test_capacity_and_polarity(void) {
    uint8_t rgba[4] = {10, 20, 30, 255};
    uint8_t color[2] = {0};
    uint8_t alpha[1] = {0};
    uint8_t out[4] = {0};

    check_int("small alpha capacity rejected",
              r565ap_pack_row(rgba, 1, color, alpha, 0, 128), -2);
    check_int("bad polarity rejected",
              r565ap_restore_row(color, alpha, 1, 1, out, 9), -3);
    check_int("short color rejected",
              r565ap_restore_rgba(color, 1, alpha, 1, out, 4, 1, 1, 1, 1), -2);
}

int main(void) {
    test_known_colors_and_alpha_3x1();
    test_2x2_frame_isolation_layout();
    test_capacity_and_polarity();
    if (failures == 0) {
        printf("c_units: all checks passed\n");
        return 0;
    }
    printf("c_units: %d failure(s)\n", failures);
    return 1;
}
