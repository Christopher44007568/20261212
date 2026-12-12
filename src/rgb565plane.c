#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define R565AP_VERSION 1
#define R565AP_LAYOUT_ROW_MSB 1
#define R565AP_POLARITY_TRANSPARENT_ONE 1
#define R565AP_POLARITY_OPAQUE_ONE 2

int r565ap_version(void) {
    return R565AP_VERSION;
}

static uint32_t row_alpha_bytes(uint32_t width) {
    return (width + 7u) / 8u;
}

int r565ap_pack_row(const uint8_t *rgba_row,
                    uint32_t width,
                    uint8_t *color_row,
                    uint8_t *alpha_row,
                    uint32_t alpha_row_bytes,
                    uint32_t alpha_threshold) {
    uint32_t row_bytes;
    uint32_t x;

    if (rgba_row == NULL || color_row == NULL || alpha_row == NULL ||
        width == 0u) {
        return -1;
    }

    row_bytes = row_alpha_bytes(width);
    if (alpha_row_bytes < row_bytes) {
        return -2;
    }

    /* Clearing the whole row also clears unused padding bits. */
    memset(alpha_row, 0, row_bytes);

    for (x = 0; x < width; ++x) {
        uint8_t r = rgba_row[4u * x];
        uint8_t g = rgba_row[4u * x + 1u];
        uint8_t b = rgba_row[4u * x + 2u];
        uint8_t a = rgba_row[4u * x + 3u];

        uint16_t red5 = (uint16_t)(r >> 3);
        uint16_t green6 = (uint16_t)(g >> 2);
        uint16_t blue5 = (uint16_t)(b >> 3);
        uint16_t word = (uint16_t)((red5 << 11) | (green6 << 5) | blue5);

        color_row[2u * x] = (uint8_t)(word & 0xffu);
        color_row[2u * x + 1u] = (uint8_t)(word >> 8);

        if ((uint32_t)a < alpha_threshold) {
            uint32_t byte_index = x >> 3;
            uint32_t bit_index = 7u - (x & 7u);
            alpha_row[byte_index] |= (uint8_t)(1u << bit_index);
        }
    }

    return 0;
}

int r565ap_restore_row(const uint8_t *color_row,
                      const uint8_t *alpha_row,
                      uint32_t width,
                      uint32_t alpha_row_bytes,
                      uint8_t *rgba_row,
                      int alpha_polarity) {
    uint32_t row_bytes;
    uint32_t x;

    if (color_row == NULL || alpha_row == NULL || rgba_row == NULL ||
        width == 0u) {
        return -1;
    }

    row_bytes = row_alpha_bytes(width);
    if (alpha_row_bytes < row_bytes) {
        return -2;
    }
    if (alpha_polarity != R565AP_POLARITY_TRANSPARENT_ONE &&
        alpha_polarity != R565AP_POLARITY_OPAQUE_ONE) {
        return -3;
    }

    for (x = 0; x < width; ++x) {
        uint16_t word = (uint16_t)(color_row[2u * x] |
                                    ((uint16_t)color_row[2u * x + 1u] << 8));
        uint8_t red5 = (uint8_t)((word >> 11) & 0x1fu);
        uint8_t green6 = (uint8_t)((word >> 5) & 0x3fu);
        uint8_t blue5 = (uint8_t)(word & 0x1fu);
        uint8_t red = (uint8_t)((red5 << 3) | (red5 >> 2));
        uint8_t green = (uint8_t)((green6 << 2) | (green6 >> 4));
        uint8_t blue = (uint8_t)((blue5 << 3) | (blue5 >> 2));
        unsigned alpha_bit =
            (unsigned)((alpha_row[x >> 3] >> (7u - (x & 7u))) & 1u);
        uint8_t alpha;

        if (alpha_polarity == R565AP_POLARITY_TRANSPARENT_ONE) {
            alpha = alpha_bit ? 0u : 255u;
        } else {
            alpha = alpha_bit ? 255u : 0u;
        }

        rgba_row[4u * x] = red;
        rgba_row[4u * x + 1u] = green;
        rgba_row[4u * x + 2u] = blue;
        rgba_row[4u * x + 3u] = alpha;
    }

    return 0;
}

int r565ap_pack_rgba(const uint8_t *rgba,
                     size_t pixel_count,
                     uint8_t *color,
                     size_t color_capacity,
                     uint8_t *alpha,
                     size_t alpha_capacity,
                     uint32_t width,
                     uint32_t height,
                     uint32_t alpha_threshold,
                     int alpha_layout) {
    uint32_t row_bytes;
    uint32_t y;
    size_t expected_pixels;
    size_t expected_color_bytes;
    size_t expected_alpha_bytes;

    if (rgba == NULL || color == NULL || alpha == NULL ||
        width == 0u || height == 0u || alpha_layout != R565AP_LAYOUT_ROW_MSB) {
        return -1;
    }

    expected_pixels = (size_t)width * (size_t)height;
    if (pixel_count != expected_pixels) {
        return -4;
    }

    row_bytes = row_alpha_bytes(width);
    expected_color_bytes = expected_pixels * 2u;
    expected_alpha_bytes = (size_t)height * (size_t)row_bytes;
    if (color_capacity < expected_color_bytes ||
        alpha_capacity < expected_alpha_bytes) {
        return -2;
    }

    for (y = 0; y < height; ++y) {
        const uint8_t *source_row = rgba + (size_t)y * width * 4u;
        uint8_t *color_row = color + (size_t)y * width * 2u;
        uint8_t *alpha_row = alpha + (size_t)y * row_bytes;
        int rc = r565ap_pack_row(source_row, width, color_row, alpha_row,
                                 row_bytes, alpha_threshold);
        if (rc != 0) {
            return rc;
        }
    }

    return 0;
}

int r565ap_restore_rgba(const uint8_t *color,
                        size_t color_length,
                        const uint8_t *alpha,
                        size_t alpha_length,
                        uint8_t *rgba,
                        size_t rgba_capacity,
                        uint32_t width,
                        uint32_t height,
                        int alpha_layout,
                        int alpha_polarity) {
    uint32_t row_bytes;
    uint32_t y;
    size_t expected_pixels;
    size_t expected_color_bytes;
    size_t expected_alpha_bytes;
    size_t expected_rgba_bytes;

    if (color == NULL || alpha == NULL || rgba == NULL ||
        width == 0u || height == 0u || alpha_layout != R565AP_LAYOUT_ROW_MSB) {
        return -1;
    }

    expected_pixels = (size_t)width * (size_t)height;
    row_bytes = row_alpha_bytes(width);
    expected_color_bytes = expected_pixels * 2u;
    expected_alpha_bytes = (size_t)height * (size_t)row_bytes;
    expected_rgba_bytes = expected_pixels * 4u;

    if (color_length < expected_color_bytes ||
        alpha_length < expected_alpha_bytes ||
        rgba_capacity < expected_rgba_bytes) {
        return -2;
    }

    for (y = 0; y < height; ++y) {
        const uint8_t *color_row = color + (size_t)y * width * 2u;
        const uint8_t *alpha_row = alpha + (size_t)y * row_bytes;
        uint8_t *rgba_row = rgba + (size_t)y * width * 4u;
        int rc = r565ap_restore_row(color_row, alpha_row, width, row_bytes,
                                    rgba_row, alpha_polarity);
        if (rc != 0) {
            return rc;
        }
    }

    return 0;
}
