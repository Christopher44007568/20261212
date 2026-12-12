#include "bc1guard/bc1guard.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace bc1guard;

namespace {

int g_checks = 0;
int g_failures = 0;

void check_true(bool condition, const char* expression, const char* file, int line) {
    ++g_checks;
    if (!condition) {
        ++g_failures;
        std::fprintf(stderr, "FAIL %s:%d: %s\n", file, line, expression);
    }
}

#define CHECK(condition) check_true(static_cast<bool>(condition), #condition, __FILE__, __LINE__)

uint16_t le16(const uint8_t* p) { return load_le16(p); }

uint8_t expand5_ref(uint32_t value) { return static_cast<uint8_t>((value * 33U) >> 2); }
uint8_t expand6_ref(uint32_t value) { return static_cast<uint8_t>((value * 65U) >> 4); }

void set_ref_rgba(uint8_t color[4], uint32_t r, uint32_t g, uint32_t b, uint32_t a) {
    color[0] = static_cast<uint8_t>(r);
    color[1] = static_cast<uint8_t>(g);
    color[2] = static_cast<uint8_t>(b);
    color[3] = static_cast<uint8_t>(a);
}

void reference_palette(uint16_t c0, uint16_t c1, uint8_t palette[4][4]) {
    const uint32_t r0 = expand5_ref((c0 >> 11) & 0x1fU);
    const uint32_t g0 = expand6_ref((c0 >> 5) & 0x3fU);
    const uint32_t b0 = expand5_ref(c0 & 0x1fU);
    const uint32_t r1 = expand5_ref((c1 >> 11) & 0x1fU);
    const uint32_t g1 = expand6_ref((c1 >> 5) & 0x3fU);
    const uint32_t b1 = expand5_ref(c1 & 0x1fU);

    set_ref_rgba(palette[0], r0, g0, b0, 255);
    set_ref_rgba(palette[1], r1, g1, b1, 255);
    if (c0 > c1) {
        set_ref_rgba(palette[2], (2 * r0 + r1) / 3, (2 * g0 + g1) / 3,
                     (2 * b0 + b1) / 3, 255);
        set_ref_rgba(palette[3], (r0 + 2 * r1) / 3, (g0 + 2 * g1) / 3,
                     (b0 + 2 * b1) / 3, 255);
    } else {
        set_ref_rgba(palette[2], (r0 + r1) / 2, (g0 + g1) / 2,
                     (b0 + b1) / 2, 255);
        set_ref_rgba(palette[3], 0, 0, 0, 0);
    }
}

void reference_block(const uint8_t block[8], uint8_t output[16][4]) {
    const uint16_t c0 = le16(block);
    const uint16_t c1 = le16(block + 2);
    const uint32_t r0 = expand5_ref((c0 >> 11) & 0x1fU);
    const uint32_t g0 = expand6_ref((c0 >> 5) & 0x3fU);
    const uint32_t b0 = expand5_ref(c0 & 0x1fU);
    const uint32_t r1 = expand5_ref((c1 >> 11) & 0x1fU);
    const uint32_t g1 = expand6_ref((c1 >> 5) & 0x3fU);
    const uint32_t b1 = expand5_ref(c1 & 0x1fU);

    uint8_t palette[4][4];
    set_ref_rgba(palette[0], r0, g0, b0, 255);
    set_ref_rgba(palette[1], r1, g1, b1, 255);
    if (c0 > c1) {
        set_ref_rgba(palette[2], (2 * r0 + r1) / 3, (2 * g0 + g1) / 3,
                     (2 * b0 + b1) / 3, 255);
        set_ref_rgba(palette[3], (r0 + 2 * r1) / 3, (g0 + 2 * g1) / 3,
                     (b0 + 2 * b1) / 3, 255);
    } else {
        set_ref_rgba(palette[2], (r0 + r1) / 2, (g0 + g1) / 2,
                     (b0 + b1) / 2, 255);
        set_ref_rgba(palette[3], 0, 0, 0, 0);
    }

    for (uint32_t row = 0; row < 4; ++row) {
        for (uint32_t x = 0; x < 4; ++x) {
            const uint8_t index = static_cast<uint8_t>((block[4 + row] >> (2 * x)) & 3U);
            std::memcpy(output[row * 4 + x], palette[index], 4);
        }
    }
}

void test_layouts() {
    Layout layout;
    StatusCode status = StatusCode::Ok;

    CHECK(make_layout(0, 0, layout, status));
    CHECK(status == StatusCode::Ok);
    CHECK(layout.empty);
    CHECK(layout.block_count == 0 && layout.input_bytes == 0);
    CHECK(layout.output_bytes == 0);

    CHECK(make_layout(0, 7, layout, status));
    CHECK(layout.empty && layout.output_bytes == 0);
    CHECK(make_layout(7, 0, layout, status));
    CHECK(layout.empty && layout.output_bytes == 0);

    struct Shape { uint32_t w, h, cols, rows, blocks; uint64_t input, output; };
    const Shape shapes[] = {
        {1, 1, 1, 1, 1, 8, 4},
        {2, 3, 1, 1, 1, 8, 24},
        {3, 2, 1, 1, 1, 8, 24},
        {4, 4, 1, 1, 1, 8, 64},
        {5, 1, 2, 1, 2, 16, 20},
        {1, 5, 1, 2, 2, 16, 20},
        {5, 5, 2, 2, 4, 32, 100},
        {6, 7, 2, 2, 4, 32, 168},
        {7, 6, 2, 2, 4, 32, 168},
        {8, 8, 2, 2, 4, 32, 256},
        {9, 9, 3, 3, 9, 72, 324},
        {13, 7, 4, 2, 8, 64, 364},
        {17, 13, 5, 4, 20, 160, 884},
        {31, 17, 8, 5, 40, 320, 2108},
    };

    for (const Shape& shape : shapes) {
        CHECK(make_layout(shape.w, shape.h, layout, status));
        CHECK(status == StatusCode::Ok);
        CHECK(!layout.empty);
        CHECK(layout.block_columns == shape.cols);
        CHECK(layout.block_rows == shape.rows);
        CHECK(layout.block_count == shape.blocks);
        CHECK(layout.input_bytes == shape.input);
        CHECK(layout.output_bytes == shape.output);
    }

    CHECK(!make_layout(UINT32_MAX, UINT32_MAX, layout, status));
    CHECK(status == StatusCode::UnsupportedBlockCount ||
          status == StatusCode::Overflow);
}

void test_palette_contract() {
    Palette white_to_black = make_palette(0xffff, 0x0000);
    CHECK(!white_to_black.transparent_mode);
    CHECK(white_to_black.rgba[0][0] == 255 && white_to_black.rgba[0][1] == 255 &&
          white_to_black.rgba[0][2] == 255 && white_to_black.rgba[0][3] == 255);
    CHECK(white_to_black.rgba[1][0] == 0 && white_to_black.rgba[1][1] == 0 &&
          white_to_black.rgba[1][2] == 0 && white_to_black.rgba[1][3] == 255);
    CHECK(white_to_black.rgba[2][0] == 170);
    CHECK(white_to_black.rgba[2][1] == 170);
    CHECK(white_to_black.rgba[2][2] == 170);
    CHECK(white_to_black.rgba[3][0] == 85);
    CHECK(white_to_black.rgba[3][3] == 255);

    Palette black_to_white = make_palette(0x0000, 0xffff);
    CHECK(black_to_white.transparent_mode);
    CHECK(black_to_white.rgba[2][0] == 127);
    CHECK(black_to_white.rgba[2][3] == 255);
    CHECK(black_to_white.rgba[3][0] == 0 && black_to_white.rgba[3][1] == 0 &&
          black_to_white.rgba[3][2] == 0 && black_to_white.rgba[3][3] == 0);

    Palette equal_black = make_palette(0x0000, 0x0000);
    CHECK(equal_black.transparent_mode);
    CHECK(equal_black.rgba[3][3] == 0);
    CHECK(equal_black.rgba[2][0] == 0 && equal_black.rgba[2][1] == 0 &&
          equal_black.rgba[2][2] == 0);

    Palette red = make_palette(0xf800, 0x0000);
    CHECK(red.rgba[0][0] == 255 && red.rgba[0][1] == 0 && red.rgba[0][2] == 0);
    Palette green = make_palette(0x07e0, 0x0000);
    CHECK(green.rgba[0][0] == 0 && green.rgba[0][1] == 255 &&
          green.rgba[0][2] == 0);
    Palette blue = make_palette(0x001f, 0x0000);
    CHECK(blue.rgba[0][0] == 0 && blue.rgba[0][1] == 0 &&
          blue.rgba[0][2] == 255);

    const uint16_t extremes[] = {0x0000, 0x0001, 0x7fff, 0x8000, 0x8410,
                                 0xf7ff, 0xf800, 0xfffe, 0xffff};
    for (uint16_t c0 : extremes) {
        for (uint16_t c1 : extremes) {
            Palette actual = make_palette(c0, c1);
            uint8_t expected[4][4];
            reference_palette(c0, c1, expected);
            CHECK(std::memcmp(actual.rgba, expected, sizeof(expected)) == 0);
        }
    }
}

void test_exhaustive_index_masks() {
    const uint16_t endpoint_pairs[][2] = {
        {0xffff, 0x0000}, {0x0000, 0xffff}, {0x1234, 0x4321},
        {0x8410, 0x7bde}, {0x0000, 0x0000}};

    std::vector<uint8_t> input(8);
    std::vector<uint8_t> actual(64);
    uint8_t expected[16][4];

    for (const auto& pair : endpoint_pairs) {
        input[0] = static_cast<uint8_t>(pair[0]);
        input[1] = static_cast<uint8_t>(pair[0] >> 8);
        input[2] = static_cast<uint8_t>(pair[1]);
        input[3] = static_cast<uint8_t>(pair[1] >> 8);

        for (uint32_t mask = 0; mask < 65536; ++mask) {
            input[4] = static_cast<uint8_t>(mask & 0xffU);
            input[5] = static_cast<uint8_t>((mask >> 8) & 0xffU);
            input[6] = static_cast<uint8_t>((mask >> 16) & 0xffU);
            input[7] = static_cast<uint8_t>((mask >> 24) & 0xffU);

            // The BC1 index field is four bytes; place one independent mask in
            // each row so every 2-bit position is exercised.
            input[4] = static_cast<uint8_t>(mask & 0xffU);
            input[5] = static_cast<uint8_t>((mask >> 8) & 0xffU);
            input[6] = static_cast<uint8_t>((mask >> 16) & 0xffU);
            input[7] = static_cast<uint8_t>((mask >> 24) & 0xffU);
            reference_block(input.data(), expected);

            StatusCode status = decode_rgba(input.data(), input.size(), 4, 4,
                                            actual.data(), actual.size());
            CHECK(status == StatusCode::Ok);
            CHECK(std::memcmp(actual.data(), expected, sizeof(expected)) == 0);
        }
    }
}

void put_block(std::vector<uint8_t>& data, uint32_t block_id, uint32_t cols,
               uint16_t c0, uint16_t c1, uint8_t index_byte) {
    const size_t offset = static_cast<size_t>(block_id) * 8;
    if (data.size() < offset + 8) data.resize(offset + 8, 0);
    data[offset + 0] = static_cast<uint8_t>(c0);
    data[offset + 1] = static_cast<uint8_t>(c0 >> 8);
    data[offset + 2] = static_cast<uint8_t>(c1);
    data[offset + 3] = static_cast<uint8_t>(c1 >> 8);
    for (uint32_t row = 0; row < 4; ++row) data[offset + 4 + row] = index_byte;
    (void)cols;
}

void test_edge_grid_identity_and_writes() {
    constexpr uint32_t width = 5;
    constexpr uint32_t height = 5;
    std::vector<uint8_t> input;
    put_block(input, 0, 2, 0xf800, 0x0000, 0x00);  // red, index 0
    put_block(input, 1, 2, 0x07e0, 0x0000, 0x00);  // green, right top
    put_block(input, 2, 2, 0x001f, 0x0000, 0x00);  // blue, left bottom
    put_block(input, 3, 2, 0xffff, 0x0000, 0x00);  // white, corner

    AuditReport report = decode_audit(input.data(), input.size(), width, height);
    CHECK(report.status == StatusCode::Ok);
    CHECK(report.layout.block_columns == 2);
    CHECK(report.layout.block_rows == 2);
    CHECK(report.layout.block_count == 4);
    CHECK(report.rgba.size() == width * height * 4);
    CHECK(report.block_ids.size() == width * height);
    CHECK(report.transparency.size() == width * height);
    CHECK(report.blocks.size() == 4);
    CHECK(report.tails.size() == 3);

    auto pixel = [&](uint32_t x, uint32_t y) -> const uint8_t* {
        return report.rgba.data() + (static_cast<size_t>(y) * width + x) * 4;
    };
    CHECK(pixel(0, 0)[0] == 255 && pixel(0, 0)[1] == 0 && pixel(0, 0)[2] == 0);
    CHECK(pixel(3, 3)[0] == 255);
    CHECK(pixel(4, 0)[1] == 255 && pixel(4, 0)[0] == 0);
    CHECK(pixel(4, 3)[1] == 255);
    CHECK(pixel(0, 4)[2] == 255 && pixel(0, 4)[0] == 0);
    CHECK(pixel(3, 4)[2] == 255);
    CHECK(pixel(4, 4)[0] == 255 && pixel(4, 4)[1] == 255 &&
          pixel(4, 4)[2] == 255);

    for (uint32_t y = 0; y < 4; ++y) {
        for (uint32_t x = 0; x < 4; ++x) {
            CHECK(report.block_ids[y * width + x] == 0);
        }
        CHECK(report.block_ids[y * width + 4] == 1);
    }
    for (uint32_t x = 0; x < 4; ++x) {
        CHECK(report.block_ids[4 * width + x] == 2);
    }
    CHECK(report.block_ids[4 * width + 4] == 3);

    const BlockWrite& corner = report.blocks[3];
    CHECK(corner.block_x == 1 && corner.block_y == 1);
    CHECK(corner.source_offset == 24);
    CHECK(corner.valid_width == 1 && corner.valid_height == 1);
    CHECK(corner.written_pixels == 1);
    CHECK(corner.rows.size() == 1);
    CHECK(corner.rows[0].y == 4);
    CHECK(corner.rows[0].x_begin == 4 && corner.rows[0].x_end == 5);
    CHECK(corner.rows[0].output_offset == (4 * width + 4) * 4);
    CHECK(corner.rows[0].byte_count == 4);

    const TailState* corner_tail = nullptr;
    const TailState* right_tail = nullptr;
    const TailState* bottom_tail = nullptr;
    for (const TailState& tail : report.tails) {
        if (tail.block_id == 1) right_tail = &tail;
        if (tail.block_id == 2) bottom_tail = &tail;
        if (tail.block_id == 3) corner_tail = &tail;
    }
    CHECK(right_tail != nullptr && right_tail->right_edge);
    CHECK(right_tail->valid_width == 1 && right_tail->valid_height == 4);
    CHECK(right_tail->missing_columns == 3 && right_tail->missing_rows == 0);
    CHECK(right_tail->outside_padded_pixels == 12);
    CHECK(bottom_tail != nullptr && bottom_tail->bottom_edge);
    CHECK(bottom_tail->valid_width == 4 && bottom_tail->valid_height == 1);
    CHECK(bottom_tail->missing_columns == 0 && bottom_tail->missing_rows == 3);
    CHECK(corner_tail != nullptr && corner_tail->right_edge &&
          corner_tail->bottom_edge);
    CHECK(corner_tail->outside_padded_pixels == 15);

    CHECK(report.write_extent.x1 == 5 && report.write_extent.y1 == 5);
    CHECK(report.write_extent.byte_count == 100);

    std::vector<uint8_t> fast(report.rgba.size());
    StatusCode status = decode_rgba(input.data(), input.size(), width, height,
                                    fast.data(), fast.size());
    CHECK(status == StatusCode::Ok);
    CHECK(std::memcmp(fast.data(), report.rgba.data(), fast.size()) == 0);
}

void test_all_transparent_and_duplicate_selectors() {
    std::vector<uint8_t> input(8, 0);
    input[0] = 0x00;
    input[1] = 0x00;  // c0 == c1, transparent mode
    input[2] = 0x00;
    input[3] = 0x00;
    for (int row = 0; row < 4; ++row) input[4 + row] = 0xff;  // all index 3

    AuditReport report = decode_audit(input.data(), input.size(), 3, 3);
    CHECK(report.status == StatusCode::Ok);
    uint64_t transparent_count = 0;
    for (uint8_t classification : report.transparency) {
        transparent_count += classification;
    }
    CHECK(transparent_count == 9);
    for (size_t i = 0; i < report.rgba.size(); i += 4) {
        CHECK(report.rgba[i] == 0 && report.rgba[i + 1] == 0 &&
              report.rgba[i + 2] == 0 && report.rgba[i + 3] == 0);
    }
    for (uint8_t classification : report.transparency) CHECK(classification == 1);
    CHECK(report.tails.size() == 1);
    CHECK(report.tails[0].valid_width == 3 && report.tails[0].valid_height == 3);
    CHECK(report.tails[0].missing_columns == 1 &&
          report.tails[0].missing_rows == 1);

    // A bright c1 must not replace selector 3 with a neighboring opaque color.
    std::vector<uint8_t> bright_transparent(8);
    bright_transparent[0] = 0x00;
    bright_transparent[1] = 0x00;
    bright_transparent[2] = 0xff;
    bright_transparent[3] = 0xff;  // c1 = 0xffff
    for (int row = 0; row < 4; ++row) bright_transparent[4 + row] = 0xff;
    std::vector<uint8_t> output(64);
    CHECK(decode_rgba(bright_transparent.data(), bright_transparent.size(), 4, 4,
                      output.data(), output.size()) == StatusCode::Ok);
    for (size_t pixel = 0; pixel < 16; ++pixel) {
        CHECK(output[pixel * 4 + 3] == 0);
        CHECK(output[pixel * 4 + 0] == 0);
        CHECK(output[pixel * 4 + 1] == 0);
        CHECK(output[pixel * 4 + 2] == 0);
    }

    const uint8_t constant_masks[4] = {0x00, 0x55, 0xaa, 0xff};
    const uint8_t expected_index[4] = {0, 1, 2, 3};
    for (size_t case_index = 0; case_index < 4; ++case_index) {
        std::vector<uint8_t> block(8);
        block[0] = 0x00;
        block[1] = 0xf8;  // c0 = 0xf800 red
        block[2] = 0x00;
        block[3] = 0x00;
        for (int row = 0; row < 4; ++row) block[4 + row] = constant_masks[case_index];
        std::vector<uint8_t> pixels(64);
        CHECK(decode_rgba(block.data(), block.size(), 4, 4, pixels.data(),
                          pixels.size()) == StatusCode::Ok);
        for (uint32_t pixel = 0; pixel < 16; ++pixel) {
            const uint8_t* color = pixels.data() + pixel * 4;
            if (expected_index[case_index] == 0) {
                CHECK(color[0] == 255 && color[1] == 0 && color[2] == 0);
            } else if (expected_index[case_index] == 1) {
                // c1 is black; palette 1 is black opaque.
                CHECK(color[0] == 0 && color[3] == 255);
            } else if (expected_index[case_index] == 2) {
                CHECK(color[0] == 170 && color[3] == 255);
            } else {
                CHECK(color[0] == 85 && color[3] == 255);
            }
        }
    }
}

void test_validation_and_reuse() {
    std::vector<uint8_t> one_block(8, 0);
    std::vector<uint8_t> output(4);

    CHECK(decode_rgba(nullptr, 8, 1, 1, output.data(), output.size()) ==
          StatusCode::NullInput);
    CHECK(decode_rgba(one_block.data(), 7, 1, 1, output.data(), output.size()) ==
          StatusCode::InputTooShort);
    CHECK(decode_rgba(one_block.data(), 8, 1, 1, output.data(), 3) ==
          StatusCode::OutputTooSmall);

    AuditReport truncated = decode_audit(one_block.data(), 7, 1, 1);
    CHECK(truncated.status == StatusCode::InputTooShort);
    AuditReport trailing = decode_audit(one_block.data(), 9, 1, 1);
    CHECK(trailing.status == StatusCode::InputTooLong);

    AuditOptions allow_trailing;
    allow_trailing.exact_input_length = false;
    AuditReport trailing_ok =
        decode_audit(one_block.data(), 9, 1, 1, allow_trailing);
    CHECK(trailing_ok.status == StatusCode::Ok);

    // Reuse one exact-size output buffer across distinct frames.  Every valid
    // pixel is overwritten from the current frame's local palette.
    std::vector<uint8_t> frame_a;
    put_block(frame_a, 0, 2, 0xf800, 0x0000, 0x00);
    put_block(frame_a, 1, 2, 0x07e0, 0x0000, 0x00);
    put_block(frame_a, 2, 2, 0x001f, 0x0000, 0x00);
    put_block(frame_a, 3, 2, 0xffff, 0x0000, 0x00);
    std::vector<uint8_t> reused(100, 0xcd);
    CHECK(decode_rgba(frame_a.data(), frame_a.size(), 5, 5, reused.data(),
                      reused.size()) == StatusCode::Ok);
    const uint8_t* corner_a = reused.data() + (4 * 5 + 4) * 4;
    CHECK(corner_a[0] == 255 && corner_a[1] == 255 && corner_a[2] == 255);

    std::vector<uint8_t> frame_b(8, 0xff);
    frame_b[0] = 0x00;
    frame_b[1] = 0x00;
    frame_b[2] = 0x00;
    frame_b[3] = 0x00;
    std::vector<uint8_t> small_reused(36, 0xcd);
    CHECK(decode_rgba(frame_b.data(), frame_b.size(), 3, 3, small_reused.data(),
                      small_reused.size()) == StatusCode::Ok);
    for (size_t i = 0; i < 36; i += 4) {
        CHECK(small_reused[i] == 0 && small_reused[i + 3] == 0);
    }

    CHECK(decode_rgba(frame_a.data(), frame_a.size(), 5, 5, reused.data(),
                      reused.size()) == StatusCode::Ok);
    AuditReport audit_a = decode_audit(frame_a.data(), frame_a.size(), 5, 5);
    CHECK(std::memcmp(reused.data(), audit_a.rgba.data(), 100) == 0);
}

void test_randomized_fast_audit_parity() {
    uint64_t state = 0x123456789abcdef0ULL;
    auto random_u32 = [&]() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return static_cast<uint32_t>(state);
    };

    for (uint32_t case_index = 0; case_index < 256; ++case_index) {
        const uint32_t width = 1 + random_u32() % 23;
        const uint32_t height = 1 + random_u32() % 23;
        Layout layout;
        StatusCode status = StatusCode::Ok;
        CHECK(make_layout(width, height, layout, status));

        std::vector<uint8_t> input(static_cast<size_t>(layout.input_bytes));
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = static_cast<uint8_t>(random_u32() >> 24);
        }

        std::vector<uint8_t> fast(layout.output_bytes);
        status = decode_rgba(input.data(), input.size(), width, height,
                             fast.data(), fast.size());
        CHECK(status == StatusCode::Ok);

        AuditReport audit = decode_audit(input.data(), input.size(), width, height);
        CHECK(audit.status == StatusCode::Ok);
        CHECK(fast.size() == audit.rgba.size());
        CHECK(std::memcmp(fast.data(), audit.rgba.data(), fast.size()) == 0);
        CHECK(audit.block_ids.size() == layout.pixel_count);
        CHECK(audit.transparency.size() == layout.pixel_count);
        CHECK(audit.blocks.size() == layout.block_count);

        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < width; ++x) {
                const uint32_t expected_id =
                    (y / 4) * layout.block_columns + x / 4;
                CHECK(audit.block_ids[y * width + x] == expected_id);
                const uint8_t alpha =
                    audit.rgba[(static_cast<size_t>(y) * width + x) * 4 + 3];
                CHECK(audit.transparency[y * width + x] == (alpha == 0 ? 1 : 0));
            }
        }
    }
}

}  // namespace

int main() {
    test_layouts();
    test_palette_contract();
    test_exhaustive_index_masks();
    test_edge_grid_identity_and_writes();
    test_all_transparent_and_duplicate_selectors();
    test_validation_and_reuse();
    test_randomized_fast_audit_parity();

    std::printf("bc1guard tests: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
