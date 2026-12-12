#include "bc1guard/bc1guard.hpp"

#include <algorithm>
#include <cstring>
#include <new>

#if defined(__SSSE3__)
#include <immintrin.h>
#endif

namespace bc1guard {

const char* status_name(StatusCode status) noexcept {
    switch (status) {
        case StatusCode::Ok: return "ok";
        case StatusCode::InvalidDimensions: return "invalid_dimensions";
        case StatusCode::Overflow: return "overflow";
        case StatusCode::NullInput: return "null_input";
        case StatusCode::InputTooShort: return "input_too_short";
        case StatusCode::InputTooLong: return "input_too_long";
        case StatusCode::OutputTooSmall: return "output_too_small";
        case StatusCode::UnsupportedBlockCount: return "unsupported_block_count";
    }
    return "unknown";
}

const char* status_message(StatusCode status) noexcept {
    switch (status) {
        case StatusCode::Ok: return "decoded successfully";
        case StatusCode::InvalidDimensions: return "width and height must be valid";
        case StatusCode::Overflow: return "image size exceeds supported address range";
        case StatusCode::NullInput: return "compressed input pointer is null";
        case StatusCode::InputTooShort: return "BC1 input ends before the required block grid";
        case StatusCode::InputTooLong: return "BC1 input contains trailing bytes";
        case StatusCode::OutputTooSmall: return "RGBA output buffer is too small";
        case StatusCode::UnsupportedBlockCount: return "block identity map exceeds uint32 range";
    }
    return "unknown error";
}

bool make_layout(uint32_t width, uint32_t height, Layout& layout,
                 StatusCode& status) noexcept {
    layout = Layout{};
    layout.width = width;
    layout.height = height;

    if (width == 0 || height == 0) {
        layout.empty = true;
        layout.block_columns = 0;
        layout.block_rows = 0;
        layout.block_count = 0;
        layout.input_bytes = 0;
        layout.pixel_count = 0;
        layout.output_bytes = 0;
        status = StatusCode::Ok;
        return true;
    }

    layout.empty = false;
    layout.block_columns = (width - 1) / kBlockWidth + 1;
    layout.block_rows = (height - 1) / kBlockHeight + 1;

    const uint64_t block_columns = layout.block_columns;
    const uint64_t block_rows = layout.block_rows;
    const uint64_t block_count = block_columns * block_rows;
    const uint64_t pixel_count = static_cast<uint64_t>(width) * height;

    if (block_count > static_cast<uint64_t>(UINT32_MAX)) {
        status = StatusCode::UnsupportedBlockCount;
        return false;
    }
    if (pixel_count > UINT64_MAX / kBytesPerPixel) {
        status = StatusCode::Overflow;
        return false;
    }

    layout.block_count = static_cast<uint32_t>(block_count);
    layout.input_bytes = block_count * kBlockBytes;
    layout.pixel_count = pixel_count;
    layout.output_bytes = pixel_count * kBytesPerPixel;
    status = StatusCode::Ok;
    return true;
}

uint16_t load_le16(const uint8_t* bytes) noexcept {
    return static_cast<uint16_t>(bytes[0]) |
           static_cast<uint16_t>(static_cast<uint16_t>(bytes[1]) << 8);
}

static constexpr uint8_t expand_5bit(uint32_t value) noexcept {
    return static_cast<uint8_t>((value << 3) | (value >> 2));
}

static constexpr uint8_t expand_6bit(uint32_t value) noexcept {
    return static_cast<uint8_t>((value << 2) | (value >> 4));
}

static void set_rgba(uint8_t color[4], uint32_t red, uint32_t green,
                     uint32_t blue, uint32_t alpha) noexcept {
    color[0] = static_cast<uint8_t>(red);
    color[1] = static_cast<uint8_t>(green);
    color[2] = static_cast<uint8_t>(blue);
    color[3] = static_cast<uint8_t>(alpha);
}

Palette make_palette(uint16_t endpoint0, uint16_t endpoint1) noexcept {
    Palette palette;
    palette.endpoint0 = endpoint0;
    palette.endpoint1 = endpoint1;

    const uint32_t r0 = expand_5bit((endpoint0 >> 11) & 0x1fU);
    const uint32_t g0 = expand_6bit((endpoint0 >> 5) & 0x3fU);
    const uint32_t b0 = expand_5bit(endpoint0 & 0x1fU);
    const uint32_t r1 = expand_5bit((endpoint1 >> 11) & 0x1fU);
    const uint32_t g1 = expand_6bit((endpoint1 >> 5) & 0x3fU);
    const uint32_t b1 = expand_5bit(endpoint1 & 0x1fU);

    set_rgba(palette.rgba[0], r0, g0, b0, 255);
    set_rgba(palette.rgba[1], r1, g1, b1, 255);

    // BC1 selects the one-bit-alpha palette when c0 <= c1 in unsigned
    // RGB565 order.  Equality also uses the transparent selector.
    palette.transparent_mode = endpoint0 <= endpoint1;
    if (!palette.transparent_mode) {
        set_rgba(palette.rgba[2], (2 * r0 + r1) / 3, (2 * g0 + g1) / 3,
                 (2 * b0 + b1) / 3, 255);
        set_rgba(palette.rgba[3], (r0 + 2 * r1) / 3, (g0 + 2 * g1) / 3,
                 (b0 + 2 * b1) / 3, 255);
    } else {
        set_rgba(palette.rgba[2], (r0 + r1) / 2, (g0 + g1) / 2,
                 (b0 + b1) / 2, 255);
        set_rgba(palette.rgba[3], 0, 0, 0, 0);
    }
    return palette;
}

static uint32_t pack_rgba(const uint8_t color[4]) noexcept {
    return static_cast<uint32_t>(color[0]) |
           (static_cast<uint32_t>(color[1]) << 8) |
           (static_cast<uint32_t>(color[2]) << 16) |
           (static_cast<uint32_t>(color[3]) << 24);
}

static uint8_t index_from_row_byte(uint8_t row_byte, uint32_t x_in_block) noexcept {
    return static_cast<uint8_t>((row_byte >> (2 * x_in_block)) & 0x03U);
}

static void write_pixel(uint8_t* destination, const uint8_t color[4]) noexcept {
    std::memcpy(destination, color, kBytesPerPixel);
}

#if defined(__SSSE3__)
struct RowShuffleTable {
    alignas(16) uint8_t masks[256][16]{};
    bool initialized = false;

    void initialize() noexcept {
        if (initialized) return;
        for (uint32_t row_byte = 0; row_byte < 256; ++row_byte) {
            for (uint32_t x = 0; x < kBlockWidth; ++x) {
                const uint32_t index = (row_byte >> (2 * x)) & 0x03U;
                for (uint32_t channel = 0; channel < kBytesPerPixel; ++channel) {
                    masks[row_byte][x * 4 + channel] =
                        static_cast<uint8_t>(index * 4 + channel);
                }
            }
        }
        initialized = true;
    }
};

static RowShuffleTable& row_shuffle_table() noexcept {
    static RowShuffleTable table;
    table.initialize();
    return table;
}
#endif

StatusCode decode_rgba(const uint8_t* input, size_t input_size,
                       uint32_t width, uint32_t height,
                       uint8_t* output, size_t output_capacity) noexcept {
    Layout layout;
    StatusCode status = StatusCode::Ok;
    if (!make_layout(width, height, layout, status)) return status;

    if (layout.empty) return StatusCode::Ok;
    if (input == nullptr) return StatusCode::NullInput;
    if (output == nullptr) return StatusCode::NullInput;
    if (input_size < static_cast<size_t>(layout.input_bytes)) {
        return StatusCode::InputTooShort;
    }
    if (output_capacity < static_cast<size_t>(layout.output_bytes)) {
        return StatusCode::OutputTooSmall;
    }

    for (uint32_t block_y = 0; block_y < layout.block_rows; ++block_y) {
        for (uint32_t block_x = 0; block_x < layout.block_columns; ++block_x) {
            const uint32_t block_id = block_y * layout.block_columns + block_x;
            const size_t source_offset = static_cast<size_t>(block_id) * kBlockBytes;
            const uint8_t* block = input + source_offset;

            const Palette palette = make_palette(load_le16(block),
                                                load_le16(block + 2));
            const uint32_t origin_x = block_x * kBlockWidth;
            const uint32_t origin_y = block_y * kBlockHeight;
            const uint32_t valid_width = std::min(kBlockWidth, width - origin_x);
            const uint32_t valid_height = std::min(kBlockHeight, height - origin_y);

            if (valid_width == kBlockWidth && valid_height == kBlockHeight) {
#if defined(__SSSE3__)
                const uint32_t packed_palette[4] = {
                    pack_rgba(palette.rgba[0]), pack_rgba(palette.rgba[1]),
                    pack_rgba(palette.rgba[2]), pack_rgba(palette.rgba[3])};
                const __m128i palette_vector =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_palette));
                RowShuffleTable& table = row_shuffle_table();

                for (uint32_t row_in_block = 0; row_in_block < kBlockHeight;
                     ++row_in_block) {
                    const uint8_t row_byte = block[4 + row_in_block];
                    const uint32_t y = origin_y + row_in_block;
                    uint8_t* row_destination =
                        output + (static_cast<uint64_t>(y) * width + origin_x) *
                                     kBytesPerPixel;
                    const __m128i mask = _mm_load_si128(
                        reinterpret_cast<const __m128i*>(table.masks[row_byte]));
                    const __m128i pixels = _mm_shuffle_epi8(palette_vector, mask);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(row_destination),
                                     pixels);
                }
#else
                for (uint32_t row_in_block = 0; row_in_block < kBlockHeight;
                     ++row_in_block) {
                    const uint8_t row_byte = block[4 + row_in_block];
                    const uint32_t y = origin_y + row_in_block;
                    for (uint32_t x_in_block = 0; x_in_block < kBlockWidth;
                         ++x_in_block) {
                        const uint32_t x = origin_x + x_in_block;
                        const uint8_t index =
                            index_from_row_byte(row_byte, x_in_block);
                        uint8_t* destination =
                            output +
                            (static_cast<uint64_t>(y) * width + x) * kBytesPerPixel;
                        write_pixel(destination, palette.rgba[index]);
                    }
                }
#endif
            } else {
                for (uint32_t row_in_block = 0; row_in_block < valid_height;
                     ++row_in_block) {
                    const uint8_t row_byte = block[4 + row_in_block];
                    const uint32_t y = origin_y + row_in_block;
                    for (uint32_t x_in_block = 0; x_in_block < valid_width;
                         ++x_in_block) {
                        const uint32_t x = origin_x + x_in_block;
                        const uint8_t index =
                            index_from_row_byte(row_byte, x_in_block);
                        uint8_t* destination =
                            output +
                            (static_cast<uint64_t>(y) * width + x) * kBytesPerPixel;
                        write_pixel(destination, palette.rgba[index]);
                    }
                }
            }
        }
    }
    return StatusCode::Ok;
}

AuditReport decode_audit(const uint8_t* input, size_t input_size,
                         uint32_t width, uint32_t height,
                         const AuditOptions& options) {
    AuditReport report;
    Layout layout;
    StatusCode status = StatusCode::Ok;
    if (!make_layout(width, height, layout, status)) {
        report.status = status;
        report.message = status_message(status);
        return report;
    }
    report.layout = layout;

    if (layout.empty) {
        report.status = StatusCode::Ok;
        report.message = "empty image";
        report.write_extent = WriteExtent{0, 0, width, height, 0, 0};
        return report;
    }
    if (input == nullptr) {
        report.status = StatusCode::NullInput;
        report.message = status_message(report.status);
        return report;
    }
    if (input_size < static_cast<size_t>(layout.input_bytes)) {
        report.status = StatusCode::InputTooShort;
        report.message = status_message(report.status);
        return report;
    }
    if (options.exact_input_length &&
        input_size != static_cast<size_t>(layout.input_bytes)) {
        report.status = StatusCode::InputTooLong;
        report.message = status_message(report.status);
        return report;
    }

    try {
        report.rgba.resize(static_cast<size_t>(layout.output_bytes));
        if (options.emit_transparency) {
            report.transparency.resize(static_cast<size_t>(layout.pixel_count), 0);
        }
        if (options.emit_block_ids) {
            report.block_ids.resize(static_cast<size_t>(layout.pixel_count), 0);
        }
        if (options.emit_block_records) {
            report.blocks.reserve(layout.block_count);
            report.tails.reserve(layout.block_columns + layout.block_rows);
        }
    } catch (const std::bad_alloc&) {
        report.status = StatusCode::Overflow;
        report.message = "failed to allocate diagnostic output";
        return report;
    }

    for (uint32_t block_y = 0; block_y < layout.block_rows; ++block_y) {
        for (uint32_t block_x = 0; block_x < layout.block_columns; ++block_x) {
            const uint32_t block_id = block_y * layout.block_columns + block_x;
            const size_t source_offset = static_cast<size_t>(block_id) * kBlockBytes;
            const uint8_t* block = input + source_offset;
            const Palette palette = make_palette(load_le16(block),
                                                load_le16(block + 2));

            const uint32_t origin_x = block_x * kBlockWidth;
            const uint32_t origin_y = block_y * kBlockHeight;
            const uint32_t valid_width = std::min(kBlockWidth, width - origin_x);
            const uint32_t valid_height = std::min(kBlockHeight, height - origin_y);

            BlockWrite record;
            record.block_id = block_id;
            record.block_x = block_x;
            record.block_y = block_y;
            record.destination_x = origin_x;
            record.destination_y = origin_y;
            record.valid_width = valid_width;
            record.valid_height = valid_height;
            record.source_offset = source_offset;
            record.endpoint0 = palette.endpoint0;
            record.endpoint1 = palette.endpoint1;
            record.transparent_mode = palette.transparent_mode;
            std::memcpy(record.palette_rgba, palette.rgba, sizeof(palette.rgba));
            if (options.emit_block_records) {
                record.rows.reserve(valid_height);
            }

            for (uint32_t row_in_block = 0; row_in_block < valid_height;
                 ++row_in_block) {
                const uint8_t row_byte = block[4 + row_in_block];
                const uint32_t y = origin_y + row_in_block;

                RowWrite row_write;
                row_write.y = y;
                row_write.x_begin = origin_x;
                row_write.x_end = origin_x + valid_width;
                row_write.output_offset =
                    (static_cast<uint64_t>(y) * width + origin_x) *
                    kBytesPerPixel;
                row_write.byte_count = valid_width * kBytesPerPixel;
                if (options.emit_block_records) {
                    record.rows.push_back(row_write);
                }

                for (uint32_t x_in_block = 0; x_in_block < valid_width;
                     ++x_in_block) {
                    const uint32_t x = origin_x + x_in_block;
                    const uint8_t index =
                        index_from_row_byte(row_byte, x_in_block);
                    const uint64_t pixel_index =
                        static_cast<uint64_t>(y) * width + x;
                    uint8_t* destination =
                        report.rgba.data() + pixel_index * kBytesPerPixel;
                    write_pixel(destination, palette.rgba[index]);

                    if (options.emit_transparency) {
                        report.transparency[static_cast<size_t>(pixel_index)] =
                            palette.rgba[index][3] == 0 ? 1U : 0U;
                    }
                    if (options.emit_block_ids) {
                        report.block_ids[static_cast<size_t>(pixel_index)] = block_id;
                    }
                    ++record.written_pixels;
                }
                record.output_byte_count += row_write.byte_count;
            }

            if (options.emit_block_records) {
                report.blocks.push_back(std::move(record));

                if (valid_width < kBlockWidth || valid_height < kBlockHeight) {
                    TailState tail;
                    tail.block_id = block_id;
                    tail.block_x = block_x;
                    tail.block_y = block_y;
                    tail.valid_width = valid_width;
                    tail.valid_height = valid_height;
                    tail.missing_columns = kBlockWidth - valid_width;
                    tail.missing_rows = kBlockHeight - valid_height;
                    tail.written_pixels = valid_width * valid_height;
                    tail.outside_padded_pixels =
                        kPixelsPerBlock - valid_width * valid_height;
                    tail.right_edge = valid_width < kBlockWidth;
                    tail.bottom_edge = valid_height < kBlockHeight;
                    report.tails.push_back(tail);
                }
            }
            report.consumed_input_bytes += kBlockBytes;
        }
    }

    report.write_extent = WriteExtent{0, 0, width, height, layout.pixel_count,
                                      layout.output_bytes};
    report.status = StatusCode::Ok;
    report.message = "decoded successfully";
    return report;
}

StatusCode decode_elementwise_reference(const uint8_t* input, size_t input_size,
                                       uint32_t width, uint32_t height,
                                       uint8_t* output,
                                       size_t output_capacity) noexcept {
    Layout layout;
    StatusCode status = StatusCode::Ok;
    if (!make_layout(width, height, layout, status)) return status;
    if (layout.empty) return StatusCode::Ok;
    if (input == nullptr || output == nullptr) return StatusCode::NullInput;
    if (input_size < static_cast<size_t>(layout.input_bytes)) {
        return StatusCode::InputTooShort;
    }
    if (output_capacity < static_cast<size_t>(layout.output_bytes)) {
        return StatusCode::OutputTooSmall;
    }

    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const uint32_t block_x = x / kBlockWidth;
            const uint32_t block_y = y / kBlockHeight;
            const uint32_t block_id = block_y * layout.block_columns + block_x;
            const size_t source_offset =
                static_cast<size_t>(block_id) * kBlockBytes;
            const uint8_t* block = input + source_offset;

            const Palette palette = make_palette(load_le16(block),
                                                load_le16(block + 2));
            const uint8_t row_byte = block[4 + (y % kBlockHeight)];
            const uint8_t index =
                index_from_row_byte(row_byte, x % kBlockWidth);
            uint8_t* destination =
                output + (static_cast<uint64_t>(y) * width + x) * kBytesPerPixel;
            write_pixel(destination, palette.rgba[index]);
        }
    }
    return StatusCode::Ok;
}

}  // namespace bc1guard
