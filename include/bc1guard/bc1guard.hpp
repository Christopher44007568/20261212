#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace bc1guard {

inline constexpr uint32_t kBlockBytes = 8;
inline constexpr uint32_t kBlockWidth = 4;
inline constexpr uint32_t kBlockHeight = 4;
inline constexpr uint32_t kPixelsPerBlock = 16;
inline constexpr uint32_t kBytesPerPixel = 4;

enum class StatusCode : int {
    Ok = 0,
    InvalidDimensions = 10,
    Overflow = 11,
    NullInput = 12,
    InputTooShort = 13,
    InputTooLong = 14,
    OutputTooSmall = 15,
    UnsupportedBlockCount = 16
};

const char* status_name(StatusCode status) noexcept;
const char* status_message(StatusCode status) noexcept;

struct Layout {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t block_columns = 0;
    uint32_t block_rows = 0;
    uint32_t block_count = 0;
    uint64_t input_bytes = 0;
    uint64_t pixel_count = 0;
    uint64_t output_bytes = 0;
    bool empty = true;
};

// Computes the true BC1 block grid.  The block stride is ceil(width / 4),
// never floor(width / 4), so a right-edge block cannot alias the next row.
bool make_layout(uint32_t width, uint32_t height, Layout& layout,
                 StatusCode& status) noexcept;

struct Palette {
    uint8_t rgba[4][kBytesPerPixel]{};
    uint16_t endpoint0 = 0;
    uint16_t endpoint1 = 0;
    bool transparent_mode = false;
};

Palette make_palette(uint16_t endpoint0, uint16_t endpoint1) noexcept;
uint16_t load_le16(const uint8_t* bytes) noexcept;

// Fast color-only decoder.  The caller owns output and must provide at least
// layout.output_bytes.  This function performs no heap allocation and keeps
// all palette state local to one block.
StatusCode decode_rgba(const uint8_t* input, size_t input_size,
                       uint32_t width, uint32_t height,
                       uint8_t* output, size_t output_capacity) noexcept;

struct RowWrite {
    uint32_t y = 0;
    uint32_t x_begin = 0;
    uint32_t x_end = 0;
    uint64_t output_offset = 0;
    uint32_t byte_count = 0;
};

struct BlockWrite {
    uint32_t block_id = 0;
    uint32_t block_x = 0;
    uint32_t block_y = 0;
    uint32_t destination_x = 0;
    uint32_t destination_y = 0;
    uint32_t valid_width = 0;
    uint32_t valid_height = 0;
    uint32_t written_pixels = 0;
    uint64_t output_byte_count = 0;
    uint64_t source_offset = 0;
    uint16_t endpoint0 = 0;
    uint16_t endpoint1 = 0;
    bool transparent_mode = false;
    uint8_t palette_rgba[4][kBytesPerPixel]{};
    std::vector<RowWrite> rows;
};

struct TailState {
    uint32_t block_id = 0;
    uint32_t block_x = 0;
    uint32_t block_y = 0;
    uint32_t valid_width = 0;
    uint32_t valid_height = 0;
    uint32_t missing_columns = 0;
    uint32_t missing_rows = 0;
    uint32_t written_pixels = 0;
    uint32_t outside_padded_pixels = 0;
    bool right_edge = false;
    bool bottom_edge = false;
};

struct WriteExtent {
    uint32_t x0 = 0;
    uint32_t y0 = 0;
    uint32_t x1 = 0;
    uint32_t y1 = 0;
    uint64_t pixel_count = 0;
    uint64_t byte_count = 0;
};

struct AuditOptions {
    bool exact_input_length = true;
    bool emit_transparency = true;
    bool emit_block_ids = true;
    bool emit_block_records = true;
};

struct AuditReport {
    StatusCode status = StatusCode::Ok;
    std::string message;
    Layout layout;
    WriteExtent write_extent;
    uint64_t consumed_input_bytes = 0;
    std::vector<uint8_t> rgba;
    std::vector<uint8_t> transparency;
    std::vector<uint32_t> block_ids;
    std::vector<BlockWrite> blocks;
    std::vector<TailState> tails;
};

// Complete diagnostic decode.  Unlike decode_rgba, this scalar audit path
// records every requested identity and write fact while using the same BC1
// palette and clipping rules.
AuditReport decode_audit(const uint8_t* input, size_t input_size,
                         uint32_t width, uint32_t height,
                         const AuditOptions& options = AuditOptions{});

// Independent direct per-pixel interpreter used by benchmarks and tests.
// It deliberately reconstructs each block and palette for every pixel.
StatusCode decode_elementwise_reference(const uint8_t* input, size_t input_size,
                                        uint32_t width, uint32_t height,
                                        uint8_t* output,
                                        size_t output_capacity) noexcept;

}  // namespace bc1guard
