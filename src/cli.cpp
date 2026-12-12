#include "bc1guard/bc1guard.hpp"
#include "bench_bc1.hpp"

#include <cctype>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using bc1guard::AuditOptions;
using bc1guard::AuditReport;
using bc1guard::StatusCode;

namespace {

void print_usage(std::ostream& out) {
    out <<
        "bc1guard - exact BC1 tail-block decoder and audit tool\n\n"
        "Usage:\n"
        "  bc1guard decode --width W --height H --input FILE --output FILE\n"
        "                  [--class-output FILE] [--block-id-output FILE]\n"
        "                  [--audit-output FILE]\n"
        "  bc1guard sequence --input SEQ.bc1seq --outdir DIR\n"
        "  bc1guard bench [--width 4097] [--height 4097] [--repeats 7]\n"
        "                 [--json REPORT.json]\n"
        "  bc1guard memory-probe [--width 4097] [--height 4097]\n"
        "                       [--json REPORT.json]\n"
        "  bc1guard help\n";
}

std::string json_escape(const std::string& value) {
    std::string result;
    result.reserve(value.size() + 16);
    for (char ch : value) {
        const unsigned char uc = static_cast<unsigned char>(ch);
        switch (ch) {
            case '"': result += "\\\""; break;
            case '\\': result += "\\\\"; break;
            case '\b': result += "\\b"; break;
            case '\f': result += "\\f"; break;
            case '\n': result += "\\n"; break;
            case '\r': result += "\\r"; break;
            case '\t': result += "\\t"; break;
            default:
                if (uc < 0x20) {
                    char buffer[7];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x", uc);
                    result += buffer;
                } else {
                    result.push_back(ch);
                }
        }
    }
    return result;
}

bool read_file(const std::string& path, std::vector<uint8_t>& data) {
    std::ifstream input(path, std::ios::binary);
    if (!input) return false;
    input.seekg(0, std::ios::end);
    const std::streamoff length = input.tellg();
    if (length < 0) return false;
    input.seekg(0, std::ios::beg);
    data.resize(static_cast<size_t>(length));
    if (length > 0 && !input.read(reinterpret_cast<char*>(data.data()), length)) {
        return false;
    }
    return true;
}

bool write_file(const std::string& path, const std::vector<uint8_t>& data) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) return false;
    if (!data.empty()) {
        output.write(reinterpret_cast<const char*>(data.data()),
                     static_cast<std::streamsize>(data.size()));
    }
    return static_cast<bool>(output);
}

bool write_bytes(const std::string& path, const uint8_t* data, size_t size) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) return false;
    if (size > 0) {
        output.write(reinterpret_cast<const char*>(data),
                     static_cast<std::streamsize>(size));
    }
    return static_cast<bool>(output);
}

void write_u32_le(std::ofstream& output, uint32_t value) {
    uint8_t bytes[4] = {
        static_cast<uint8_t>(value & 0xffU),
        static_cast<uint8_t>((value >> 8) & 0xffU),
        static_cast<uint8_t>((value >> 16) & 0xffU),
        static_cast<uint8_t>((value >> 24) & 0xffU)};
    output.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
}

uint32_t parse_u32_option(const std::string& value, bool& ok) {
    try {
        size_t consumed = 0;
        unsigned long long parsed = std::stoull(value, &consumed, 10);
        if (consumed != value.size() || parsed > UINT32_MAX) {
            ok = false;
            return 0;
        }
        ok = true;
        return static_cast<uint32_t>(parsed);
    } catch (...) {
        ok = false;
        return 0;
    }
}

struct Options {
    std::vector<std::string> positional;
    std::vector<std::pair<std::string, std::string>> values;
};

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 0; i < argc; ++i) {
        std::string argument = argv[i];
        if (argument.rfind("--", 0) == 0) {
            const auto equals = argument.find('=');
            if (equals != std::string::npos) {
                options.values.emplace_back(argument.substr(2, equals - 2),
                                            argument.substr(equals + 1));
            } else if (i + 1 < argc) {
                options.values.emplace_back(argument.substr(2), argv[++i]);
            } else {
                options.values.emplace_back(argument.substr(2), "");
            }
        } else {
            options.positional.push_back(argument);
        }
    }
    return options;
}

std::string option_value(const Options& options, const std::string& name,
                         const std::string& fallback = "") {
    for (const auto& [key, value] : options.values) {
        if (key == name) return value;
    }
    return fallback;
}

std::string hex_u16(uint16_t value) {
    std::ostringstream out;
    out << "0x" << std::hex << std::setw(4) << std::setfill('0')
        << static_cast<unsigned>(value);
    return out.str();
}

std::string palette_json(const uint8_t palette[4][4]) {
    std::ostringstream out;
    out << '[';
    for (uint32_t color = 0; color < 4; ++color) {
        if (color) out << ',';
        out << '[' << static_cast<unsigned>(palette[color][0]) << ','
            << static_cast<unsigned>(palette[color][1]) << ','
            << static_cast<unsigned>(palette[color][2]) << ','
            << static_cast<unsigned>(palette[color][3]) << ']';
    }
    out << ']';
    return out.str();
}

std::string audit_json(const AuditReport& report, const std::string& input_path,
                       const std::string& output_path,
                       const std::string& class_path,
                       const std::string& block_id_path) {
    uint64_t transparent_pixels = 0;
    for (uint8_t value : report.transparency) {
        transparent_pixels += value;
    }

    std::ostringstream json;
    json << "{\n"
         << "  \"schema\": \"bc1guard-audit/v1\",\n"
         << "  \"status\": \"" << bc1guard::status_name(report.status) << "\",\n"
         << "  \"message\": \"" << json_escape(report.message) << "\",\n"
         << "  \"input\": \"" << json_escape(input_path) << "\",\n"
         << "  \"output_rgba\": \"" << json_escape(output_path) << "\",\n"
         << "  \"output_transparency\": \"" << json_escape(class_path) << "\",\n"
         << "  \"output_block_ids\": \"" << json_escape(block_id_path) << "\",\n"
         << "  \"color_order\": \"RGBA8\",\n"
         << "  \"transparency_values\": {\"opaque\": 0, \"transparent\": 1},\n"
         << "  \"block_id_encoding\": \"uint32_little_endian\",\n"
         << "  \"width\": " << report.layout.width << ",\n"
         << "  \"height\": " << report.layout.height << ",\n"
         << "  \"empty\": " << (report.layout.empty ? "true" : "false") << ",\n"
         << "  \"block_columns\": " << report.layout.block_columns << ",\n"
         << "  \"block_rows\": " << report.layout.block_rows << ",\n"
         << "  \"block_count\": " << report.layout.block_count << ",\n"
         << "  \"expected_input_bytes\": " << report.layout.input_bytes << ",\n"
         << "  \"consumed_input_bytes\": " << report.consumed_input_bytes << ",\n"
         << "  \"output_bytes\": " << report.layout.output_bytes << ",\n"
         << "  \"transparent_pixel_count\": " << transparent_pixels << ",\n"
         << "  \"actual_write_extent\": {\n"
         << "    \"x0\": " << report.write_extent.x0 << ",\n"
         << "    \"y0\": " << report.write_extent.y0 << ",\n"
         << "    \"x1\": " << report.write_extent.x1 << ",\n"
         << "    \"y1\": " << report.write_extent.y1 << ",\n"
         << "    \"pixel_count\": " << report.write_extent.pixel_count << ",\n"
         << "    \"byte_count\": " << report.write_extent.byte_count << "\n"
         << "  },\n"
         << "  \"blocks\": [";

    for (size_t i = 0; i < report.blocks.size(); ++i) {
        const auto& block = report.blocks[i];
        json << (i == 0 ? "\n" : ",\n")
             << "    {\n"
             << "      \"block_id\": " << block.block_id << ",\n"
             << "      \"block_x\": " << block.block_x << ",\n"
             << "      \"block_y\": " << block.block_y << ",\n"
             << "      \"source_offset\": " << block.source_offset << ",\n"
             << "      \"endpoint0\": \"" << hex_u16(block.endpoint0) << "\",\n"
             << "      \"endpoint1\": \"" << hex_u16(block.endpoint1) << "\",\n"
             << "      \"transparent_mode\": "
             << (block.transparent_mode ? "true" : "false") << ",\n"
             << "      \"palette_rgba\": " << palette_json(block.palette_rgba)
             << ",\n"
             << "      \"write\": {\n"
             << "        \"destination_x\": " << block.destination_x << ",\n"
             << "        \"destination_y\": " << block.destination_y << ",\n"
             << "        \"valid_width\": " << block.valid_width << ",\n"
             << "        \"valid_height\": " << block.valid_height << ",\n"
             << "        \"written_pixels\": " << block.written_pixels << ",\n"
             << "        \"output_byte_count\": " << block.output_byte_count
             << ",\n"
             << "        \"rows\": [";
        for (size_t r = 0; r < block.rows.size(); ++r) {
            const auto& row = block.rows[r];
            json << (r == 0 ? "" : ",")
                 << "{\"y\": " << row.y
                 << ", \"x_begin\": " << row.x_begin
                 << ", \"x_end\": " << row.x_end
                 << ", \"output_offset\": " << row.output_offset
                 << ", \"byte_count\": " << row.byte_count << '}';
        }
        json << "]\n      }\n    }";
    }
    if (!report.blocks.empty()) json << "\n  ],\n";
    else json << "],\n";

    json << "  \"tail_blocks\": [";
    for (size_t i = 0; i < report.tails.size(); ++i) {
        const auto& tail = report.tails[i];
        json << (i == 0 ? "\n" : ",\n")
             << "    {\n"
             << "      \"block_id\": " << tail.block_id << ",\n"
             << "      \"block_x\": " << tail.block_x << ",\n"
             << "      \"block_y\": " << tail.block_y << ",\n"
             << "      \"valid_width\": " << tail.valid_width << ",\n"
             << "      \"valid_height\": " << tail.valid_height << ",\n"
             << "      \"missing_columns\": " << tail.missing_columns << ",\n"
             << "      \"missing_rows\": " << tail.missing_rows << ",\n"
             << "      \"written_pixels\": " << tail.written_pixels << ",\n"
             << "      \"outside_padded_pixels\": "
             << tail.outside_padded_pixels << ",\n"
             << "      \"right_edge\": " << (tail.right_edge ? "true" : "false")
             << ",\n"
             << "      \"bottom_edge\": " << (tail.bottom_edge ? "true" : "false")
             << "\n    }";
    }
    if (!report.tails.empty()) json << "\n  ]\n";
    else json << "]\n";

    json << "}\n";
    return json.str();
}

int command_decode(int argc, char** argv) {
    const Options options = parse_options(argc, argv);
    bool width_ok = false;
    bool height_ok = false;
    const uint32_t width = parse_u32_option(option_value(options, "width"), width_ok);
    const uint32_t height =
        parse_u32_option(option_value(options, "height"), height_ok);
    const std::string input_path = option_value(options, "input");
    const std::string output_path = option_value(options, "output");
    const std::string class_path = option_value(options, "class-output");
    const std::string block_id_path = option_value(options, "block-id-output");
    const std::string audit_path = option_value(options, "audit-output");

    if (!width_ok || !height_ok || input_path.empty() || output_path.empty()) {
        std::cerr << "error: --width, --height, --input and --output are required\n";
        print_usage(std::cerr);
        return 2;
    }

    std::vector<uint8_t> input;
    if (!read_file(input_path, input)) {
        std::cerr << "error: cannot read input " << input_path << '\n';
        return 2;
    }

    const bool audit_requested =
        !audit_path.empty() || !class_path.empty() || !block_id_path.empty();

    if (!audit_requested) {
        bc1guard::Layout layout;
        StatusCode status = StatusCode::Ok;
        if (!bc1guard::make_layout(width, height, layout, status)) {
            std::cerr << "error: " << bc1guard::status_message(status) << '\n';
            return 2;
        }
        std::vector<uint8_t> output(static_cast<size_t>(layout.output_bytes));
        status = bc1guard::decode_rgba(input.data(), input.size(), width, height,
                                       output.data(), output.size());
        if (status != StatusCode::Ok) {
            std::cerr << "error: " << bc1guard::status_message(status) << '\n';
            return 1;
        }
        if (!write_file(output_path, output)) {
            std::cerr << "error: cannot write output " << output_path << '\n';
            return 2;
        }
        std::cout << "{\"status\":\"ok\",\"width\":" << width
                  << ",\"height\":" << height
                  << ",\"output_bytes\":" << layout.output_bytes << "}\n";
        return 0;
    }

    AuditOptions audit_options;
    AuditReport report = bc1guard::decode_audit(
        input.data(), input.size(), width, height, audit_options);
    if (report.status != StatusCode::Ok) {
        std::cerr << "{\"status\":\""
                  << bc1guard::status_name(report.status)
                  << "\",\"message\":\"" << json_escape(report.message)
                  << "\"}\n";
        return 1;
    }

    if (!write_file(output_path, report.rgba)) {
        std::cerr << "error: cannot write output " << output_path << '\n';
        return 2;
    }
    if (!class_path.empty() && !write_file(class_path, report.transparency)) {
        std::cerr << "error: cannot write transparency map " << class_path << '\n';
        return 2;
    }
    if (!block_id_path.empty()) {
        std::ofstream block_output(block_id_path, std::ios::binary | std::ios::trunc);
        if (!block_output) {
            std::cerr << "error: cannot write block identity map "
                      << block_id_path << '\n';
            return 2;
        }
        for (uint32_t block_id : report.block_ids) write_u32_le(block_output, block_id);
        if (!block_output) return 2;
    }
    if (!audit_path.empty()) {
        const std::string json =
            audit_json(report, input_path, output_path, class_path, block_id_path);
        if (!write_bytes(audit_path, reinterpret_cast<const uint8_t*>(json.data()),
                         json.size())) {
            std::cerr << "error: cannot write audit " << audit_path << '\n';
            return 2;
        }
    }

    std::cout << "{\"status\":\"ok\",\"width\":" << width
              << ",\"height\":" << height
              << ",\"block_count\":" << report.layout.block_count
              << ",\"tail_count\":" << report.tails.size()
              << ",\"output_bytes\":" << report.layout.output_bytes << "}\n";
    return 0;
}

class SequenceReader {
public:
    SequenceReader(const uint8_t* data, size_t size)
        : data_(data), size_(size) {}

    bool read_bytes(void* destination, size_t count) {
        if (count > size_ - pos_) return false;
        if (destination != nullptr && count != 0) {
            std::memcpy(destination, data_ + pos_, count);
        }
        pos_ += count;
        return true;
    }

    bool read_u8(uint8_t& value) { return read_bytes(&value, 1); }

    bool read_u32(uint32_t& value) {
        uint8_t bytes[4];
        if (!read_bytes(bytes, sizeof(bytes))) return false;
        value = static_cast<uint32_t>(bytes[0]) |
                (static_cast<uint32_t>(bytes[1]) << 8) |
                (static_cast<uint32_t>(bytes[2]) << 16) |
                (static_cast<uint32_t>(bytes[3]) << 24);
        return true;
    }

    bool read_u64(uint64_t& value) {
        uint8_t bytes[8];
        if (!read_bytes(bytes, sizeof(bytes))) return false;
        value = 0;
        for (int i = 0; i < 8; ++i) {
            value |= static_cast<uint64_t>(bytes[i]) << (8 * i);
        }
        return true;
    }

    size_t position() const { return pos_; }
    size_t remaining() const { return size_ - pos_; }

private:
    const uint8_t* data_;
    size_t size_;
    size_t pos_ = 0;
};

std::string frame_name(uint32_t index, const char* suffix) {
    std::ostringstream name;
    name << "frame-" << std::setw(4) << std::setfill('0') << index << suffix;
    return name.str();
}

int command_sequence(int argc, char** argv) {
    const Options options = parse_options(argc, argv);
    const std::string input_path = option_value(options, "input");
    const std::string outdir = option_value(options, "outdir");
    if (input_path.empty() || outdir.empty()) {
        std::cerr << "error: --input and --outdir are required\n";
        return 2;
    }

    std::vector<uint8_t> sequence;
    if (!read_file(input_path, sequence)) {
        std::cerr << "error: cannot read sequence " << input_path << '\n';
        return 2;
    }

    SequenceReader reader(sequence.data(), sequence.size());
    char magic[8]{};
    if (!reader.read_bytes(magic, sizeof(magic)) ||
        std::string(magic, sizeof(magic)) != "BC1SEQv1") {
        std::cerr << "error: not a BC1SEQv1 sequence file\n";
        return 2;
    }
    uint32_t frame_count = 0;
    if (!reader.read_u32(frame_count)) {
        std::cerr << "error: truncated sequence header\n";
        return 2;
    }

    std::error_code directory_error;
    fs::create_directories(outdir, directory_error);
    if (directory_error) {
        std::cerr << "error: cannot create output directory " << outdir << '\n';
        return 2;
    }

    std::ostringstream summary;
    summary << "{\n  \"schema\": \"bc1guard-sequence-report/v1\",\n"
            << "  \"input\": \"" << json_escape(input_path) << "\",\n"
            << "  \"frame_count\": " << frame_count << ",\n"
            << "  \"frames\": [\n";

    for (uint32_t frame = 0; frame < frame_count; ++frame) {
        uint32_t width = 0;
        uint32_t height = 0;
        uint64_t payload_size = 0;
        if (!reader.read_u32(width) || !reader.read_u32(height) ||
            !reader.read_u64(payload_size)) {
            std::cerr << "error: truncated frame header at " << frame << '\n';
            return 2;
        }
        if (payload_size > reader.remaining()) {
            std::cerr << "error: frame " << frame << " payload exceeds sequence\n";
            return 2;
        }
        const uint8_t* payload = sequence.data() + reader.position();
        if (!reader.read_bytes(nullptr, static_cast<size_t>(payload_size)) &&
            payload_size != 0) {
            std::cerr << "error: cannot advance frame payload\n";
            return 2;
        }

        AuditReport report = bc1guard::decode_audit(
            payload, static_cast<size_t>(payload_size), width, height);
        if (report.status != StatusCode::Ok) {
            std::cerr << "error: frame " << frame << " decode failed: "
                      << report.message << '\n';
            return 1;
        }

        const std::string rgba_name = frame_name(frame, ".rgba");
        const std::string class_name = frame_name(frame, ".class.u8");
        const std::string block_name = frame_name(frame, ".blockids.u32");
        const std::string audit_name = frame_name(frame, ".audit.json");
        if (!write_file(fs::path(outdir) / rgba_name, report.rgba) ||
            !write_file(fs::path(outdir) / class_name, report.transparency)) {
            std::cerr << "error: cannot write frame " << frame << " maps\n";
            return 2;
        }
        {
            std::ofstream block_output(fs::path(outdir) / block_name,
                                       std::ios::binary | std::ios::trunc);
            if (!block_output) return 2;
            for (uint32_t block_id : report.block_ids) {
                write_u32_le(block_output, block_id);
            }
        }
        const std::string audit_json_text = audit_json(
            report, input_path + "#frame-" + std::to_string(frame),
            rgba_name, class_name, block_name);
        if (!write_bytes(fs::path(outdir) / audit_name,
                         reinterpret_cast<const uint8_t*>(audit_json_text.data()),
                         audit_json_text.size())) {
            std::cerr << "error: cannot write frame audit " << frame << '\n';
            return 2;
        }

        if (frame) summary << ",\n";
        summary << "    {\"frame\": " << frame
                << ", \"width\": " << width
                << ", \"height\": " << height
                << ", \"block_count\": " << report.layout.block_count
                << ", \"tail_count\": " << report.tails.size()
                << ", \"rgba\": \"" << json_escape(rgba_name) << "\""
                << ", \"audit\": \"" << json_escape(audit_name) << "\"}";
    }

    summary << "\n  ]\n}\n";
    if (!write_bytes(fs::path(outdir) / "sequence-report.json",
                     reinterpret_cast<const uint8_t*>(summary.str().data()),
                     summary.str().size())) {
        std::cerr << "error: cannot write sequence report\n";
        return 2;
    }
    std::cout << "sequence decoded: " << frame_count << " frames -> "
              << outdir << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(std::cerr);
        return 2;
    }
    const std::string command = argv[1];
    if (command == "help" || command == "--help" || command == "-h") {
        print_usage(std::cout);
        return 0;
    }
    if (command == "decode") return command_decode(argc - 1, argv + 1);
    if (command == "sequence") return command_sequence(argc - 1, argv + 1);
    if (command == "bench") return bc1guard::bench_command_main(argc - 1, argv + 1);
    if (command == "memory-probe") {
        return bc1guard::memory_probe_command_main(argc - 1, argv + 1);
    }
    std::cerr << "error: unknown command '" << command << "'\n";
    print_usage(std::cerr);
    return 2;
}
