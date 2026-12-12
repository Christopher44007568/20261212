#include "addrnorm/address_normalizer.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

namespace {

using addrnorm::Family;
using addrnorm::ParsedAddress;

struct CliOptions {
    bool json_array = false;
    bool include_input = false;
    bool strict_errors = false;
    std::string format = "jsonl";
    std::string input_path;
    std::string output_path;
};

void print_usage(std::FILE* stream) {
    std::fputs(
        "Usage:\n"
        "  addrnorm [--format jsonl|json|canonical] [--input PATH] "
        " [--output PATH] [--include-input] [--strict-errors]\n"
        "  addrnorm json-array [--input PATH] [--output PATH] [--include-input]\n\n"
        "Line mode reads one address per line.  `json-array` reads a JSON array "
        "of address strings.\n"
        "Each JSON record contains family, canonical text, stable identity and "
        "parse error fields.\n",
        stream);
}

bool parse_options(int argc, char** argv, CliOptions& options) {
    std::vector<std::string_view> args;
    args.reserve(static_cast<std::size_t>(argc > 0 ? argc - 1 : 0));
    for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);

    for (std::size_t i = 0; i < args.size(); ++i) {
        std::string_view arg = args[i];
        auto need_value = [&](const char* name) -> std::string_view {
            if (i + 1 >= args.size()) {
                std::fprintf(stderr, "addrnorm: missing value for %s\n", name);
                std::exit(2);
            }
            return args[++i];
        };

        if (arg == "json-array") {
            options.json_array = true;
        } else if (arg == "--format") {
            options.format = std::string(need_value("--format"));
            if (options.format != "jsonl" && options.format != "json" &&
                options.format != "canonical") {
                std::fprintf(stderr,
                             "addrnorm: --format must be jsonl, json or canonical\n");
                return false;
            }
        } else if (arg == "--input") {
            options.input_path = std::string(need_value("--input"));
        } else if (arg == "--output") {
            options.output_path = std::string(need_value("--output"));
        } else if (arg == "--include-input") {
            options.include_input = true;
        } else if (arg == "--strict-errors") {
            options.strict_errors = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(stdout);
            std::exit(0);
        } else if (arg.rfind("--", 0) == 0) {
            std::fprintf(stderr, "addrnorm: unknown option %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            return false;
        } else if (options.input_path.empty()) {
            options.input_path = std::string(arg);
        } else {
            std::fprintf(stderr, "addrnorm: unexpected positional argument %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            return false;
        }
    }
    return true;
}

std::istream& open_input(const CliOptions& options,
                         std::ifstream& file,
                         bool& owns_stream) {
    owns_stream = false;
    if (options.input_path.empty() || options.input_path == "-") {
        return std::cin;
    }
    file.open(options.input_path, std::ios::binary);
    if (!file) {
        std::fprintf(stderr, "addrnorm: cannot open input %s\n",
                     options.input_path.c_str());
        std::exit(1);
    }
    owns_stream = true;
    return file;
}

std::ostream& open_output(const CliOptions& options,
                          std::ofstream& file,
                          bool& owns_stream) {
    owns_stream = false;
    if (options.output_path.empty() || options.output_path == "-") {
        return std::cout;
    }
    file.open(options.output_path, std::ios::binary | std::ios::trunc);
    if (!file) {
        std::fprintf(stderr, "addrnorm: cannot open output %s\n",
                     options.output_path.c_str());
        std::exit(1);
    }
    owns_stream = true;
    return file;
}

struct Counts {
    std::size_t total = 0;
    std::size_t valid = 0;
    std::size_t errors = 0;
    std::size_t ipv4 = 0;
    std::size_t ipv6 = 0;
    std::size_t mapped = 0;
};

void count_record(const ParsedAddress& address, Counts& counts) {
    ++counts.total;
    if (address.error.code == addrnorm::ErrorCode::None) {
        ++counts.valid;
        switch (address.family) {
            case Family::IPv4: ++counts.ipv4; break;
            case Family::IPv6: ++counts.ipv6; break;
            case Family::IPv4Mapped: ++counts.mapped; break;
            case Family::Unknown: break;
        }
    } else {
        ++counts.errors;
    }
}

void append_summary_json(std::string& output, const Counts& counts) {
    output += ",\"summary\":{";
    output += "\"input_count\":" + std::to_string(counts.total);
    output += ",\"valid_count\":" + std::to_string(counts.valid);
    output += ",\"error_count\":" + std::to_string(counts.errors);
    output += ",\"ipv4_count\":" + std::to_string(counts.ipv4);
    output += ",\"ipv6_count\":" + std::to_string(counts.ipv6);
    output += ",\"ipv4_mapped_count\":" + std::to_string(counts.mapped);
    output += '}';
}

int run_line_mode(const CliOptions& options) {
    std::ifstream input_file;
    std::ofstream output_file;
    bool input_owned = false;
    bool output_owned = false;
    std::istream& input = open_input(options, input_file, input_owned);
    std::ostream& output = open_output(options, output_file, output_owned);

    Counts counts;
    std::string line;
    std::string record;
    record.reserve(1024);
    bool first_json_record = true;

    if (options.format == "json") {
        output << "{\"schema\":\"addr-normalization/1.0\",\"records\":[";
    }

    std::size_t index = 0;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();

        ParsedAddress address;
        addrnorm::parse_address(line, address);
        count_record(address, counts);

        if (options.format == "canonical") {
            std::string canonical;
            addrnorm::FastOutcome fast_outcome;
            const bool fast_valid =
                addrnorm::normalize_canonical_fast(line, canonical, fast_outcome);
            if (fast_valid) {
                output.write(canonical.data(),
                             static_cast<std::streamsize>(canonical.size()));
            }
            output.put('\n');
        } else {
            record.clear();
            addrnorm::append_record_json(record, index, line, address,
                                          options.include_input);
            if (options.format == "jsonl") {
                output.write(record.data(),
                             static_cast<std::streamsize>(record.size()));
                output.put('\n');
            } else {
                if (!first_json_record) output.put(',');
                first_json_record = false;
                output.write(record.data(),
                             static_cast<std::streamsize>(record.size()));
            }
        }
        ++index;
    }

    if (options.format == "json") {
        std::string summary;
        summary.reserve(256);
        append_summary_json(summary, counts);
        output << ']' << summary << '}';
    }
    output.flush();

    if (options.strict_errors && counts.errors != 0) {
        std::fprintf(stderr, "addrnorm: %zu invalid address(es)\n", counts.errors);
        return 2;
    }
    return 0;
}

// Minimal JSON string decoder for the supported input contract: a JSON array
// whose elements are strings.  It decodes common escapes and UTF-16 pairs.
bool decode_json_string(const std::string& data,
                        std::size_t& position,
                        std::string& value) {
    if (position >= data.size() || data[position] != '"') return false;
    ++position;

    auto append_utf8 = [&](std::uint32_t codepoint) {
        if (codepoint <= 0x7F) {
            value.push_back(static_cast<char>(codepoint));
        } else if (codepoint <= 0x7FF) {
            value.push_back(static_cast<char>(0xC0 | (codepoint >> 6)));
            value.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
        } else if (codepoint <= 0xFFFF) {
            value.push_back(static_cast<char>(0xE0 | (codepoint >> 12)));
            value.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F)));
            value.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
        } else {
            value.push_back(static_cast<char>(0xF0 | (codepoint >> 18)));
            value.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3F)));
            value.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F)));
            value.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
        }
    };

    auto hex4 = [&](std::size_t& p) -> std::uint32_t {
        std::uint32_t result = 0;
        for (int i = 0; i < 4; ++i) {
            if (p >= data.size()) throw std::runtime_error("truncated unicode escape");
            char c = data[p++];
            result <<= 4;
            if (c >= '0' && c <= '9') result |= static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') result |= static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') result |= static_cast<std::uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("invalid unicode escape");
        }
        return result;
    };

    while (position < data.size()) {
        char c = data[position++];
        if (c == '"') return true;
        if (c != '\\') {
            value.push_back(c);
            continue;
        }
        if (position >= data.size()) return false;
        char escape = data[position++];
        switch (escape) {
            case '"': value.push_back('"'); break;
            case '\\': value.push_back('\\'); break;
            case '/': value.push_back('/'); break;
            case 'b': value.push_back('\b'); break;
            case 'f': value.push_back('\f'); break;
            case 'n': value.push_back('\n'); break;
            case 'r': value.push_back('\r'); break;
            case 't': value.push_back('\t'); break;
            case 'u': {
                std::uint32_t codepoint = hex4(position);
                if (codepoint >= 0xD800 && codepoint <= 0xDBFF) {
                    if (position + 2 > data.size() || data[position] != '\\' ||
                        data[position + 1] != 'u') {
                        return false;
                    }
                    position += 2;
                    std::uint32_t low = hex4(position);
                    if (low < 0xDC00 || low > 0xDFFF) return false;
                    codepoint = 0x10000 + ((codepoint - 0xD800) << 10) + (low - 0xDC00);
                }
                append_utf8(codepoint);
                break;
            }
            default:
                return false;
        }
    }
    return false;
}

void skip_json_whitespace(const std::string& data, std::size_t& position) {
    while (position < data.size()) {
        char c = data[position];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++position;
        else break;
    }
}

int run_json_array_mode(const CliOptions& options) {
    std::ifstream input_file;
    std::ofstream output_file;
    bool input_owned = false;
    bool output_owned = false;
    std::istream& input = open_input(options, input_file, input_owned);
    std::ostream& output = open_output(options, output_file, output_owned);

    std::string data((std::istreambuf_iterator<char>(input)),
                     std::istreambuf_iterator<char>());

    std::size_t position = 0;
    skip_json_whitespace(data, position);
    if (position >= data.size() || data[position] != '[') {
        std::fprintf(stderr, "addrnorm json-array: expected a JSON array\n");
        return 1;
    }
    ++position;
    skip_json_whitespace(data, position);

    output << '[';
    Counts counts;
    std::string value;
    std::string record;
    record.reserve(1024);
    std::size_t index = 0;
    bool first = true;

    try {
        while (true) {
            skip_json_whitespace(data, position);
            if (position >= data.size()) {
                std::fprintf(stderr, "addrnorm json-array: unterminated array\n");
                return 1;
            }
            if (data[position] == ']') {
                ++position;
                break;
            }

            value.clear();
            if (!decode_json_string(data, position, value)) {
                std::fprintf(stderr, "addrnorm json-array: invalid JSON string at byte %zu\n",
                             position);
                return 1;
            }

            ParsedAddress address;
            addrnorm::parse_address(value, address);
            count_record(address, counts);

            record.clear();
            addrnorm::append_record_json(record, index, value, address,
                                          options.include_input);
            if (!first) output.put(',');
            first = false;
            output.write(record.data(), static_cast<std::streamsize>(record.size()));
            ++index;

            skip_json_whitespace(data, position);
            if (position >= data.size()) {
                std::fprintf(stderr, "addrnorm json-array: missing comma or ']'\n");
                return 1;
            }
            if (data[position] == ',') {
                ++position;
                continue;
            }
            if (data[position] == ']') {
                ++position;
                break;
            }
            std::fprintf(stderr, "addrnorm json-array: expected comma or ']' at byte %zu\n",
                         position);
            return 1;
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "addrnorm json-array: %s\n", error.what());
        return 1;
    }

    skip_json_whitespace(data, position);
    if (position != data.size()) {
        std::fprintf(stderr, "addrnorm json-array: trailing data after array\n");
        return 1;
    }

    output << ']';
    output.flush();

    if (options.strict_errors && counts.errors != 0) {
        std::fprintf(stderr, "addrnorm json-array: %zu invalid address(es)\n",
                     counts.errors);
        return 2;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    addrnorm::error_code_name(addrnorm::ErrorCode::None);  // Keep API linkage explicit.
    CliOptions options;
    if (!parse_options(argc, argv, options)) {
        print_usage(stderr);
        return 2;
    }
    if (options.json_array) return run_json_array_mode(options);
    return run_line_mode(options);
}
