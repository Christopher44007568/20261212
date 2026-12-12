#include "leading_digit_audit/audit.hpp"

#include <cctype>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using lda::AuditAccumulator;
using lda::RecordInput;

namespace {

std::string trim_copy(std::string_view value) {
    size_t begin = 0;
    while (begin < value.size() &&
           std::isspace(static_cast<unsigned char>(value[begin]))) {
        ++begin;
    }
    size_t end = value.size();
    while (end > begin &&
           std::isspace(static_cast<unsigned char>(value[end - 1]))) {
        --end;
    }
    return std::string(value.substr(begin, end - begin));
}

bool has_suffix(std::string_view value, std::string_view suffix) {
    return value.size() >= suffix.size() &&
           value.compare(value.size() - suffix.size(), suffix.size(),
                         suffix) == 0;
}

std::string normalize_header(std::string value) {
    std::string result;
    result.reserve(value.size());
    for (char raw : value) {
        unsigned char c = static_cast<unsigned char>(raw);
        if (std::isalnum(c) || c >= 0x80) {
            result.push_back(static_cast<char>(std::tolower(c)));
        }
    }
    return result;
}

uint32_t parse_hex4(std::string_view text, size_t offset) {
    uint32_t value = 0;
    for (size_t i = 0; i < 4; ++i) {
        char c = text[offset + i];
        value <<= 4;
        if (c >= '0' && c <= '9') value += static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') value += static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') value += static_cast<uint32_t>(c - 'A' + 10);
        else return UINT32_MAX;
    }
    return value;
}

void append_utf8(std::string& output, uint32_t code_point) {
    if (code_point < 0x80) {
        output.push_back(static_cast<char>(code_point));
    } else if (code_point < 0x800) {
        output.push_back(static_cast<char>(0xC0 | (code_point >> 6)));
        output.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
    } else if (code_point < 0x10000) {
        output.push_back(static_cast<char>(0xE0 | (code_point >> 12)));
        output.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
        output.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
    } else {
        output.push_back(static_cast<char>(0xF0 | (code_point >> 18)));
        output.push_back(static_cast<char>(0x80 | ((code_point >> 12) & 0x3F)));
        output.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3F)));
        output.push_back(static_cast<char>(0x80 | (code_point & 0x3F)));
    }
}

bool parse_json_string(std::string_view line, size_t& position,
                      std::string& output) {
    if (position >= line.size() || line[position] != '"') {
        return false;
    }
    ++position;
    while (position < line.size()) {
        char c = line[position++];
        if (c == '"') {
            return true;
        }
        if (c != '\\') {
            output.push_back(c);
            continue;
        }
        if (position >= line.size()) return false;
        char escape = line[position++];
        switch (escape) {
            case '"': output.push_back('"'); break;
            case '\\': output.push_back('\\'); break;
            case '/': output.push_back('/'); break;
            case 'b': output.push_back('\b'); break;
            case 'f': output.push_back('\f'); break;
            case 'n': output.push_back('\n'); break;
            case 'r': output.push_back('\r'); break;
            case 't': output.push_back('\t'); break;
            case 'u': {
                if (position + 4 > line.size()) return false;
                uint32_t code = parse_hex4(line, position);
                position += 4;
                if (code == UINT32_MAX) return false;
                if (code >= 0xD800 && code <= 0xDBFF) {
                    if (position + 6 <= line.size() &&
                        line[position] == '\\' && line[position + 1] == 'u') {
                        uint32_t low = parse_hex4(line, position + 2);
                        if (low != UINT32_MAX && low >= 0xDC00 &&
                            low <= 0xDFFF) {
                            code = 0x10000 + ((code - 0xD800) << 10) +
                                   (low - 0xDC00);
                            position += 6;
                        }
                    }
                }
                append_utf8(output, code);
                break;
            }
            default:
                return false;
        }
    }
    return false;
}

std::vector<std::string> parse_delimited_line(std::string_view line,
                                               char delimiter) {
    std::vector<std::string> fields;
    std::string field;
    bool quoted = false;

    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (quoted) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
                    field.push_back('"');
                    ++i;
                } else {
                    quoted = false;
                }
            } else {
                field.push_back(c);
            }
        } else if (c == '"') {
            quoted = true;
        } else if (c == delimiter) {
            fields.push_back(trim_copy(field));
            field.clear();
        } else {
            field.push_back(c);
        }
    }
    fields.push_back(trim_copy(field));
    return fields;
}

struct ColumnMap {
    int amount = -1;
    int segment = -1;
    int record_id = -1;
    int position = -1;
};

int find_column(const std::vector<std::string>& headers,
                const std::vector<std::string>& aliases) {
    for (int i = 0; i < static_cast<int>(headers.size()); ++i) {
        const std::string normalized = normalize_header(headers[i]);
        for (const std::string& alias : aliases) {
            if (normalized == normalize_header(alias)) return i;
        }
    }
    return -1;
}

ColumnMap map_csv_header(const std::vector<std::string>& headers) {
    ColumnMap map;
    map.amount = find_column(headers, {
        "amount", "value", "total", "total_amount", "amount_value",
        "amount_cny", "money", "金额", "交易金额", "金额(元)", "金额（元）"
    });
    map.segment = find_column(headers, {
        "segment_id", "segment", "segmentid", "group_id", "group",
        "bucket", "partition", "分段", "分段id", "分段身份", "分组", "机构id"
    });
    map.record_id = find_column(headers, {
        "record_id", "id", "recordid", "txn_id", "transaction_id",
        "order_id", "记录id", "交易id", "订单id"
    });
    map.position = find_column(headers, {
        "position", "seq", "sequence", "row", "row_index", "index",
        "序号", "位置", "行号"
    });
    return map;
}

ColumnMap positional_csv_map(size_t field_count) {
    ColumnMap map;
    if (field_count == 1) {
        map.amount = 0;
    } else if (field_count == 2) {
        map.segment = 0;
        map.amount = 1;
    } else {
        map.record_id = 0;
        map.segment = 1;
        map.amount = 2;
    }
    return map;
}

bool parse_uint64(std::string_view text, uint64_t& value) {
    if (text.empty()) return false;
    uint64_t parsed = 0;
    const char* begin = text.data();
    const char* end = text.data() + text.size();
    auto result = std::from_chars(begin, end, parsed);
    if (result.ec != std::errc() || result.ptr != end) return false;
    value = parsed;
    return true;
}

bool is_blank_line(std::string_view line) {
    for (char c : line) {
        if (!std::isspace(static_cast<unsigned char>(c))) return false;
    }
    return true;
}

struct JsonFields {
    std::string segment_decoded;
    std::string amount_decoded;
    std::string record_id_decoded;
    std::string position_decoded;
    std::string_view segment;
    std::string_view amount;
    std::string_view record_id;
    std::string_view position;
};

bool parse_json_flat_line(std::string_view line, JsonFields& fields) {
    size_t i = 0;
    const size_t n = line.size();
    auto skip_ws = [&]() {
        while (i < n && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    };

    skip_ws();
    if (i >= n || line[i] != '{') return false;
    ++i;

    while (i < n) {
        skip_ws();
        if (i >= n) return false;
        if (line[i] == '}') return true;
        if (line[i] != '"') return false;

        size_t key_begin = i + 1;
        bool key_has_escape = false;
        ++i;
        while (i < n) {
            if (line[i] == '\\') {
                key_has_escape = true;
                i += 2;
                continue;
            }
            if (line[i] == '"') break;
            ++i;
        }
        if (i >= n) return false;
        std::string key_decoded;
        std::string_view key;
        if (key_has_escape) {
            size_t key_position = key_begin - 1;
            if (!parse_json_string(line, key_position, key_decoded)) return false;
            key = key_decoded;
        } else {
            key = line.substr(key_begin, i - key_begin);
        }
        ++i;  // closing quote

        skip_ws();
        if (i >= n || line[i] != ':') return false;
        ++i;
        skip_ws();
        if (i >= n) return false;

        std::string_view* target = nullptr;
        std::string* decoded_storage = nullptr;
        if (key == "segment_id" || key == "segment" || key == "group_id") {
            target = &fields.segment;
            decoded_storage = &fields.segment_decoded;
        } else if (key == "amount" || key == "value" || key == "total") {
            target = &fields.amount;
            decoded_storage = &fields.amount_decoded;
        } else if (key == "record_id" || key == "id") {
            target = &fields.record_id;
            decoded_storage = &fields.record_id_decoded;
        } else if (key == "position" || key == "seq") {
            target = &fields.position;
            decoded_storage = &fields.position_decoded;
        }

        if (line[i] == '"') {
            const size_t content_begin = i + 1;
            size_t scan = content_begin;
            bool has_escape = false;
            while (scan < n) {
                if (line[scan] == '\\') {
                    has_escape = true;
                    scan += 2;
                    continue;
                }
                if (line[scan] == '"') break;
                ++scan;
            }
            if (scan >= n) return false;

            if (target != nullptr) {
                if (!has_escape) {
                    *target = line.substr(content_begin, scan - content_begin);
                } else {
                    size_t value_position = i;
                    decoded_storage->clear();
                    if (!parse_json_string(line, value_position, *decoded_storage)) {
                        return false;
                    }
                    *target = *decoded_storage;
                }
            }
            i = scan + 1;
        } else {
            size_t value_begin = i;
            while (i < n && line[i] != ',' && line[i] != '}' &&
                   !std::isspace(static_cast<unsigned char>(line[i]))) {
                ++i;
            }
            if (target != nullptr) {
                *target = line.substr(value_begin, i - value_begin);
            }
        }

        skip_ws();
        if (i < n && line[i] == ',') {
            ++i;
            continue;
        }
        if (i < n && line[i] == '}') {
            return true;
        }
    }
    return false;
}

void process_jsonl_line(const std::string& line, uint64_t logical_index,
                        uint64_t line_number, const std::string& source,
                        AuditAccumulator& audit) {
    JsonFields fields;
    if (!parse_json_flat_line(line, fields)) {
        // Count a syntactically unreadable non-empty line as one invalid
        // record rather than silently dropping it.
        RecordInput broken;
        broken.source = source;
        broken.ordinal = logical_index;
        broken.line = line_number;
        audit.add_record(broken);
        return;
    }

    RecordInput record;
    record.segment_id = fields.segment;
    record.amount = fields.amount;
    record.record_id = fields.record_id;
    record.source = source;
    record.ordinal = logical_index;
    record.line = line_number;
    if (parse_uint64(fields.position, record.explicit_position)) {
        record.has_explicit_position = true;
    }
    audit.add_record(record);
}

void process_csv_fields(const std::vector<std::string>& fields,
                        const ColumnMap& columns, uint64_t logical_index,
                        uint64_t line_number, const std::string& source,
                        AuditAccumulator& audit) {
    auto field = [&](int index) -> std::string_view {
        if (index < 0 || index >= static_cast<int>(fields.size())) return {};
        return fields[index];
    };

    std::string position_text = std::string(field(columns.position));
    RecordInput record;
    record.segment_id = field(columns.segment);
    record.amount = field(columns.amount);
    record.record_id = field(columns.record_id);
    record.source = source;
    record.ordinal = logical_index;
    record.line = line_number;
    if (parse_uint64(position_text, record.explicit_position)) {
        record.has_explicit_position = true;
    }
    audit.add_record(record);
}

enum class Format { Jsonl, Csv, Tsv };

Format format_from_path(const std::string& path, Format fallback) {
    std::string lower = path;
    for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (has_suffix(lower, ".jsonl") || has_suffix(lower, ".ndjson") ||
        has_suffix(lower, ".json")) {
        return Format::Jsonl;
    }
    if (has_suffix(lower, ".tsv")) return Format::Tsv;
    if (has_suffix(lower, ".csv")) return Format::Csv;
    return fallback;
}

int process_stream(std::istream& input, const std::string& source,
                   Format format, AuditAccumulator& audit) {
    std::string line;
    uint64_t line_number = 0;
    uint64_t logical_index = 0;
    bool header_checked = false;
    ColumnMap columns;

    while (std::getline(input, line)) {
        ++line_number;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (is_blank_line(line)) continue;

        if (format == Format::Jsonl) {
            process_jsonl_line(line, logical_index, line_number, source, audit);
            ++logical_index;
            continue;
        }

        const char delimiter = format == Format::Tsv ? '\t' : ',';
        std::vector<std::string> fields = parse_delimited_line(line, delimiter);

        if (!header_checked) {
            header_checked = true;
            ColumnMap header_map = map_csv_header(fields);
            if (header_map.amount >= 0) {
                columns = header_map;
                continue;
            }
            columns = positional_csv_map(fields.size());
        }

        process_csv_fields(fields, columns, logical_index, line_number,
                           source, audit);
        ++logical_index;
    }
    return 0;
}

std::vector<std::string> collect_input_paths(const std::vector<std::string>& paths) {
    std::vector<std::string> result;
    for (const std::string& path : paths) {
        if (path == "-") {
            result.push_back(path);
            continue;
        }
        std::error_code error;
        if (fs::is_directory(path, error)) {
            std::vector<std::string> files;
            for (const auto& entry : fs::directory_iterator(path, error)) {
                if (!entry.is_regular_file(error)) continue;
                std::string name = entry.path().filename().string();
                std::string lower = name;
                for (char& c : lower) {
                    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                }
                if (has_suffix(lower, ".jsonl") || has_suffix(lower, ".ndjson") ||
                    has_suffix(lower, ".json") || has_suffix(lower, ".csv") ||
                    has_suffix(lower, ".tsv")) {
                    files.push_back(entry.path().string());
                }
            }
            std::sort(files.begin(), files.end());
            result.insert(result.end(), files.begin(), files.end());
        } else {
            result.push_back(path);
        }
    }
    return result;
}

void print_usage(std::ostream& out) {
    out << R"(leading-digit-audit 1.0

Audit Benford first-significant-digit compliance for manually split segments.

Usage:
  leading-digit-audit [options] [input-file or directory ...]

If no input is given, JSONL records are read from standard input.

Input records:
  JSONL: {"segment_id":"north","amount":"123.45","record_id":"r1","position":0}
  CSV/TSV with a header containing amount/value/total and segment_id/segment/group.

Options:
  --format auto|jsonl|csv|tsv       Input format (default: auto)
  --output PATH                     Write JSON report to PATH (default: stdout)
  --default-segment ID              Segment for records without segment identity
  --mad-limit VALUE                 Benford MAD suspicious threshold (default 0.015)
  --digit-share-limit VALUE         Per-digit share effect threshold (default 0.10)
  --chi-alpha VALUE                 Chi-square p-value threshold (default 0.05)
  --no-chi-square                   Disable chi-square rule
  --tiny-sample-limit N             Tiny sample boundary (default 30)
  --fail-on-suspicious              Exit 3 when a segment is suspicious
  --fail-on-invalid                 Exit 4 when an invalid amount/row exists
  --help                            Show this help
  --version                         Show version
)";
}

bool parse_double_option(const std::string& text, double& value) {
    try {
        size_t consumed = 0;
        value = std::stod(text, &consumed);
        return consumed == text.size() && std::isfinite(value);
    } catch (...) {
        return false;
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    lda::Policy policy;
    Format format = Format::Jsonl;
    bool format_explicit = false;
    std::string output_path;
    std::string default_segment = "__UNSEGMENTED__";
    bool fail_suspicious = false;
    bool fail_invalid = false;
    std::vector<std::string> input_paths;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_value = [&](const char* option) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << option << '\n';
                std::exit(2);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_usage(std::cout);
            return 0;
        }
        if (arg == "--version") {
            std::cout << "leading-digit-audit 1.0\n";
            return 0;
        } else if (arg == "--format") {
            std::string value = next_value(arg.c_str());
            if (value == "auto") format = Format::Jsonl;
            else if (value == "jsonl") format = Format::Jsonl;
            else if (value == "csv") format = Format::Csv;
            else if (value == "tsv") format = Format::Tsv;
            else {
                std::cerr << "Unknown format: " << value << '\n';
                return 2;
            }
            format_explicit = value != "auto";
        } else if (arg.rfind("--format=", 0) == 0) {
            std::string value = arg.substr(9);
            if (value == "auto" || value == "jsonl") format = Format::Jsonl;
            else if (value == "csv") format = Format::Csv;
            else if (value == "tsv") format = Format::Tsv;
            else {
                std::cerr << "Unknown format: " << value << '\n';
                return 2;
            }
            format_explicit = value != "auto";
        } else if (arg == "--output") {
            output_path = next_value(arg.c_str());
        } else if (arg.rfind("--output=", 0) == 0) {
            output_path = arg.substr(9);
        } else if (arg == "--default-segment") {
            default_segment = next_value(arg.c_str());
        } else if (arg.rfind("--default-segment=", 0) == 0) {
            default_segment = arg.substr(18);
        } else if (arg == "--mad-limit") {
            if (!parse_double_option(next_value(arg.c_str()), policy.mad_limit) ||
                policy.mad_limit < 0.0) {
                std::cerr << "Invalid --mad-limit\n";
                return 2;
            }
        } else if (arg == "--digit-share-limit") {
            if (!parse_double_option(next_value(arg.c_str()),
                                     policy.digit_share_limit) ||
                policy.digit_share_limit <= 0.0 ||
                policy.digit_share_limit > 1.0) {
                std::cerr << "Invalid --digit-share-limit\n";
                return 2;
            }
        } else if (arg == "--chi-alpha") {
            if (!parse_double_option(next_value(arg.c_str()),
                                     policy.chi_square_alpha) ||
                policy.chi_square_alpha <= 0.0 ||
                policy.chi_square_alpha >= 1.0) {
                std::cerr << "Invalid --chi-alpha\n";
                return 2;
            }
        } else if (arg == "--no-chi-square") {
            policy.chi_square_test = false;
        } else if (arg == "--tiny-sample-limit") {
            uint64_t value = 0;
            if (!parse_uint64(next_value(arg.c_str()), value)) {
                std::cerr << "Invalid --tiny-sample-limit\n";
                return 2;
            }
            policy.tiny_sample_limit = value;
        } else if (arg == "--fail-on-suspicious") {
            fail_suspicious = true;
        } else if (arg == "--fail-on-invalid") {
            fail_invalid = true;
        } else if (arg.rfind("-", 0) == 0 && arg.size() > 1) {
            std::cerr << "Unknown option: " << arg << '\n';
            return 2;
        } else {
            input_paths.push_back(arg);
        }
    }

    if (input_paths.empty()) input_paths.push_back("-");
    std::vector<std::string> paths = collect_input_paths(input_paths);

    AuditAccumulator audit(policy, default_segment);
    for (const std::string& path : paths) {
        if (path == "-") {
            process_stream(std::cin, "stdin",
                           format_explicit ? format : Format::Jsonl, audit);
            continue;
        }
        std::ifstream input(path);
        if (!input) {
            std::cerr << "Cannot open input: " << path << '\n';
            return 2;
        }
        Format file_format = format_explicit ? format
                                           : format_from_path(path, Format::Jsonl);
        process_stream(input, path, file_format, audit);
    }

    lda::AuditReport report = audit.finish();
    std::ostringstream output;
    lda::write_report_json(output, report);
    const std::string json = output.str();

    if (output_path.empty() || output_path == "-") {
        std::cout << json;
    } else {
        std::ofstream out(output_path, std::ios::binary | std::ios::trunc);
        if (!out) {
            std::cerr << "Cannot open output: " << output_path << '\n';
            return 2;
        }
        out << json;
        if (!out) {
            std::cerr << "Failed writing output: " << output_path << '\n';
            return 2;
        }
    }

    if (fail_invalid && report.invalid_record_count > 0) return 4;
    if (fail_suspicious && !report.suspicious_segments.empty()) return 3;
    return 0;
}
