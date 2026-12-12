#include "ordinal_agreement.h"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>

namespace {

std::string json_escape(std::string_view value) {
    std::string result;
    result.reserve(value.size() + 2U);
    for (char raw : value) {
        unsigned char ch = static_cast<unsigned char>(raw);
        switch (ch) {
            case '"':
                result += "\\\"";
                break;
            case '\\':
                result += "\\\\";
                break;
            case '\b':
                result += "\\b";
                break;
            case '\f':
                result += "\\f";
                break;
            case '\n':
                result += "\\n";
                break;
            case '\r':
                result += "\\r";
                break;
            case '\t':
                result += "\\t";
                break;
            default:
                if (ch < 0x20U) {
                    char buffer[7];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x",
                                  static_cast<unsigned>(ch));
                    result += buffer;
                } else {
                    result.push_back(raw);
                }
        }
    }
    return result;
}

std::string quoted(std::string_view value) {
    return "\"" + json_escape(value) + "\"";
}

std::string number(long double value) {
    std::ostringstream out;
    out.precision(17);
    out << value;
    return out.str();
}

std::vector<std::string_view> split_tabs(std::string_view line) {
    std::vector<std::string_view> fields;
    std::size_t start = 0;
    while (true) {
        std::size_t position = line.find('\t', start);
        if (position == std::string_view::npos) {
            fields.push_back(line.substr(start));
            break;
        }
        fields.push_back(line.substr(start, position - start));
        start = position + 1U;
    }
    return fields;
}

bool stream_input(std::istream& input, OrdinalAgreement& engine,
                  std::string& error) {
    std::string line;
    std::uint64_t line_number = 0;

    while (std::getline(input, line)) {
        ++line_number;
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty() || line[0] == '#') {
            continue;
        }

        std::vector<std::string_view> fields = split_tabs(line);
        if (fields.size() != 4U || fields[0].empty() || fields[1].empty()) {
            error = "line " + std::to_string(line_number) +
                    " must contain item, rater, category, and ticket";
            return false;
        }

        if (fields[2].empty()) {
            if (!engine.add_missing_rating(fields[0], fields[1], fields[3],
                                           error)) {
                return false;
            }
        } else if (!engine.add_rating(fields[0], fields[1], fields[2],
                                      fields[3], error)) {
            return false;
        }
    }

    return true;
}

void print_result(const AgreementResult& result) {
    std::cout << "{\n";
    std::cout << "  \"weight_identity\": "
              << quoted(result.weight_identity) << ",\n";
    std::cout << "  \"observed_agreement\": "
              << number(result.observed_agreement) << ",\n";
    std::cout << "  \"expected_agreement\": "
              << number(result.expected_agreement) << ",\n";
    std::cout << "  \"observed_distance\": "
              << number(result.observed_distance) << ",\n";
    std::cout << "  \"expected_distance\": "
              << number(result.expected_distance) << ",\n";
    std::cout << "  \"has_coefficient\": "
              << (result.has_coefficient ? "true" : "false") << ",\n";
    std::cout << "  \"coefficient\": "
              << (result.has_coefficient ? number(result.coefficient)
                                         : "null")
              << ",\n";
    std::cout << "  \"status\": " << quoted(result.status) << ",\n";
    std::cout << "  \"processed_records\": " << result.processed_records
              << ",\n";
    std::cout << "  \"missing_ratings\": " << result.missing_ratings
              << ",\n";
    std::cout << "  \"unique_tickets\": " << result.unique_tickets
              << ",\n";
    std::cout << "  \"duplicate_vote_submissions\": "
              << result.duplicate_vote_submissions << ",\n";
    std::cout << "  \"effective_paired_items\": "
              << result.effective_paired_items << ",\n";

    std::cout << "  \"categories\": [";
    for (std::size_t i = 0; i < result.categories.size(); ++i) {
        if (i != 0U) std::cout << ", ";
        std::cout << quoted(result.categories[i]);
    }
    std::cout << "],\n";

    std::cout << "  \"row_margins\": [";
    for (std::size_t i = 0; i < result.row_margins.size(); ++i) {
        if (i != 0U) std::cout << ", ";
        std::cout << result.row_margins[i];
    }
    std::cout << "],\n";

    std::cout << "  \"column_margins\": [";
    for (std::size_t i = 0; i < result.column_margins.size(); ++i) {
        if (i != 0U) std::cout << ", ";
        std::cout << result.column_margins[i];
    }
    std::cout << "],\n";

    std::cout << "  \"confusion_matrix\": [";
    for (std::size_t i = 0; i < result.matrix.size(); ++i) {
        const auto& cell = result.matrix[i];
        if (i != 0U) std::cout << ", ";
        std::cout << "{\"row_category\":"
                  << quoted(result.categories.at(cell.row_category))
                  << ",\"column_category\":"
                  << quoted(result.categories.at(cell.column_category))
                  << ",\"count\":" << cell.count << "}";
    }
    std::cout << "],\n";

    std::cout << "  \"effective_rater_mapping\": [";
    for (std::size_t i = 0; i < result.effective_rater_mapping.size();
         ++i) {
        if (i != 0U) std::cout << ", ";
        std::cout << "{\"rater\":"
                  << quoted(result.effective_rater_mapping[i].first)
                  << ",\"effective_votes\":"
                  << result.effective_rater_mapping[i].second << "}";
    }
    std::cout << "]\n";
    std::cout << "}\n";
}

void usage(const char* program) {
    std::cerr << "usage: " << program
              << " [--weight linear|quadratic] [input.tsv]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string weight = "quadratic";
    std::string path;

    for (int i = 1; i < argc; ++i) {
        std::string argument = argv[i];
        if (argument == "--weight") {
            if (i + 1 >= argc) {
                usage(argv[0]);
                return 2;
            }
            weight = argv[++i];
        } else if (argument.rfind("--weight=", 0) == 0) {
            weight = argument.substr(9U);
        } else if (!path.empty() || argument == "--help" ||
                   argument == "-h") {
            usage(argv[0]);
            return 2;
        } else {
            path = argument;
        }
    }

    OrdinalAgreement engine;
    try {
        engine = OrdinalAgreement(weight);
    } catch (const std::invalid_argument& exception) {
        std::cerr << exception.what() << '\n';
        return 2;
    }

    std::ifstream file;
    std::istream* input = &std::cin;
    if (!path.empty()) {
        file.open(path);
        if (!file) {
            std::cerr << "cannot open input file: " << path << '\n';
            return 2;
        }
        input = &file;
    }

    std::string error;
    if (!stream_input(*input, engine, error)) {
        std::cerr << error << '\n';
        return 1;
    }

    print_result(engine.snapshot());
    return 0;
}
