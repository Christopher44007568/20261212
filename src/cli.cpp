#include "poisson_stream/poisson.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

using poisson_stream::Observation;
using poisson_stream::PoissonError;
using poisson_stream::Real;
using poisson_stream::Shard;

struct Options {
    std::string command;
    std::string input = "-";
    std::string output = "-";
    std::string shard_id = "stdin";
    std::string beta;
    std::string checkpoint_in;
    std::string checkpoint_out;
    std::string expected_fingerprint;
    std::size_t dim = 0;
    Real learning_rate = 0.05L;
    Real l2 = 0.0L;
    std::uint64_t update_number = 0;
    bool step = false;
    bool no_rows = false;
    bool reject_any_zero_exposure = false;
};

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char character) {
                       return static_cast<char>(std::tolower(character));
                   });
    return text;
}

std::vector<std::string> split_preserving_tabs(const std::string& line) {
    std::vector<std::string> fields;
    std::string current;
    for (const char character : line) {
        if (character == '\t') {
            fields.push_back(current);
            current.clear();
        } else {
            current.push_back(character);
        }
    }
    fields.push_back(current);
    return fields;
}

std::vector<std::string> split_whitespace(const std::string& line) {
    std::istringstream stream(line);
    std::vector<std::string> fields;
    std::string token;
    while (stream >> token) fields.push_back(token);
    return fields;
}

std::vector<std::string> split_row(const std::string& line) {
    return line.find('\t') == std::string::npos ? split_whitespace(line)
                                                : split_preserving_tabs(line);
}

bool looks_numeric(const std::string& text) {
    if (text.empty()) return false;
    char* end = nullptr;
    std::strtold(text.c_str(), &end);
    return end != text.c_str() && *end == '\0';
}

Shard read_shard(const std::string& path, const std::string& shard_id) {
    std::ifstream file;
    std::istream* input = &std::cin;
    if (path != "-") {
        file.open(path);
        if (!file) throw PoissonError("cannot open input: " + path);
        input = &file;
    }

    std::vector<std::vector<std::string>> records;
    std::string line;
    while (std::getline(*input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const std::size_t first = line.find_first_not_of(" \t");
        if (first == std::string::npos || line[first] == '#') continue;
        records.push_back(split_row(line));
    }
    if (records.empty()) return Shard{shard_id, {}, 0, {}};

    std::vector<std::string> header;
    bool has_header = false;
    for (const std::string& field : records.front()) {
        const std::string name = lower(field);
        if (name == "count" || name == "y" || name == "id" ||
            name == "exposure" || name == "offset" ||
            name == "log_offset" || name == "sample_id") {
            has_header = true;
            break;
        }
    }
    if (has_header) {
        header.reserve(records.front().size());
        for (const std::string& field : records.front()) {
            header.push_back(lower(field));
        }
        records.erase(records.begin());
    } else {
        header = {"count", "exposure"};
        if (!records.front().empty() && !looks_numeric(records.front()[0])) {
            header.insert(header.begin(), "id");
        }
    }

    int id_column = -1;
    int count_column = -1;
    int exposure_column = -1;
    int offset_column = -1;
    std::vector<int> feature_columns;
    for (std::size_t column = 0; column < header.size(); ++column) {
        const std::string& name = header[column];
        if (name == "id" || name == "sample_id" || name == "row_id") {
            id_column = static_cast<int>(column);
        } else if (name == "count" || name == "y") {
            count_column = static_cast<int>(column);
        } else if (name == "exposure" || name == "exposure_value") {
            exposure_column = static_cast<int>(column);
        } else if (name == "offset" || name == "log_offset") {
            offset_column = static_cast<int>(column);
        } else {
            feature_columns.push_back(static_cast<int>(column));
        }
    }
    if (count_column < 0) throw PoissonError("input has no count column");
    if (exposure_column < 0 && offset_column < 0) {
        throw PoissonError("input has no exposure or offset column");
    }

    Shard shard;
    shard.shard_id = shard_id;
    shard.observations.reserve(records.size());
    std::uint64_t row_number = 0;
    for (const std::vector<std::string>& record : records) {
        ++row_number;
        if (record.size() > header.size()) {
            throw PoissonError("input row has too many columns");
        }
        auto field = [&record, &header](int column) -> std::string {
            if (column < 0 ||
                static_cast<std::size_t>(column) >= record.size()) {
                return header.empty() ? std::string() : std::string();
            }
            return record[static_cast<std::size_t>(column)];
        };

        Observation observation;
        observation.id = id_column >= 0 ? field(id_column)
                                        : "row-" + std::to_string(row_number);
        if (observation.id.empty()) {
            observation.id = "row-" + std::to_string(row_number);
        }
        observation.count = poisson_stream::parse_real(field(count_column));
        if (exposure_column >= 0) {
            observation.exposure =
                poisson_stream::parse_real(field(exposure_column));
        } else {
            observation.exposure =
                std::numeric_limits<Real>::quiet_NaN();
        }
        if (offset_column >= 0) {
            observation.offset =
                poisson_stream::parse_real(field(offset_column));
            observation.has_offset = true;
        }
        observation.features.reserve(feature_columns.size());
        for (const int column : feature_columns) {
            observation.features.push_back(
                poisson_stream::parse_real(field(column)));
        }
        shard.observations.push_back(std::move(observation));
    }
    return shard;
}

std::vector<Real> parse_real_list(const std::string& text) {
    std::vector<Real> values;
    std::size_t begin = 0;
    while (begin <= text.size()) {
        const std::size_t comma = text.find(',', begin);
        const std::size_t end =
            comma == std::string::npos ? text.size() : comma;
        values.push_back(
            poisson_stream::parse_real(text.substr(begin, end - begin)));
        if (comma == std::string::npos) break;
        begin = comma + 1;
    }
    return values;
}

std::uint64_t parse_count_option(const std::string& text,
                                 const std::string& option) {
    if (text.empty() || text.front() == '-') {
        throw PoissonError("invalid value for " + option + ": " + text);
    }
    std::size_t consumed = 0;
    const unsigned long long value = std::stoull(text, &consumed, 10);
    if (consumed != text.size()) {
        throw PoissonError("invalid value for " + option + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

void require_value(int index, int argc, const std::string& option) {
    if (index + 1 >= argc) {
        throw PoissonError("missing value for " + option);
    }
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "evaluate" || argument == "eval") {
            options.command = "evaluate";
        } else if (argument == "train" || argument == "fit") {
            options.command = "train";
        } else if (argument == "--input" || argument == "-i") {
            require_value(i, argc, argument);
            options.input = argv[++i];
        } else if (argument == "--output" || argument == "-o") {
            require_value(i, argc, argument);
            options.output = argv[++i];
        } else if (argument == "--shard-id") {
            require_value(i, argc, argument);
            options.shard_id = argv[++i];
        } else if (argument == "--beta") {
            require_value(i, argc, argument);
            options.beta = argv[++i];
        } else if (argument == "--dim") {
            require_value(i, argc, argument);
            options.dim = static_cast<std::size_t>(
                parse_count_option(argv[++i], argument));
        } else if (argument == "--learning-rate") {
            require_value(i, argc, argument);
            options.learning_rate =
                poisson_stream::parse_real(argv[++i]);
        } else if (argument == "--l2") {
            require_value(i, argc, argument);
            options.l2 = poisson_stream::parse_real(argv[++i]);
        } else if (argument == "--update-number") {
            require_value(i, argc, argument);
            options.update_number = parse_count_option(argv[++i], argument);
        } else if (argument == "--checkpoint-in") {
            require_value(i, argc, argument);
            options.checkpoint_in = argv[++i];
        } else if (argument == "--checkpoint-out") {
            require_value(i, argc, argument);
            options.checkpoint_out = argv[++i];
        } else if (argument == "--offset-fingerprint") {
            require_value(i, argc, argument);
            options.expected_fingerprint = argv[++i];
        } else if (argument == "--step") {
            options.step = true;
        } else if (argument == "--no-rows") {
            options.no_rows = true;
        } else if (argument == "--reject-any-zero-exposure") {
            options.reject_any_zero_exposure = true;
        } else if (argument == "--help" || argument == "-h") {
            options.command = "help";
        } else {
            throw PoissonError("unknown argument: " + argument);
        }
    }
    if (options.command.empty()) options.command = "train";
    return options;
}

void write_output(const std::string& path, const std::string& text) {
    if (path == "-") {
        std::cout << text;
        if (text.empty() || text.back() != '\n') std::cout << '\n';
        return;
    }
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) throw PoissonError("cannot open output: " + path);
    output << text;
    if (!output) throw PoissonError("cannot write output: " + path);
}

void print_help() {
    std::cout
        << "poisson-stream evaluate|train [options]\n"
        << "  --input FILE             whitespace/TSV table (default stdin)\n"
        << "  --output FILE            JSON destination (default stdout)\n"
        << "  --shard-id ID            stable shard identity\n"
        << "  --dim D                  feature dimension (inferred if omitted)\n"
        << "  --beta V,V               initial coefficients\n"
        << "  --learning-rate X        mean-gradient step size\n"
        << "  --l2 X                   L2 penalty on beta\n"
        << "  --step                   apply one update after staging\n"
        << "  --update-number N        expected update watermark for shard\n"
        << "  --checkpoint-in FILE     resume staged/committed state\n"
        << "  --checkpoint-out FILE    atomically save resulting state\n"
        << "  --offset-fingerprint F   verify upstream offset binding\n"
        << "  --no-rows                omit per-observation JSON rows\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        if (options.command == "help") {
            print_help();
            return 0;
        }
        Shard shard = read_shard(options.input, options.shard_id);
        shard.update_number = options.update_number;
        shard.expected_offset_fingerprint = options.expected_fingerprint;

        if (options.command == "evaluate") {
            std::size_t dim = options.dim;
            if (dim == 0 && !shard.observations.empty()) {
                dim = shard.observations.front().features.size();
            }
            poisson_stream::Model model(dim);
            if (!options.beta.empty()) model.beta = parse_real_list(options.beta);
            if (model.dim() != dim) {
                throw PoissonError("beta dimension does not match --dim");
            }
            auto result = poisson_stream::evaluate_batch(
                model, shard, !options.no_rows);
            result.update_number =
                options.update_number == 0
                    ? std::numeric_limits<std::uint64_t>::max()
                    : options.update_number;
            write_output(options.output,
                         poisson_stream::batch_to_json(result));
            return 0;
        }

        std::size_t inferred_dim = options.dim;
        if (options.checkpoint_in.empty() && inferred_dim == 0) {
            if (!options.beta.empty()) {
                inferred_dim = parse_real_list(options.beta).size();
            } else if (!shard.observations.empty()) {
                inferred_dim = shard.observations.front().features.size();
            }
        }
        poisson_stream::Trainer trainer =
            options.checkpoint_in.empty()
                ? poisson_stream::Trainer(
                      poisson_stream::Model(inferred_dim),
                      poisson_stream::TrainerConfig{
                          options.learning_rate, options.l2, true, true,
                          options.reject_any_zero_exposure})
                : poisson_stream::Trainer::load_checkpoint(
                      options.checkpoint_in);
        if (options.dim != 0 && trainer.model().dim() != options.dim) {
            throw PoissonError("--dim does not match checkpoint/model");
        }
        if (options.checkpoint_in.empty() && !options.beta.empty()) {
            trainer = poisson_stream::Trainer(
                poisson_stream::Model(parse_real_list(options.beta)),
                poisson_stream::TrainerConfig{
                    options.learning_rate, options.l2, true, true,
                    options.reject_any_zero_exposure});
        }
        auto batch = trainer.add_shard(shard, !options.no_rows);
        std::string text = poisson_stream::batch_to_json(batch);
        if (options.step) {
            const auto step = trainer.step();
            text = "{\"batch\":" + text + ",\"step\":" +
                   poisson_stream::step_to_json(step) + "}";
        }
        if (!options.checkpoint_out.empty()) {
            trainer.save_checkpoint(options.checkpoint_out);
        }
        write_output(options.output, text);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "poisson-stream: " << error.what() << '\n';
        return 2;
    }
}
