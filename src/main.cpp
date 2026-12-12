#include "spca/spca.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <cstdint>
#include <utility>
#include <vector>

namespace {

struct Options {
    std::vector<std::string> inputs;
    std::string gradient_file;
    std::string reconstruction_gradient_file;
    std::string output_file;
    spca::Config config;
};

std::string trim(const std::string& value) {
    const std::size_t begin = value.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return {};
    const std::size_t end = value.find_last_not_of(" \t\r\n");
    return value.substr(begin, end - begin + 1);
}

bool parse_double(const std::string& token, double& value) {
    const std::string text = trim(token);
    if (text.empty()) {
        value = std::numeric_limits<double>::quiet_NaN();
        return true;
    }
    char* end = nullptr;
    errno = 0;
    value = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0' || errno == ERANGE) return false;
    return true;
}

std::vector<std::string> split_line(const std::string& line) {
    std::vector<std::string> tokens;
    if (line.find(',') != std::string::npos) {
        std::size_t start = 0;
        while (start <= line.size()) {
            const std::size_t comma = line.find(',', start);
            const std::size_t end =
                comma == std::string::npos ? line.size() : comma;
            tokens.push_back(line.substr(start, end - start));
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    } else if (line.find('\t') != std::string::npos) {
        std::size_t start = 0;
        while (start <= line.size()) {
            const std::size_t tab = line.find('\t', start);
            const std::size_t end = tab == std::string::npos ? line.size() : tab;
            tokens.push_back(line.substr(start, end - start));
            if (tab == std::string::npos) break;
            start = tab + 1;
        }
    } else {
        std::istringstream stream(line);
        std::string token;
        while (stream >> token) tokens.push_back(token);
    }
    return tokens;
}

class CsvRows {
   public:
    explicit CsvRows(std::string path) : path_(std::move(path)), input_(path_) {
        if (!input_) throw std::runtime_error("cannot open " + path_);
    }

    bool next(std::vector<double>& row) {
        std::string line;
        while (std::getline(input_, line)) {
            const std::vector<std::string> tokens = split_line(line);
            if (tokens.empty()) continue;
            row.resize(tokens.size());
            bool numeric = true;
            for (std::size_t i = 0; i < tokens.size(); ++i) {
                if (!parse_double(tokens[i], row[i])) {
                    numeric = false;
                    break;
                }
            }
            if (!numeric) {
                if (!seen_data_) {
                    header_seen_ = true;
                    continue;
                }
                throw std::runtime_error("non-numeric row in " + path_);
            }
            if (!seen_data_) {
                cols_ = row.size();
                seen_data_ = true;
            }
            if (row.size() != cols_) {
                throw std::runtime_error("ragged row in " + path_);
            }
            return true;
        }
        return false;
    }

    std::size_t cols() const noexcept { return cols_; }
    bool header_seen() const noexcept { return header_seen_; }

   private:
    std::string path_;
    std::ifstream input_;
    std::size_t cols_ = 0;
    bool seen_data_ = false;
    bool header_seen_ = false;
};

bool finite(const std::vector<double>& row) {
    for (double value : row) {
        if (!std::isfinite(value)) return false;
    }
    return true;
}

spca::Summary summarize_shards(const std::vector<std::string>& paths,
                               std::size_t& expected_cols,
                               std::uint64_t& rejected_rows) {
    spca::Summary merged;
    std::size_t cols = 0;
    rejected_rows = 0;
    for (const std::string& path : paths) {
        CsvRows reader(path);
        spca::Summary part;
        std::vector<double> row;
        std::vector<double> block;
        std::size_t block_rows = 0;
        constexpr std::size_t kBlockRows = 4096;
        while (reader.next(row)) {
            if (part.cols == 0) {
                if (cols == 0) cols = row.size();
                if (row.size() != cols) {
                    throw std::runtime_error(
                        "column count differs across shards");
                }
                part.cols = cols;
                part.covariance.assign(cols * (cols + 1) / 2, 0.0);
                part.mean.assign(cols, 0.0);
                part.m2.assign(cols, 0.0);
                part.minimum.assign(cols,
                                    std::numeric_limits<double>::infinity());
                part.maximum.assign(cols,
                                    -std::numeric_limits<double>::infinity());
            }
            if (row.size() != part.cols) {
                throw std::runtime_error("column count differs across shards");
            }
            if (!finite(row)) {
                ++part.rejected_rows;
                continue;
            }
            block.insert(block.end(), row.begin(), row.end());
            if (++block_rows == kBlockRows) {
                part.add_rows(block.data(), block_rows, part.cols);
                block.clear();
                block_rows = 0;
            }
        }
        if (block_rows != 0) {
            part.add_rows(block.data(), block_rows, part.cols);
        }
        if (merged.cols == 0 && merged.rows == 0) {
            merged = std::move(part);
        } else {
            merged.merge_inplace(part);
        }
    }
    expected_cols = cols;
    rejected_rows = merged.rejected_rows;
    return merged;
}

template <typename Callback>
void for_each_accepted_row(const std::vector<std::string>& paths,
                           std::size_t expected_cols, Callback callback) {
    std::vector<double> row;
    for (const std::string& path : paths) {
        CsvRows reader(path);
        while (reader.next(row)) {
            if (row.size() != expected_cols) {
                throw std::runtime_error("column count differs across shards");
            }
            if (finite(row)) callback(row);
        }
    }
}

void usage(std::ostream& out) {
    out << "usage: spca [options] input.csv [more-shards.csv ...]\n"
           "  -k, --components N              sparse components (default 1)\n"
           "  -s, --sparsity F                max nonzero fraction in (0,1]\n"
           "      --constant-tolerance X      relative constant-column floor\n"
           "      --power-iterations N        large-matrix power iterations\n"
           "      --eigen-tolerance X         eigenvector residual tolerance\n"
           "      --seed N                    deterministic power start\n"
           "      --gradient FILE             dL/d(whitened) rows\n"
           "      --reconstruction-gradient FILE\n"
           "  -o, --output FILE               write JSON to FILE\n"
           "  -h, --help\n";
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_value = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("missing value for ") +
                                         name);
            }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            usage(std::cout);
            std::exit(0);
        } else if (arg == "-k" || arg == "--components") {
            options.config.components =
                static_cast<std::size_t>(std::stoull(next_value("components")));
        } else if (arg == "-s" || arg == "--sparsity") {
            options.config.max_nonzero_fraction =
                std::stod(next_value("sparsity"));
        } else if (arg == "--constant-tolerance") {
            options.config.constant_relative_tolerance =
                std::stod(next_value("constant tolerance"));
        } else if (arg == "--power-iterations") {
            options.config.power_iterations =
                static_cast<std::size_t>(std::stoull(next_value("iterations")));
        } else if (arg == "--eigen-tolerance") {
            options.config.eigen_tolerance =
                std::stod(next_value("eigen tolerance"));
        } else if (arg == "--seed") {
            options.config.seed =
                static_cast<std::uint64_t>(std::stoull(next_value("seed")));
        } else if (arg == "--gradient") {
            options.gradient_file = next_value("gradient");
        } else if (arg == "--reconstruction-gradient") {
            options.reconstruction_gradient_file =
                next_value("reconstruction gradient");
        } else if (arg == "-o" || arg == "--output") {
            options.output_file = next_value("output");
        } else if (!arg.empty() && arg[0] == '-') {
            throw std::runtime_error("unknown option: " + arg);
        } else {
            options.inputs.push_back(arg);
        }
    }
    if (options.inputs.empty()) {
        throw std::runtime_error("at least one input file is required");
    }
    if (!(options.config.max_nonzero_fraction > 0.0 &&
          options.config.max_nonzero_fraction <= 1.0)) {
        throw std::runtime_error("sparsity must be in (0, 1]");
    }
    if (!(options.config.constant_relative_tolerance >= 0.0)) {
        throw std::runtime_error("constant tolerance must be non-negative");
    }
    return options;
}

void print_number(std::ostream& out, double value) {
    if (std::isfinite(value)) {
        out << value;
    } else {
        out << "null";
    }
}

template <typename Iterator>
void print_sequence(std::ostream& out, Iterator begin, Iterator end) {
    out << '[';
    bool first = true;
    for (Iterator it = begin; it != end; ++it) {
        if (!first) out << ',';
        first = false;
        print_number(out, static_cast<double>(*it));
    }
    out << ']';
}

void print_string(std::ostream& out, const std::string& value) {
    out << '"';
    for (char ch : value) {
        if (ch == '"' || ch == '\\') out << '\\';
        out << ch;
    }
    out << '"';
}

class GradientReader {
   public:
    GradientReader(const std::string& path, std::size_t width, bool enabled)
        : width_(width), enabled_(enabled && width != 0) {
        if (enabled_ && !path.empty()) {
            reader_ = std::make_unique<CsvRows>(path);
        }
    }

    void next(std::vector<double>& row) {
        row.resize(width_, 1.0);
        if (reader_) {
            if (!reader_->next(row)) {
                throw std::runtime_error("gradient file ended too early");
            }
            if (row.size() != width_ || !finite(row)) {
                throw std::runtime_error("invalid gradient row");
            }
        }
    }

    void finish() {
        if (!reader_) return;
        std::vector<double> extra;
        if (reader_->next(extra)) {
            throw std::runtime_error("gradient file has extra rows");
        }
    }

   private:
    std::size_t width_;
    bool enabled_;
    std::unique_ptr<CsvRows> reader_;
};

void emit_whitened(std::ostream& out, const spca::Model& model,
                   const std::vector<std::string>& paths) {
    const std::size_t rank = model.rank();
    std::vector<double> whitened(rank);
    out << ",\n\"whitened\":[";
    bool first_row = true;
    for_each_accepted_row(paths, model.cols, [&](const std::vector<double>& x) {
        spca::whiten(model, x.data(), 1, model.cols, whitened.data(), rank);
        if (!first_row) out << ',';
        first_row = false;
        print_sequence(out, whitened.begin(), whitened.end());
    });
    out << ']';
}

void emit_reconstructed(std::ostream& out, const spca::Model& model,
                        const std::vector<std::string>& paths) {
    const std::size_t rank = model.rank();
    std::vector<double> whitened(rank);
    std::vector<double> reconstructed(model.cols);
    out << ",\n\"reconstructed\":[";
    bool first_row = true;
    for_each_accepted_row(paths, model.cols, [&](const std::vector<double>& x) {
        spca::whiten(model, x.data(), 1, model.cols, whitened.data(), rank);
        spca::reconstruct(model, whitened.data(), 1, rank,
                          reconstructed.data(), model.cols);
        if (!first_row) out << ',';
        first_row = false;
        print_sequence(out, reconstructed.begin(), reconstructed.end());
    });
    out << ']';
}

void emit_whiten_gradient(std::ostream& out, const spca::Model& model,
                          const std::vector<std::string>& paths,
                          const std::string& gradient_path) {
    const std::size_t rank = model.rank();
    GradientReader gradients(gradient_path, rank, true);
    std::vector<double> grow;
    std::vector<double> grad_input(model.cols);
    out << ",\n\"whiten_gradient\":[";
    bool first_row = true;
    for_each_accepted_row(paths, model.cols, [&](const std::vector<double>&) {
        gradients.next(grow);
        spca::backward_whiten(model, grow.data(), 1, rank, grad_input.data(),
                              model.cols);
        if (!first_row) out << ',';
        first_row = false;
        print_sequence(out, grad_input.begin(), grad_input.end());
    });
    gradients.finish();
    out << ']';
}

void emit_reconstruction_gradient(std::ostream& out, const spca::Model& model,
                                  const std::vector<std::string>& paths,
                                  const std::string& gradient_path) {
    GradientReader gradients(gradient_path, model.cols, true);
    std::vector<double> grow;
    std::vector<double> grad_input(model.cols);
    out << ",\n\"reconstruction_gradient\":[";
    bool first_row = true;
    for_each_accepted_row(paths, model.cols, [&](const std::vector<double>&) {
        gradients.next(grow);
        spca::backward_reconstruct(model, grow.data(), 1, model.cols,
                                   grad_input.data(), model.cols);
        if (!first_row) out << ',';
        first_row = false;
        print_sequence(out, grad_input.begin(), grad_input.end());
    });
    gradients.finish();
    out << ']';
}

void write_json(std::ostream& out, const spca::Model& model,
                const std::vector<std::string>& paths,
                const Options& options, std::uint64_t rejected_rows) {
    out << std::setprecision(17);
    out << "{\n\"rows\":" << model.rows << ",\n\"cols\":" << model.cols
        << ",\n\"rejected_rows\":" << rejected_rows
        << ",\n\"rank\":" << model.rank()
        << ",\n\"components_requested\":" << options.config.components
        << ",\n\"max_nonzero_fraction\":"
        << options.config.max_nonzero_fraction
        << ",\n\"direction_id\":";
    print_string(out, model.direction_id);
    out << ",\n\"reconstruction_id\":";
    print_string(out, model.reconstruction_id);
    out << ",\n\"component_direction_ids\":[";
    for (std::size_t c = 0; c < model.rank(); ++c) {
        if (c != 0) out << ',';
        print_string(out, model.components[c].direction_id);
    }
    out << "],\n\"support\":[";
    for (std::size_t c = 0; c < model.rank(); ++c) {
        if (c != 0) out << ',';
        print_sequence(out, model.components[c].support.begin(),
                       model.components[c].support.end());
    }
    out << "],\n\"eigenvalues\":[";
    for (std::size_t c = 0; c < model.rank(); ++c) {
        if (c != 0) out << ',';
        print_number(out, model.components[c].eigenvalue);
    }
    out << "],\n\"explained_variance\":[";
    for (std::size_t c = 0; c < model.rank(); ++c) {
        if (c != 0) out << ',';
        print_number(out, model.components[c].explained_variance);
    }
    out << "],\n\"explained_ratio\":[";
    for (std::size_t c = 0; c < model.rank(); ++c) {
        if (c != 0) out << ',';
        print_number(out, model.components[c].explained_ratio);
    }
    out << "],\n\"total_variance\":";
    print_number(out, model.total_variance);
    out << ",\n\"original_total_variance\":";
    print_number(out, model.original_total_variance);
    out << ",\n\"retained_variance\":";
    print_number(out, model.retained_variance);
    out << ",\n\"tail_variance\":";
    print_number(out, model.tail_variance);
    out << ",\n\"retained_ratio\":";
    print_number(out, model.retained_ratio);
    out << ",\n\"active\":";
    print_sequence(out, model.active.begin(), model.active.end());
    out << ",\n\"feature_variance\":";
    print_sequence(out, model.feature_variance.begin(),
                   model.feature_variance.end());
    out << ",\n\"loadings\":[";
    for (std::size_t c = 0; c < model.rank(); ++c) {
        if (c != 0) out << ',';
        print_sequence(out, model.components[c].loadings.begin(),
                       model.components[c].loadings.end());
    }
    out << "],\n\"direction\":[";
    for (std::size_t c = 0; c < model.rank(); ++c) {
        if (c != 0) out << ',';
        print_sequence(out, model.components[c].direction.begin(),
                       model.components[c].direction.end());
    }
    out << ']';
    emit_whitened(out, model, paths);
    emit_reconstructed(out, model, paths);
    emit_whiten_gradient(out, model, paths, options.gradient_file);
    emit_reconstruction_gradient(out, model, paths,
                                 options.reconstruction_gradient_file);
    out << "\n}\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        std::size_t cols = 0;
        std::uint64_t rejected_rows = 0;
        const spca::Summary summary =
            summarize_shards(options.inputs, cols, rejected_rows);
        const spca::Model model = spca::fit(summary, options.config);
        if (options.output_file.empty()) {
            write_json(std::cout, model, options.inputs, options, rejected_rows);
        } else {
            std::ofstream output(options.output_file);
            if (!output) {
                throw std::runtime_error("cannot open output " +
                                         options.output_file);
            }
            write_json(output, model, options.inputs, options, rejected_rows);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "spca: " << error.what() << '\n';
        usage(std::cerr);
        return 2;
    }
}
