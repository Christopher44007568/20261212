#include "poisson_stream/poisson.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>
#include <unordered_map>

namespace poisson_stream {
namespace {

std::string hex_encode(const std::string& input) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string output;
    output.reserve(input.size() * 2);
    for (const unsigned char byte : input) {
        output.push_back(digits[byte >> 4]);
        output.push_back(digits[byte & 15]);
    }
    return output;
}

std::string hex_decode(const std::string& input) {
    if (input.size() % 2 != 0) {
        throw PoissonError("invalid checkpoint string encoding");
    }
    auto nibble = [](char character) -> unsigned {
        if (character >= '0' && character <= '9') return character - '0';
        if (character >= 'a' && character <= 'f') return character - 'a' + 10;
        if (character >= 'A' && character <= 'F') return character - 'A' + 10;
        throw PoissonError("invalid checkpoint string encoding");
    };
    std::string output;
    output.reserve(input.size() / 2);
    for (std::size_t i = 0; i < input.size(); i += 2) {
        output.push_back(static_cast<char>((nibble(input[i]) << 4) |
                                           nibble(input[i + 1])));
    }
    return output;
}

std::string hex_real(Real value) {
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    stream << std::hexfloat << value;
    return stream.str();
}

std::string hex_vector(const std::vector<Real>& values) {
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    for (const Real value : values) {
        stream << ' ' << hex_real(value);
    }
    return stream.str();
}

std::vector<Real> parse_hex_vector(const std::string& text) {
    std::istringstream stream(text);
    stream.imbue(std::locale::classic());
    std::vector<Real> values;
    std::string token;
    while (stream >> token) values.push_back(parse_real(token));
    return values;
}

std::uint64_t checksum(const std::string& payload) {
    std::uint64_t value = 1469598103934665603ULL;
    for (const unsigned char byte : payload) {
        value ^= byte;
        value *= 1099511628211ULL;
    }
    return value;
}

std::string hex_u64(std::uint64_t value) {
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    stream << std::hex << value;
    return stream.str();
}

std::uint64_t parse_u64(const std::string& text) {
    std::size_t consumed = 0;
    const unsigned long long value = std::stoull(text, &consumed, 10);
    if (consumed != text.size()) throw PoissonError("invalid checkpoint integer");
    return static_cast<std::uint64_t>(value);
}

std::uint64_t parse_hex_u64(const std::string& text) {
    std::size_t consumed = 0;
    const unsigned long long value = std::stoull(text, &consumed, 16);
    if (consumed != text.size()) throw PoissonError("invalid checkpoint integer");
    return static_cast<std::uint64_t>(value);
}

std::unordered_map<std::string, std::string> parse_payload(
    const std::string& checkpoint_text) {
    std::istringstream stream(checkpoint_text);
    std::string line;
    if (!std::getline(stream, line) ||
        line != "poisson-stream.checkpoint.v1") {
        throw PoissonError("unsupported checkpoint format");
    }
    std::unordered_map<std::string, std::string> fields;
    std::vector<std::string> shard_lines;
    bool ended = false;
    while (std::getline(stream, line)) {
        if (line == "END") {
            ended = true;
            break;
        }
        const std::size_t equals = line.find('=');
        if (equals == std::string::npos) {
            throw PoissonError("malformed checkpoint line");
        }
        const std::string key = line.substr(0, equals);
        const std::string value = line.substr(equals + 1);
        if (key == "shard") {
            shard_lines.push_back(value);
        } else if (!fields.emplace(key, value).second) {
            throw PoissonError("duplicate checkpoint field: " + key);
        }
    }
    if (!ended) throw PoissonError("checkpoint is truncated");
    return fields;
}

}  // namespace

std::string Trainer::checkpoint() const {
    std::ostringstream payload;
    payload.imbue(std::locale::classic());
    payload << "poisson-stream.checkpoint.v1\n";
    payload << "dim=" << model_.dim() << '\n';
    payload << "update_number=" << update_number_ << '\n';
    payload << "pending_update_number=" << pending_update_number_ << '\n';
    payload << "learning_rate=" << hex_real(config_.learning_rate) << '\n';
    payload << "l2=" << hex_real(config_.l2) << '\n';
    payload << "mean_gradient=" << (config_.mean_gradient ? 1 : 0) << '\n';
    payload << "reject_zero_exposure_positive_count="
            << (config_.reject_zero_exposure_positive_count ? 1 : 0) << '\n';
    payload << "reject_any_zero_exposure="
            << (config_.reject_any_zero_exposure ? 1 : 0) << '\n';
    payload << "beta_hex=" << hex_vector(model_.beta) << '\n';
    payload << "pending_rows=" << pending_.rows << '\n';
    payload << "pending_effective_rows=" << pending_.effective_rows << '\n';
    payload << "pending_zero_events=" << pending_.zero_events << '\n';
    payload << "pending_zero_exposure=" << pending_.zero_exposure << '\n';
    payload << "pending_count_sum=" << hex_real(pending_.count_sum) << '\n';
    payload << "pending_exposure_sum=" << hex_real(pending_.exposure_sum)
            << '\n';
    payload << "pending_log_likelihood=" << hex_real(pending_.log_likelihood)
            << '\n';
    payload << "pending_gradient_hex=" << hex_vector(pending_.gradient)
            << '\n';
    payload << "pending_fingerprint_sum="
            << hex_u64(pending_.fingerprint_sum) << '\n';
    payload << "pending_fingerprint_xor="
            << hex_u64(pending_.fingerprint_xor) << '\n';
    payload << "pending_shard_count=" << pending_shard_ids_.size() << '\n';
    for (const std::string& id : pending_shard_ids_) {
        payload << "shard=" << hex_encode(id) << '\n';
    }
    payload << "committed_filter_hex=";
    for (const std::uint64_t word : committed_shard_filter_) {
        payload << ' ' << hex_u64(word);
    }
    payload << '\n';
    const std::string body = payload.str();
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output << body;
    output << "checksum=" << hex_u64(checksum(body)) << '\n';
    output << "END\n";
    return output.str();
}

Trainer Trainer::from_checkpoint(const std::string& checkpoint) {
    const std::size_t checksum_position = checkpoint.rfind("checksum=");
    const std::size_t end_position = checkpoint.rfind("END");
    if (checksum_position == std::string::npos ||
        end_position == std::string::npos ||
        checksum_position > end_position) {
        throw PoissonError("checkpoint has no checksum");
    }
    const std::string body = checkpoint.substr(0, checksum_position);
    const std::size_t checksum_end = checkpoint.find('\n', checksum_position);
    if (checksum_end == std::string::npos) {
        throw PoissonError("checkpoint checksum is truncated");
    }
    const std::string expected_text =
        checkpoint.substr(checksum_position + 9,
                          checksum_end - checksum_position - 9);
    std::istringstream checksum_stream(expected_text);
    std::uint64_t expected = 0;
    checksum_stream >> std::hex >> expected;
    if (!checksum_stream || checksum_stream.peek() != EOF ||
        checksum(body) != expected) {
        throw PoissonError("checkpoint checksum mismatch");
    }

    const auto fields = parse_payload(checkpoint);
    auto required = [&fields](const std::string& key) -> const std::string& {
        const auto found = fields.find(key);
        if (found == fields.end()) {
            throw PoissonError("checkpoint is missing field: " + key);
        }
        return found->second;
    };
    const std::size_t dim =
        static_cast<std::size_t>(parse_u64(required("dim")));
    TrainerConfig config;
    config.learning_rate = parse_real(required("learning_rate"));
    config.l2 = parse_real(required("l2"));
    config.mean_gradient = parse_u64(required("mean_gradient")) != 0;
    config.reject_zero_exposure_positive_count =
        parse_u64(required("reject_zero_exposure_positive_count")) != 0;
    config.reject_any_zero_exposure =
        parse_u64(required("reject_any_zero_exposure")) != 0;
    Model model(parse_hex_vector(required("beta_hex")));
    if (model.dim() != dim) {
        throw PoissonError("checkpoint dimension does not match beta");
    }
    Trainer trainer(std::move(model), config);
    trainer.update_number_ = parse_u64(required("update_number"));
    trainer.pending_update_number_ =
        parse_u64(required("pending_update_number"));
    trainer.pending_.rows = parse_u64(required("pending_rows"));
    trainer.pending_.effective_rows =
        parse_u64(required("pending_effective_rows"));
    trainer.pending_.zero_events =
        parse_u64(required("pending_zero_events"));
    trainer.pending_.zero_exposure =
        parse_u64(required("pending_zero_exposure"));
    trainer.pending_.count_sum = parse_real(required("pending_count_sum"));
    trainer.pending_.exposure_sum =
        parse_real(required("pending_exposure_sum"));
    trainer.pending_.log_likelihood =
        parse_real(required("pending_log_likelihood"));
    trainer.pending_.gradient =
        parse_hex_vector(required("pending_gradient_hex"));
    if (trainer.pending_.gradient.size() != dim) {
        throw PoissonError("checkpoint gradient dimension mismatch");
    }
    trainer.pending_.fingerprint_sum =
        parse_hex_u64(required("pending_fingerprint_sum"));
    trainer.pending_.fingerprint_xor =
        parse_hex_u64(required("pending_fingerprint_xor"));

    std::istringstream lines(checkpoint);
    std::string line;
    while (std::getline(lines, line)) {
        if (line.rfind("shard=", 0) == 0) {
            trainer.pending_shard_ids_.push_back(
                hex_decode(line.substr(6)));
        }
    }
    if (trainer.pending_shard_ids_.size() !=
            parse_u64(required("pending_shard_count"))) {
        throw PoissonError("checkpoint shard count mismatch");
    }
    const auto filter_fields = fields.find("committed_filter_hex");
    if (filter_fields != fields.end()) {
        std::istringstream filter_stream(filter_fields->second);
        for (std::size_t i = 0; i < trainer.committed_shard_filter_.size();
             ++i) {
            std::string token;
            if (!(filter_stream >> token)) {
                throw PoissonError("checkpoint replay filter is truncated");
            }
            trainer.committed_shard_filter_[i] = parse_hex_u64(token);
        }
        std::string extra;
        if (filter_stream >> extra) {
            throw PoissonError("checkpoint replay filter has extra words");
        }
    }
    return trainer;
}

void Trainer::save_checkpoint(const std::string& path) const {
    const std::string temporary = path + ".tmp";
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output) throw PoissonError("cannot open checkpoint for writing");
        const std::string text = checkpoint();
        output.write(text.data(), static_cast<std::streamsize>(text.size()));
        if (!output) throw PoissonError("cannot write checkpoint");
    }
    std::error_code error;
    std::filesystem::rename(temporary, path, error);
    if (error) {
        std::remove(temporary.c_str());
        throw PoissonError("cannot replace checkpoint: " + error.message());
    }
}

Trainer Trainer::load_checkpoint(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw PoissonError("cannot open checkpoint: " + path);
    std::ostringstream contents;
    contents << input.rdbuf();
    return from_checkpoint(contents.str());
}

}  // namespace poisson_stream
