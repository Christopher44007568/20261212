#include "cumulative_link/ordinal.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using cumulative_link::BatchOptions;
using cumulative_link::BatchResult;
using cumulative_link::LevelId;
using cumulative_link::Model;
using cumulative_link::Observation;
using cumulative_link::Shard;
using cumulative_link::StepResult;
using cumulative_link::Trainer;
using cumulative_link::TrainerConfig;

struct Options {
    std::vector<LevelId> levels;
    std::size_t dim = 0;
    std::string link = "logit";
    std::vector<double> beta;
    std::vector<double> thresholds;
    std::string input;
    std::string output;
    std::string shard_id = "cli-shard";
    std::string checkpoint_in;
    std::string checkpoint_out;
    double learning_rate = 0.1;
    double l2_beta = 0.0;
    bool run_step = false;
    bool keep_matrices = true;
};

std::vector<std::string> split(const std::string& text, char delimiter) {
    std::vector<std::string> parts;
    std::string part;
    std::istringstream input(text);
    while (std::getline(input, part, delimiter)) {
        if (!part.empty()) parts.push_back(part);
    }
    if (!text.empty() && text.back() == delimiter) parts.emplace_back();
    return parts;
}

std::vector<LevelId> parse_levels(const std::string& text) {
    std::vector<LevelId> values;
    for (const std::string& part : split(text, ',')) {
        std::size_t used = 0;
        const long long value = std::stoll(part, &used, 10);
        if (used != part.size()) throw cumulative_link::InputError("bad level: " + part);
        values.push_back(static_cast<LevelId>(value));
    }
    return values;
}

std::vector<double> parse_reals(const std::string& text) {
    std::vector<double> values;
    for (const std::string& part : split(text, ',')) {
        std::size_t used = 0;
        const double value = std::stod(part, &used);
        if (used != part.size() || !std::isfinite(value)) {
            throw cumulative_link::InputError("bad real: " + part);
        }
        values.push_back(value);
    }
    return values;
}

std::string usage() {
    return
        "usage: ordinal-train --levels 0,1,2 --dim D [options]\n"
        "  --input FILE          whitespace table: level x0 .. xD-1 [weight]\n"
        "  --output FILE         JSON destination (default stdout)\n"
        "  --link NAME           logit | probit | cauchit | cloglog\n"
        "  --beta v,v           initial beta\n"
        "  --thresholds v,v     initial ordered thresholds\n"
        "  --step               stage one shard and apply a training step\n"
        "  --shard-id ID        id of the staged shard\n"
        "  --learning-rate X    default 0.1\n"
        "  --l2 X               beta L2 penalty, default 0\n"
        "  --checkpoint-in F    restore a partial training step\n"
        "  --checkpoint-out F   save state after the operation\n"
        "  --no-matrices        omit per-observation probability rows\n";
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) throw cumulative_link::InputError("missing value for " + name);
            return argv[++i];
        };
        if (arg == "--levels") options.levels = parse_levels(need(arg));
        else if (arg == "--dim") options.dim = static_cast<std::size_t>(std::stoull(need(arg)));
        else if (arg == "--link") options.link = need(arg);
        else if (arg == "--beta") options.beta = parse_reals(need(arg));
        else if (arg == "--thresholds") options.thresholds = parse_reals(need(arg));
        else if (arg == "--input") options.input = need(arg);
        else if (arg == "--output") options.output = need(arg);
        else if (arg == "--shard-id") options.shard_id = need(arg);
        else if (arg == "--checkpoint-in") options.checkpoint_in = need(arg);
        else if (arg == "--checkpoint-out") options.checkpoint_out = need(arg);
        else if (arg == "--learning-rate") options.learning_rate = std::stod(need(arg));
        else if (arg == "--l2") options.l2_beta = std::stod(need(arg));
        else if (arg == "--step") options.run_step = true;
        else if (arg == "--no-matrices") options.keep_matrices = false;
        else if (arg == "--help" || arg == "-h") {
            std::cout << usage();
            std::exit(0);
        } else {
            throw cumulative_link::InputError("unknown option: " + arg);
        }
    }
    return options;
}

std::vector<Observation> read_observations(const Options& options,
                                           std::size_t feature_dim) {
    std::ifstream file;
    std::istream* input = &std::cin;
    if (!options.input.empty()) {
        file.open(options.input);
        if (!file) throw cumulative_link::InputError("cannot open input: " + options.input);
        input = &file;
    }
    std::vector<Observation> observations;
    std::string line;
    std::uint64_t line_number = 0;
    while (std::getline(*input, line)) {
        ++line_number;
        const std::size_t comment = line.find('#');
        if (comment != std::string::npos) line.erase(comment);
        std::istringstream row(line);
        std::vector<std::string> fields;
        std::string field;
        while (row >> field) fields.push_back(field);
        if (fields.empty()) continue;
        if (fields.size() != feature_dim + 1 &&
            fields.size() != feature_dim + 2) {
            throw cumulative_link::InputError(
                "line " + std::to_string(line_number) +
                ": expected level + dim features + optional weight");
        }
        Observation observation;
        try {
            observation.level = std::stoll(fields[0]);
            observation.features.resize(feature_dim);
            for (std::size_t d = 0; d < feature_dim; ++d) {
                observation.features[d] = std::stod(fields[d + 1]);
            }
            if (fields.size() == feature_dim + 2) {
                observation.weight = std::stod(fields.back());
            }
        } catch (const std::exception&) {
            throw cumulative_link::InputError(
                "line " + std::to_string(line_number) + ": invalid numeric field");
        }
        observations.push_back(std::move(observation));
    }
    return observations;
}

void json_number(std::ostream& out, double value) {
    out << std::setprecision(17) << value;
}

template <typename T>
void json_vector(std::ostream& out, const std::vector<T>& values) {
    out << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        if constexpr (std::is_same_v<T, std::string>) {
            out << '"';
            for (char c : values[i]) {
                if (c == '"' || c == '\\') out << '\\';
                out << c;
            }
            out << '"';
        } else if constexpr (std::is_floating_point_v<T>) {
            json_number(out, values[i]);
        } else {
            out << values[i];
        }
    }
    out << ']';
}

void json_matrices(std::ostream& out, const BatchResult& batch,
                   std::size_t level_count, bool include) {
    out << ",\"cumulative\":";
    if (!include) {
        out << "null";
        return;
    }
    out << '[';
    for (std::size_t i = 0; i < batch.observation_count; ++i) {
        if (i) out << ',';
        out << '[';
        for (std::size_t k = 0; k < level_count; ++k) {
            if (k) out << ',';
            json_number(out, batch.cumulative[i * level_count + k]);
        }
        out << ']';
    }
    out << "],\"class_probability\":[";
    for (std::size_t i = 0; i < batch.observation_count; ++i) {
        if (i) out << ',';
        out << '[';
        for (std::size_t k = 0; k < level_count; ++k) {
            if (k) out << ',';
            json_number(out, batch.class_probability[i * level_count + k]);
        }
        out << ']';
    }
    out << ']';
}

void write_batch_json(std::ostream& out, const BatchResult& batch,
                      const Model& model, bool include_matrices) {
    out << '{';
    out << "\"schema\":\"cumulative_link.batch.v1\",";
    out << "\"link\":\"" << cumulative_link::link_name(model.link) << "\",";
    out << "\"levels\":";
    json_vector(out, batch.level_ids);
    out << ",\"thresholds\":";
    json_vector(out, batch.thresholds);
    out << ",\"threshold_ids\":";
    json_vector(out, batch.threshold_ids);
    out << ",\"observation_count\":" << batch.observation_count;
    out << ",\"positive_weight_count\":" << batch.positive_weight_count;
    out << ",\"zero_weight_count\":" << batch.zero_weight_count;
    out << ",\"empty_level_count\":" << batch.empty_level_count;
    out << ",\"weight_sum\":";
    json_number(out, batch.weight_sum);
    out << ",\"loss_sum\":";
    json_number(out, batch.loss_sum);
    out << ",\"loss_mean\":";
    json_number(out, batch.loss_mean);
    out << ",\"grad_beta_sum\":";
    json_vector(out, batch.grad_beta_sum);
    out << ",\"grad_beta_mean\":";
    json_vector(out, batch.grad_beta_mean);
    out << ",\"grad_thresholds_sum\":";
    json_vector(out, batch.grad_thresholds_sum);
    out << ",\"grad_thresholds_mean\":";
    json_vector(out, batch.grad_thresholds_mean);
    out << ",\"level_counts\":";
    json_vector(out, batch.level_counts);
    out << ",\"level_weights\":";
    json_vector(out, batch.level_weights);
    out << ",\"probability_order_verified\":"
        << (batch.probability_order_verified ? "true" : "false");
    json_matrices(out, batch, model.level_count(), include_matrices);
    out << ",\"sample_loss\":";
    json_vector(out, batch.sample_loss);
    out << "}\n";
}

void write_step_json(std::ostream& out, const StepResult& step,
                     const BatchResult& batch, bool include_matrices) {
    out << '{';
    out << "\"schema\":\"cumulative_link.step.v1\",";
    out << "\"link\":\"" << cumulative_link::link_name(step.model.link) << "\",";
    out << "\"step\":" << step.step;
    out << ",\"observations\":" << step.observations;
    out << ",\"shards\":" << step.shards;
    out << ",\"empty_shards\":" << step.empty_shards;
    out << ",\"weight_sum\":";
    json_number(out, step.weight_sum);
    out << ",\"loss_sum\":";
    json_number(out, step.loss_sum);
    out << ",\"loss_mean\":";
    json_number(out, step.loss_mean);
    out << ",\"grad_beta_sum\":";
    json_vector(out, step.grad_beta_sum);
    out << ",\"grad_beta_mean\":";
    json_vector(out, step.grad_beta_mean);
    out << ",\"grad_thresholds_sum\":";
    json_vector(out, step.grad_thresholds_sum);
    out << ",\"grad_thresholds_mean\":";
    json_vector(out, step.grad_thresholds_mean);
    out << ",\"level_counts\":";
    json_vector(out, step.level_counts);
    out << ",\"level_weights\":";
    json_vector(out, step.level_weights);
    out << ",\"levels\":";
    json_vector(out, step.level_ids);
    out << ",\"empty_level_count\":" << step.empty_level_count;
    out << ",\"thresholds\":";
    json_vector(out, step.thresholds);
    out << ",\"threshold_ids\":";
    json_vector(out, step.threshold_ids);
    out << ",\"beta\":";
    json_vector(out, step.model.beta);
    out << ",\"probability_order_verified\":"
        << (step.probability_order_verified ? "true" : "false");
    json_matrices(out, batch, step.model.level_count(), include_matrices);
    out << ",\"sample_loss\":";
    json_vector(out, batch.sample_loss);
    out << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        Trainer trainer = [&]() -> Trainer {
            if (!options.checkpoint_in.empty()) {
                return Trainer::load_checkpoint(options.checkpoint_in);
            }
            if (options.levels.empty()) {
                throw cumulative_link::InputError("--levels is required");
            }
            if (options.dim == 0) {
                throw cumulative_link::InputError("--dim is required");
            }
            Model model(cumulative_link::LevelUniverse(options.levels),
                        options.dim,
                        cumulative_link::parse_link(options.link));
            if (!options.beta.empty()) model.beta = options.beta;
            if (!options.thresholds.empty()) model.thresholds = options.thresholds;
            TrainerConfig config;
            config.learning_rate = options.learning_rate;
            config.l2_beta = options.l2_beta;
            return Trainer(std::move(model), config);
        }();

        if (options.input.empty()) {
            throw cumulative_link::InputError("--input is required");
        }
        Shard shard;
        shard.shard_id = options.shard_id;
        shard.observations =
            read_observations(options, trainer.model().feature_dim());
        BatchOptions batch_options;
        batch_options.keep_outputs = options.keep_matrices;
        BatchResult batch = trainer.add_shard(shard, batch_options);
        StepResult step(trainer.model());
        if (options.run_step) step = trainer.step();
        if (!options.checkpoint_out.empty()) {
            trainer.save_checkpoint(options.checkpoint_out);
        }

        std::ofstream file;
        std::ostream* output = &std::cout;
        if (!options.output.empty()) {
            file.open(options.output);
            if (!file) throw cumulative_link::InputError("cannot open output: " + options.output);
            output = &file;
        }
        if (options.run_step) {
            write_step_json(*output, step, batch, options.keep_matrices);
        } else {
            write_batch_json(*output, batch, trainer.model(), options.keep_matrices);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ordinal-train: " << error.what() << "\n";
        return 1;
    }
}
