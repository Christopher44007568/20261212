#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cumulative_link {

using LevelId = std::int64_t;

enum class LinkFunction {
    Logit,
    Probit,
    Cauchit,
    Cloglog,
};

LinkFunction parse_link(const std::string& name);
std::string link_name(LinkFunction link);

class Error : public std::runtime_error {
public:
    explicit Error(const std::string& message) : std::runtime_error(message) {}
};

class InputError : public Error {
public:
    explicit InputError(const std::string& message) : Error(message) {}
};

class LevelError : public Error {
public:
    explicit LevelError(const std::string& message) : Error(message) {}
};

class ProbabilityOrderError : public Error {
public:
    explicit ProbabilityOrderError(const std::string& message) : Error(message) {}
};

class CheckpointError : public Error {
public:
    explicit CheckpointError(const std::string& message) : Error(message) {}
};

// The level universe is part of the model identity.  Ordinals are the sorted
// positions of the declared labels, so an empty or absent label still owns its
// position and its adjacent threshold identities.
class LevelUniverse {
public:
    explicit LevelUniverse(std::vector<LevelId> level_ids);

    const std::vector<LevelId>& ids() const noexcept { return ids_; }
    std::size_t size() const noexcept { return ids_.size(); }
    std::size_t threshold_count() const noexcept;
    bool contains(LevelId level) const noexcept;
    std::size_t ordinal(LevelId level) const;
    const std::string& level_id(std::size_t ordinal) const;
    std::string threshold_id(std::size_t threshold_index) const;

private:
    std::vector<LevelId> ids_;
    std::vector<std::string> level_ids_;
};

struct Model {
    LinkFunction link = LinkFunction::Logit;
    LevelUniverse levels;
    std::vector<double> beta;
    std::vector<double> thresholds;

    Model(LevelUniverse levels, std::size_t feature_dim,
          LinkFunction link = LinkFunction::Logit);

    std::size_t feature_dim() const noexcept { return beta.size(); }
    std::size_t level_count() const noexcept { return levels.size(); }
    std::size_t threshold_count() const noexcept { return thresholds.size(); }
    void validate() const;
};

struct Observation {
    LevelId level = 0;
    std::vector<double> features;
    double weight = 1.0;
    // Identity is informational only.  Repeated observations are never
    // deduplicated, even when this field or every numeric field is equal.
    std::string sample_id;
};

struct BatchOptions {
    bool keep_outputs = true;
    bool keep_sample_losses = true;
};

struct BatchResult {
    std::vector<LevelId> level_ids;
    std::vector<std::string> threshold_ids;
    std::vector<double> thresholds;

    std::uint64_t observation_count = 0;
    std::uint64_t positive_weight_count = 0;
    std::uint64_t zero_weight_count = 0;
    std::size_t empty_level_count = 0;
    double weight_sum = 0.0;
    double loss_sum = 0.0;
    double loss_mean = 0.0;

    std::vector<std::uint64_t> level_counts;
    std::vector<double> level_weights;
    std::vector<double> grad_beta_sum;
    std::vector<double> grad_beta_mean;
    std::vector<double> grad_thresholds_sum;
    std::vector<double> grad_thresholds_mean;

    // Row-major [observation, level].  cumulative[i, K-1] is exactly 1.
    std::vector<double> cumulative;
    std::vector<double> class_probability;
    std::vector<double> sample_loss;
    bool probability_order_verified = true;
};

BatchResult evaluate_batch(const Model& model,
                           const std::vector<Observation>& observations,
                           const BatchOptions& options = {});

struct TrainerConfig {
    double learning_rate = 0.1;
    double l2_beta = 0.0;
    bool normalize_by_weight = true;
    double minimum_learning_rate = 1.0e-12;
};

struct Shard {
    std::string shard_id;
    std::vector<Observation> observations;
};

struct StepResult {
    std::uint64_t step = 0;
    std::uint64_t observations = 0;
    std::uint64_t shards = 0;
    std::uint64_t empty_shards = 0;
    double weight_sum = 0.0;
    double loss_sum = 0.0;
    double loss_mean = 0.0;
    std::vector<double> grad_beta_sum;
    std::vector<double> grad_beta_mean;
    std::vector<double> grad_thresholds_sum;
    std::vector<double> grad_thresholds_mean;
    std::vector<std::uint64_t> level_counts;
    std::vector<double> level_weights;
    std::vector<LevelId> level_ids;
    std::size_t empty_level_count = 0;
    std::vector<std::string> threshold_ids;
    std::vector<double> thresholds;
    Model model;
    bool probability_order_verified = true;

    explicit StepResult(Model model_value) : model(std::move(model_value)) {}
};

class Trainer {
public:
    explicit Trainer(Model model, const TrainerConfig& config = {});

    const Model& model() const noexcept { return model_; }
    const TrainerConfig& config() const noexcept { return config_; }
    std::uint64_t step_number() const noexcept { return step_number_; }

    // The shard is evaluated exactly once.  Its per-observation output is
    // returned to the caller, while only O(D + K) sufficient statistics stay
    // in the trainer.  Reusing a shard id inside the same staged step is
    // rejected rather than silently counting its samples twice.
    BatchResult add_shard(const Shard& shard, const BatchOptions& options = {});
    StepResult step();

    std::string checkpoint() const;
    static Trainer from_checkpoint(const std::string& text);
    void save_checkpoint(const std::string& path) const;
    static Trainer load_checkpoint(const std::string& path);

    std::size_t staged_shard_count() const noexcept { return shard_ids_.size(); }
    std::size_t state_bytes() const;

private:
    struct Accumulator {
        std::uint64_t observations = 0;
        std::uint64_t positive_weight_count = 0;
        std::uint64_t zero_weight_count = 0;
        std::uint64_t empty_shards = 0;
        long double weight_sum = 0.0L;
        long double loss_sum = 0.0L;
        std::vector<std::uint64_t> level_counts;
        std::vector<long double> level_weights;
        std::vector<long double> grad_beta;
        std::vector<long double> grad_thresholds;
        bool probability_order_verified = true;
    };

    struct CheckpointData {
        Model model;
        TrainerConfig config;
        std::uint64_t step_number = 0;
        Accumulator accumulator;
        std::vector<std::string> shard_ids;
    };

    explicit Trainer(CheckpointData data);
    void merge(const BatchResult& result);
    void validate_accumulator() const;
    void reset_accumulator();
    StepResult snapshot_step() const;
    void update_model(const std::vector<long double>& grad_beta,
                      const std::vector<long double>& grad_thresholds);

    Model model_;
    TrainerConfig config_;
    std::uint64_t step_number_ = 0;
    Accumulator accumulator_;
    std::vector<std::string> shard_ids_;
};

}  // namespace cumulative_link
