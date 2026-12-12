#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace gmm {

struct Component {
    std::string id;
    long double weight = 0.0L;
    std::vector<long double> mean;
    std::vector<long double> covariance; // row-major d*d
};

struct Sample {
    std::string id;
    std::vector<long double> x;
};

struct Model {
    std::size_t dim = 0;
    std::vector<Component> components;
    long double covariance_floor = 1e-300L;
};

struct ComponentStats {
    long double n = 0.0L;
    std::vector<long double> sum_x;
    std::vector<long double> sum_xx;
};

struct ComponentView {
    std::string id;
    long double weight = 0.0L;
    std::vector<long double> mean;
    std::vector<long double> covariance;
    ComponentStats stats;
    bool empty = true;
    bool recovered = false;
    std::uint64_t nonempty_updates = 0;
};

struct Metrics {
    std::uint64_t sample_count = 0;
    std::uint64_t component_count = 0;
    std::uint64_t pair_count = 0;
    std::uint64_t responsibility_bytes = 0;
    std::uint64_t scratch_bytes = 0;
    double scratch_ratio = 0.0;
    double elapsed_seconds = 0.0;
    double pairs_per_second = 0.0;
    long double responsibility_mass = 0.0L;
};

struct EStepResult {
    std::size_t sample_count = 0;
    std::size_t component_count = 0;
    std::size_t dim = 0;
    std::vector<std::string> sample_ids;
    std::vector<std::string> component_ids;
    std::vector<double> responsibilities; // n*k, row-major
    std::vector<std::uint32_t> assignments;
    std::vector<ComponentView> components;
    long double log_likelihood = 0.0L;
    Metrics metrics;
};

struct ShardResult {
    std::string shard_id;
    EStepResult result;
};

enum class EmptyPolicy {
    Freeze,       // keep prior weight/mean/covariance, clear stats
    FloorWeight   // same, but empty weight is raised to empty_weight_floor
};

struct UpdateOptions {
    EmptyPolicy empty_policy = EmptyPolicy::Freeze;
    long double empty_weight_floor = 0.0L;
    long double covariance_floor = 1e-300L;
    std::size_t max_iterations = 1;
};

struct UpdateStep {
    std::size_t iteration = 0;
    EStepResult estep;
    Model model_after;
    std::vector<std::string> component_ids;
    std::vector<double> weights_after;
    long double log_likelihood = 0.0L;
};

struct Trajectory {
    Model initial_model;
    std::vector<UpdateStep> steps;
    EStepResult final_estep;
    Model final_model;
};

class GmmError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

Model normalize_model(const Model& model);

EStepResult e_step(const Model& model, const std::vector<Sample>& samples);

std::vector<ShardResult> e_step_shards(
    const Model& model,
    const std::vector<std::string>& shard_ids,
    const std::vector<std::vector<Sample>>& samples);

EStepResult merge_shards(const std::vector<ShardResult>& shards);

Model update_model(
    const Model& model,
    const EStepResult& estep,
    EmptyPolicy policy,
    long double empty_weight_floor,
    long double covariance_floor);

Trajectory run_em(
    const Model& model,
    const std::vector<Sample>& samples,
    const UpdateOptions& options);

} // namespace gmm
