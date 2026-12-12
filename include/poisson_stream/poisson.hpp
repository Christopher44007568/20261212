#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace poisson_stream {

using Real = long double;

struct PoissonError : std::runtime_error {
    explicit PoissonError(const std::string& message) : std::runtime_error(message) {}
};

struct OffsetIntegrityError : PoissonError {
    explicit OffsetIntegrityError(const std::string& message) : PoissonError(message) {}
};

struct ReplayError : PoissonError {
    explicit ReplayError(const std::string& message) : PoissonError(message) {}
};

struct Model {
    explicit Model(std::size_t dim = 0);
    explicit Model(std::vector<Real> beta_values);

    std::size_t dim() const { return beta.size(); }

    std::vector<Real> beta;
};

struct Observation {
    std::string id;
    Real count = 0.0L;
    Real exposure = 0.0L;
    std::vector<Real> features;
    // Optional explicit log-offset. When finite it is cross-checked against
    // exposure; when exposure is missing it is used as the source of truth.
    Real offset = 0.0L;
    bool has_offset = false;
};

struct Shard {
    std::string shard_id;
    std::vector<Observation> observations;
    // Optional expected update number. 0 means unspecified.
    std::uint64_t update_number = 0;
    // Optional fingerprint supplied by an upstream transport. Empty means the
    // trainer computes and reports it.
    std::string expected_offset_fingerprint;
};

struct TrainerConfig {
    Real learning_rate = 0.05L;
    Real l2 = 0.0L;
    bool mean_gradient = true;
    bool reject_zero_exposure_positive_count = true;
    bool reject_any_zero_exposure = false;
};

struct RowResult {
    std::string id;
    Real feature_score = 0.0L;
    Real offset = 0.0L;
    Real linear_predictor = 0.0L;
    Real mean = 0.0L;
    Real log_likelihood = 0.0L;
    Real gradient_factor = 0.0L;
    std::vector<Real> gradient;
    bool offset_derived_from_exposure = true;
    bool zero_exposure = false;
};

struct BatchResult {
    std::string schema = "poisson-stream.batch.v1";
    std::size_t dim = 0;
    std::string shard_id;
    std::uint64_t update_number = 0;
    std::uint64_t observation_count = 0;
    std::uint64_t effective_observation_count = 0;
    std::uint64_t zero_event_count = 0;
    std::uint64_t zero_exposure_count = 0;
    std::uint64_t invalid_zero_exposure_positive_count = 0;
    Real count_sum = 0.0L;
    Real exposure_sum = 0.0L;
    Real log_likelihood_sum = 0.0L;
    Real negative_log_likelihood_sum = 0.0L;
    std::vector<Real> gradient_sum;
    std::vector<Real> gradient_mean;
    std::string offset_fingerprint;
    bool offset_complete = true;
    std::uint64_t offset_hash_sum = 0;
    std::uint64_t offset_hash_xor = 0;
    std::vector<RowResult> rows;
};

struct StepResult {
    std::string schema = "poisson-stream.step.v1";
    std::uint64_t update_number = 0;
    bool applied = false;
    bool empty_step = false;
    Real learning_rate = 0.0L;
    Real l2 = 0.0L;
    std::uint64_t observation_count = 0;
    std::uint64_t effective_observation_count = 0;
    std::uint64_t zero_event_count = 0;
    std::uint64_t zero_exposure_count = 0;
    Real count_sum = 0.0L;
    Real exposure_sum = 0.0L;
    Real log_likelihood_sum = 0.0L;
    Real negative_log_likelihood_sum = 0.0L;
    std::vector<Real> beta_before;
    std::vector<Real> beta_after;
    std::vector<Real> gradient_sum;
    std::vector<Real> gradient_mean;
    std::vector<Real> regularized_gradient_mean;
    std::vector<std::string> shard_ids;
    std::string offset_fingerprint;
};

BatchResult evaluate_batch(const Model& model, const Shard& shard,
                           bool materialize_rows = true);

class Trainer {
public:
    Trainer(Model model, TrainerConfig config = {});

    const Model& model() const { return model_; }
    const TrainerConfig& config() const { return config_; }
    std::uint64_t update_number() const { return update_number_; }
    std::uint64_t pending_observation_count() const { return pending_.rows; }
    std::size_t pending_shard_count() const { return pending_shard_ids_.size(); }

    // The call is transactional: a rejected shard never changes any state.
    BatchResult add_shard(const Shard& shard, bool materialize_rows = true);
    // Applies one mean-gradient step. Empty pending state does not consume an
    // update number.
    StepResult step();

    std::string checkpoint() const;
    static Trainer from_checkpoint(const std::string& checkpoint);
    void save_checkpoint(const std::string& path) const;
    static Trainer load_checkpoint(const std::string& path);

private:
    struct Pending {
        std::uint64_t rows = 0;
        std::uint64_t effective_rows = 0;
        std::uint64_t zero_events = 0;
        std::uint64_t zero_exposure = 0;
        Real count_sum = 0.0L;
        Real exposure_sum = 0.0L;
        Real log_likelihood = 0.0L;
        std::vector<Real> gradient;
        std::uint64_t fingerprint_xor = 0;
        std::uint64_t fingerprint_sum = 0;
    };

    Model model_;
    TrainerConfig config_;
    std::uint64_t update_number_ = 0;
    std::uint64_t pending_update_number_ = 0;
    Pending pending_;
    std::vector<std::string> pending_shard_ids_;
    std::array<std::uint64_t, 256> committed_shard_filter_{};
};

std::string format_real(Real value);
Real parse_real(const std::string& text);
std::string offset_fingerprint_combine(const std::vector<std::uint64_t>& hashes);
std::uint64_t observation_offset_hash(const Observation& observation);
std::string batch_to_json(const BatchResult& result);
std::string step_to_json(const StepResult& result);

}  // namespace poisson_stream
