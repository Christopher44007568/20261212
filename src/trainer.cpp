#include "poisson_stream/poisson.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace poisson_stream {
namespace {

void validate_config(const TrainerConfig& config) {
    if (!std::isfinite(config.learning_rate) || config.learning_rate < 0.0L) {
        throw PoissonError("learning rate must be finite and non-negative");
    }
    if (!std::isfinite(config.l2) || config.l2 < 0.0L) {
        throw PoissonError("l2 must be finite and non-negative");
    }
}

bool contains(const std::vector<std::string>& values,
              const std::string& value) {
    return std::find(values.begin(), values.end(), value) != values.end();
}

std::uint64_t shard_hash(const std::string& value) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const unsigned char byte : value) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    hash ^= hash >> 32;
    hash *= 0x9e3779b97f4a7c15ULL;
    hash ^= hash >> 29;
    return hash;
}

std::uint64_t mix64(std::uint64_t value) {
    value ^= value >> 30;
    value *= 0xbf58476d1ce4e5b9ULL;
    value ^= value >> 27;
    value *= 0x94d049bb133111ebULL;
    value ^= value >> 31;
    return value;
}

void bloom_insert(std::array<std::uint64_t, 256>& filter,
                  const std::string& shard_id) {
    const std::uint64_t base = shard_hash(shard_id);
    for (std::uint64_t probe = 0; probe < 4; ++probe) {
        const std::uint64_t mixed =
            mix64(base + probe * 0x9e3779b97f4a7c15ULL);
        const std::size_t bit = static_cast<std::size_t>(mixed % 16384);
        filter[bit / 64] |= 1ULL << (bit % 64);
    }
}

bool bloom_contains(const std::array<std::uint64_t, 256>& filter,
                    const std::string& shard_id) {
    const std::uint64_t base = shard_hash(shard_id);
    for (std::uint64_t probe = 0; probe < 4; ++probe) {
        const std::uint64_t mixed =
            mix64(base + probe * 0x9e3779b97f4a7c15ULL);
        const std::size_t bit = static_cast<std::size_t>(mixed % 16384);
        if ((filter[bit / 64] & (1ULL << (bit % 64))) == 0) return false;
    }
    return true;
}

}  // namespace

Trainer::Trainer(Model model, TrainerConfig config)
    : model_(std::move(model)), config_(config) {
    validate_config(config_);
    for (const Real value : model_.beta) {
        if (!std::isfinite(value)) {
            throw PoissonError("model contains a non-finite coefficient");
        }
    }
    pending_.gradient.assign(model_.dim(), 0.0L);
}

BatchResult Trainer::add_shard(const Shard& shard, bool materialize_rows) {
    if (shard.shard_id.empty()) {
        throw PoissonError("shard id must not be empty");
    }
    const std::uint64_t expected_update =
        pending_update_number_ == 0 ? update_number_ + 1
                                    : pending_update_number_;
    if (shard.update_number != 0 &&
        shard.update_number != expected_update) {
        throw ReplayError("stale or future shard update number");
    }
    if (contains(pending_shard_ids_, shard.shard_id) ||
        bloom_contains(committed_shard_filter_, shard.shard_id)) {
        throw ReplayError("shard '" + shard.shard_id +
                          "' was already applied");
    }

    BatchResult result = evaluate_batch(model_, shard, materialize_rows);
    if (config_.reject_any_zero_exposure &&
        result.zero_exposure_count != 0) {
        throw OffsetIntegrityError(
            "zero-exposure observation is not a valid sample");
    }

    pending_update_number_ = expected_update;
    pending_.rows += result.observation_count;
    pending_.effective_rows += result.effective_observation_count;
    pending_.zero_events += result.zero_event_count;
    pending_.zero_exposure += result.zero_exposure_count;
    pending_.count_sum += result.count_sum;
    pending_.exposure_sum += result.exposure_sum;
    pending_.log_likelihood += result.log_likelihood_sum;
    for (std::size_t d = 0; d < model_.dim(); ++d) {
        pending_.gradient[d] += result.gradient_sum[d];
    }
    pending_.fingerprint_sum += result.offset_hash_sum;
    pending_.fingerprint_xor ^= result.offset_hash_xor;
    pending_shard_ids_.push_back(shard.shard_id);
    result.update_number = expected_update;
    return result;
}

StepResult Trainer::step() {
    StepResult result;
    result.update_number = update_number_;
    result.learning_rate = config_.learning_rate;
    result.l2 = config_.l2;
    result.observation_count = pending_.rows;
    result.effective_observation_count = pending_.effective_rows;
    result.zero_event_count = pending_.zero_events;
    result.zero_exposure_count = pending_.zero_exposure;
    result.count_sum = pending_.count_sum;
    result.exposure_sum = pending_.exposure_sum;
    result.log_likelihood_sum = pending_.log_likelihood;
    result.negative_log_likelihood_sum = -pending_.log_likelihood;
    result.beta_before = model_.beta;
    result.gradient_sum = pending_.gradient;
    result.gradient_mean.assign(model_.dim(), 0.0L);
    result.regularized_gradient_mean.assign(model_.dim(), 0.0L);
    result.shard_ids = pending_shard_ids_;
    result.offset_fingerprint = offset_fingerprint_combine(
        {pending_.fingerprint_sum, pending_.fingerprint_xor});

    if (pending_.effective_rows == 0) {
        result.empty_step = true;
        result.beta_after = model_.beta;
        pending_ = Pending{};
        pending_.gradient.assign(model_.dim(), 0.0L);
        pending_update_number_ = 0;
        pending_shard_ids_.clear();
        return result;
    }

    result.applied = true;
    ++update_number_;
    result.update_number = update_number_;
    const Real denominator = static_cast<Real>(pending_.effective_rows);
    for (std::size_t d = 0; d < model_.dim(); ++d) {
        result.gradient_mean[d] = pending_.gradient[d] / denominator;
        result.regularized_gradient_mean[d] =
            result.gradient_mean[d] + config_.l2 * model_.beta[d];
        if (!config_.mean_gradient) {
            result.regularized_gradient_mean[d] =
                pending_.gradient[d] + config_.l2 * model_.beta[d];
        }
        if (config_.learning_rate != 0.0L) {
            model_.beta[d] -=
                config_.learning_rate * result.regularized_gradient_mean[d];
        }
    }
    result.beta_after = model_.beta;
    for (const std::string& id : pending_shard_ids_) {
        bloom_insert(committed_shard_filter_, id);
    }
    pending_ = Pending{};
    pending_.gradient.assign(model_.dim(), 0.0L);
    pending_update_number_ = 0;
    pending_shard_ids_.clear();
    return result;
}

}  // namespace poisson_stream
