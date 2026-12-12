#include "poisson_stream/poisson.hpp"

#include <cmath>
#include <limits>
#include <sstream>

namespace poisson_stream {
namespace {

const Real kLogRealMax = std::log(std::numeric_limits<Real>::max());

void validate_model(const Model& model) {
    for (const Real value : model.beta) {
        if (!std::isfinite(value)) {
            throw PoissonError("model contains a non-finite coefficient");
        }
    }
}

Real row_offset(const Observation& observation, bool& derived) {
    if (observation.has_offset) {
        if (!std::isfinite(observation.offset)) {
            throw OffsetIntegrityError("observation '" + observation.id +
                                       "' has a missing or non-finite offset");
        }
        if (std::isnan(observation.exposure) ||
            observation.exposure == 0.0L) {
            derived = false;
            return observation.offset;
        }
    }
    if (std::isnan(observation.exposure)) {
        throw OffsetIntegrityError("observation '" + observation.id +
                                   "' is missing exposure/offset");
    }
    if (std::isinf(observation.exposure) || observation.exposure < 0.0L) {
        throw OffsetIntegrityError("observation '" + observation.id +
                                   "' has invalid exposure");
    }

    if (observation.has_offset) {
        if (observation.exposure > 0.0L) {
            derived = false;
            const Real expected = std::log(observation.exposure);
            const Real scale =
                std::max(1.0L, std::max(std::fabs(expected),
                                        std::fabs(observation.offset)));
            if (std::fabs(expected - observation.offset) > 1.0e-12L * scale) {
                throw OffsetIntegrityError(
                    "observation '" + observation.id +
                    "' has an offset inconsistent with its exposure");
            }
            return expected;
        }
        derived = false;
        return observation.offset;
    }

    if (observation.exposure == 0.0L) {
        derived = false;
        return 0.0L;
    }
    derived = true;
    return std::log(observation.exposure);
}

Real safe_gradient_product(Real factor, Real feature) {
    if (std::isfinite(factor) && std::isfinite(feature)) {
        return factor * feature;
    }
    if (feature == 0.0L) return 0.0L;
    const Real magnitude = std::fabs(factor) * std::fabs(feature);
    if (std::isinf(magnitude)) {
        return std::copysign(std::numeric_limits<Real>::infinity(),
                             factor * feature);
    }
    return magnitude;
}

}  // namespace

BatchResult evaluate_batch(const Model& model, const Shard& shard,
                           bool materialize_rows) {
    validate_model(model);
    BatchResult result;
    result.dim = model.dim();
    result.shard_id = shard.shard_id;
    result.observation_count = shard.observations.size();
    result.gradient_sum.assign(model.dim(), 0.0L);
    result.gradient_mean.assign(model.dim(), 0.0L);
    if (materialize_rows) result.rows.reserve(shard.observations.size());

    std::uint64_t fingerprint_sum = 0;
    std::uint64_t fingerprint_xor = 0;
    for (const Observation& observation : shard.observations) {
        if (!std::isfinite(observation.count) || observation.count < 0.0L) {
            throw PoissonError("observation '" + observation.id +
                               "' has an invalid count");
        }
        if (observation.features.size() != model.dim()) {
            throw PoissonError("observation '" + observation.id +
                               "' has the wrong feature dimension");
        }
        for (const Real feature : observation.features) {
            if (!std::isfinite(feature)) {
                throw PoissonError("observation '" + observation.id +
                                   "' has a non-finite feature");
            }
        }

        bool offset_from_exposure = true;
        const Real offset = row_offset(observation, offset_from_exposure);
        Real effective_exposure = observation.exposure;
        if (observation.has_offset &&
            (std::isnan(effective_exposure) ||
             effective_exposure == 0.0L)) {
            effective_exposure = std::exp(offset);
            if (!std::isfinite(effective_exposure)) {
                throw OffsetIntegrityError(
                    "observation '" + observation.id +
                    "' offset overflows exposure");
            }
        }
        const bool zero_exposure =
            effective_exposure == 0.0L && !observation.has_offset;
        const std::uint64_t row_hash = observation_offset_hash(observation);
        fingerprint_sum += row_hash;
        fingerprint_xor ^= row_hash;

        if (zero_exposure) {
            ++result.zero_exposure_count;
            if (observation.count > 0.0L) {
                ++result.invalid_zero_exposure_positive_count;
                throw OffsetIntegrityError(
                    "observation '" + observation.id +
                    "' has positive count with zero exposure");
            }
        }

        RowResult row;
        row.id = observation.id;
        row.offset = offset;
        row.offset_derived_from_exposure = offset_from_exposure;
        row.zero_exposure = zero_exposure;
        row.gradient.assign(model.dim(), 0.0L);
        for (std::size_t d = 0; d < model.dim(); ++d) {
            row.feature_score += model.beta[d] * observation.features[d];
        }

        if (zero_exposure) {
            // A zero-exposure row is a structural placeholder: it is counted
            // for observability but contributes no exposure, likelihood, or
            // gradient. It is never treated as a normal Poisson sample.
            row.linear_predictor = 0.0L;
            row.mean = 0.0L;
            row.log_likelihood = 0.0L;
            row.gradient_factor = 0.0L;
            if (materialize_rows) result.rows.push_back(std::move(row));
            continue;
        }

        ++result.effective_observation_count;
        if (observation.count == 0.0L) ++result.zero_event_count;
        result.count_sum += observation.count;
        result.exposure_sum += effective_exposure;

        row.linear_predictor = row.feature_score + offset;
        if (row.linear_predictor > kLogRealMax) {
            row.mean = std::numeric_limits<Real>::infinity();
            row.gradient_factor = std::numeric_limits<Real>::infinity();
            row.log_likelihood = -std::numeric_limits<Real>::infinity();
        } else {
            row.mean = std::exp(row.linear_predictor);
            // Reported gradients are for the training loss
            // -log L = mean - count*eta + log(count!).
            row.gradient_factor = row.mean - observation.count;
            row.log_likelihood =
                observation.count * row.linear_predictor - row.mean -
                std::lgamma(observation.count + 1.0L);
        }

        result.log_likelihood_sum += row.log_likelihood;
        for (std::size_t d = 0; d < model.dim(); ++d) {
            row.gradient[d] =
                safe_gradient_product(row.gradient_factor,
                                      observation.features[d]);
            result.gradient_sum[d] += row.gradient[d];
        }
        if (materialize_rows) result.rows.push_back(std::move(row));
    }

    if (result.effective_observation_count != 0) {
        const Real denominator =
            static_cast<Real>(result.effective_observation_count);
        for (std::size_t d = 0; d < model.dim(); ++d) {
            result.gradient_mean[d] = result.gradient_sum[d] / denominator;
        }
    }
    result.negative_log_likelihood_sum = -result.log_likelihood_sum;
    result.offset_hash_sum = fingerprint_sum;
    result.offset_hash_xor = fingerprint_xor;
    result.offset_fingerprint =
        offset_fingerprint_combine({fingerprint_sum, fingerprint_xor});
    result.offset_complete = true;
    if (!shard.expected_offset_fingerprint.empty() &&
        shard.expected_offset_fingerprint != result.offset_fingerprint) {
        throw OffsetIntegrityError(
            "shard offset fingerprint does not bind the supplied exposures");
    }
    return result;
}

}  // namespace poisson_stream
