#include "cumulative_link/ordinal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace cumulative_link;

namespace {

using real = long double;

struct ReferenceResult {
    std::vector<real> cumulative;
    std::vector<real> class_probability;
    std::vector<real> grad_beta;
    std::vector<real> grad_thresholds;
    std::vector<real> level_weights;
    std::vector<std::uint64_t> level_counts;
    real loss = 0.0L;
    real weight_sum = 0.0L;
};

real logistic(real value) {
    if (value >= 0.0L) return 1.0L / (1.0L + std::exp(-value));
    const real e = std::exp(value);
    return e / (1.0L + e);
}

// Independent centralized implementation.  It intentionally does not call any
// of the production kernel helpers and accumulates every sample and every
// gradient in long double.
ReferenceResult reference_evaluate(const Model& model,
                                   const std::vector<Observation>& observations) {
    const std::size_t level_count = model.level_count();
    const std::size_t dim = model.feature_dim();
    ReferenceResult result;
    result.cumulative.assign(observations.size() * level_count, 0.0L);
    result.class_probability.assign(observations.size() * level_count, 0.0L);
    result.grad_beta.assign(dim, 0.0L);
    result.grad_thresholds.assign(model.threshold_count(), 0.0L);
    result.level_weights.assign(level_count, 0.0L);
    result.level_counts.assign(level_count, 0);
    for (std::size_t i = 0; i < observations.size(); ++i) {
        const Observation& observation = observations[i];
        const std::size_t label = model.levels.ordinal(observation.level);
        const real weight = static_cast<real>(observation.weight);
        real eta = 0.0L;
        for (std::size_t d = 0; d < dim; ++d) {
            eta += static_cast<real>(model.beta[d]) *
                   static_cast<real>(observation.features[d]);
        }
        std::vector<real> cdf(model.threshold_count());
        std::vector<real> pdf(model.threshold_count());
        for (std::size_t k = 0; k < model.threshold_count(); ++k) {
            const real z = static_cast<real>(model.thresholds[k]) - eta;
            cdf[k] = logistic(z);
            pdf[k] = cdf[k] * (1.0L - cdf[k]);
            result.cumulative[i * level_count + k] = cdf[k];
        }
        result.cumulative[i * level_count + level_count - 1] = 1.0L;

        real previous = 0.0L;
        for (std::size_t category = 0; category < level_count; ++category) {
            const real current =
                category + 1 < level_count ? cdf[category] : 1.0L;
            const real probability = current - previous;
            result.class_probability[i * level_count + category] = probability;
            previous = current;
        }
        const real probability =
            result.class_probability[i * level_count + label];
        result.loss -= weight * std::log(probability);
        result.weight_sum += weight;
        result.level_weights[label] += weight;
        ++result.level_counts[label];

        const real low_pdf = label == 0 ? 0.0L : pdf[label - 1];
        const real high_pdf =
            label + 1 == level_count ? 0.0L : pdf[label];
        const real deta = (high_pdf - low_pdf) / probability;
        if (label > 0) {
            result.grad_thresholds[label - 1] += weight * low_pdf / probability;
        }
        if (label + 1 < level_count) {
            result.grad_thresholds[label] -= weight * high_pdf / probability;
        }
        for (std::size_t d = 0; d < dim; ++d) {
            result.grad_beta[d] +=
                weight * deta * static_cast<real>(observation.features[d]);
        }
    }
    return result;
}

std::vector<Observation> make_data(std::size_t n,
                                   const std::vector<LevelId>& levels) {
    std::vector<Observation> observations;
    observations.reserve(n);
    std::uint64_t state = 0x243f6a8885a308d3ULL;
    auto next = [&]() {
        state = state * 2862933555777941757ULL + 3037000493ULL;
        return state;
    };
    for (std::size_t i = 0; i < n; ++i) {
        Observation observation;
        const std::size_t pool[] = {0, 2, 2, 3, 7, 8};
        observation.level = levels[pool[next() % 6]];
        observation.features.resize(6);
        // A small feature alphabet creates many ties; exact duplicate rows
        // are also inserted below.
        for (std::size_t d = 0; d < observation.features.size(); ++d) {
            observation.features[d] =
                static_cast<double>((next() >> 17) % 9) * 0.07 - 0.28;
        }
        observation.weight = (next() % 37 == 0)
                                 ? 0.0
                                 : (next() % 5 == 0 ? 2.5 : 1.0);
        observation.sample_id = "sample-" + std::to_string(i % 31);
        if (i > 0 && i % 41 == 0) {
            observation.features = observations.back().features;
            observation.level = observations.back().level;
            observation.weight = observations.back().weight;
        }
        observations.push_back(std::move(observation));
    }
    return observations;
}

std::vector<Shard> make_shards(const std::vector<Observation>& observations,
                               std::size_t shard_count) {
    std::vector<Shard> shards(shard_count);
    for (std::size_t s = 0; s < shard_count; ++s) {
        shards[s].shard_id = "node-" + std::to_string(s);
    }
    for (std::size_t i = 0; i < observations.size(); ++i) {
        shards[i % shard_count].observations.push_back(observations[i]);
    }
    return shards;
}

std::vector<std::size_t> permutation(std::size_t count, std::uint64_t seed) {
    std::vector<std::size_t> order(count);
    for (std::size_t i = 0; i < count; ++i) order[i] = i;
    std::uint64_t state = seed;
    for (std::size_t i = count; i > 1; --i) {
        state = state * 6364136223846793005ULL + 1;
        const std::size_t j = static_cast<std::size_t>(state % i);
        std::swap(order[i - 1], order[j]);
    }
    return order;
}

real max_difference(const std::vector<double>& actual,
                    const std::vector<real>& expected) {
    real maximum = 0.0L;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        maximum = std::max(maximum, std::fabs(static_cast<real>(actual[i]) -
                                               expected[i]));
    }
    return maximum;
}

}  // namespace

int main() {
    ::mkdir("artifacts", 0755);
    constexpr real tolerance = 1.0e-6L;
    const std::vector<LevelId> levels = {100, 200, 300, 400, 500,
                                         600, 700, 800, 900};
    Model reference_model(LevelUniverse(levels), 6);
    for (std::size_t d = 0; d < reference_model.beta.size(); ++d) {
        reference_model.beta[d] =
            0.043 * static_cast<double>(d + 1) - 0.1;
    }
    for (std::size_t k = 0; k < reference_model.thresholds.size(); ++k) {
        reference_model.thresholds[k] =
            -3.2 + 0.8 * static_cast<double>(k);
    }
    const std::vector<Observation> observations = make_data(4200, levels);
    const std::vector<Shard> shards = make_shards(observations, 13);

    TrainerConfig config;
    config.learning_rate = 0.012;
    config.l2_beta = 0.0;
    config.normalize_by_weight = true;
    Trainer trainer(reference_model, config);

    real max_loss_error = 0.0L;
    real max_gradient_error = 0.0L;
    real max_threshold_gradient_error = 0.0L;
    real max_cumulative_error = 0.0L;
    real max_model_error = 0.0L;
    real max_loss_mean_error = 0.0L;
    int checks = 0;
    int failures = 0;

    for (int step_index = 0; step_index < 6; ++step_index) {
        const Model model_before = trainer.model();
        const ReferenceResult reference =
            reference_evaluate(model_before, observations);
        const std::vector<std::size_t> order =
            permutation(shards.size(), 1000 + step_index);
        const std::size_t split = (step_index * 3 + 5) % shards.size();
        std::string checkpoint;
        for (std::size_t position = 0; position < order.size(); ++position) {
            if (position == split) {
                checkpoint = trainer.checkpoint();
                trainer = Trainer::from_checkpoint(checkpoint);
            }
            trainer.add_shard(shards[order[position]]);
        }
        const StepResult step = trainer.step();

        max_loss_error =
            std::max(max_loss_error,
                     std::fabs(static_cast<real>(step.loss_sum) -
                               reference.loss));
        const real reference_mean =
            reference.loss / reference.weight_sum;
        max_loss_mean_error =
            std::max(max_loss_mean_error,
                     std::fabs(static_cast<real>(step.loss_mean) -
                               reference_mean));
        for (std::size_t d = 0; d < reference_model.beta.size(); ++d) {
            max_gradient_error =
                std::max(max_gradient_error,
                         std::fabs(static_cast<real>(step.grad_beta_sum[d]) -
                                   reference.grad_beta[d]));
        }
        for (std::size_t k = 0; k < reference_model.thresholds.size(); ++k) {
            max_threshold_gradient_error =
                std::max(max_threshold_gradient_error,
                         std::fabs(
                             static_cast<real>(
                                 step.grad_thresholds_sum[k]) -
                             reference.grad_thresholds[k]));
        }

        const BatchResult batch = evaluate_batch(trainer.model(), observations);
        const ReferenceResult reference_after =
            reference_evaluate(trainer.model(), observations);
        max_cumulative_error =
            std::max(max_cumulative_error,
                     max_difference(batch.cumulative,
                                    reference_after.cumulative));
        max_cumulative_error =
            std::max(max_cumulative_error,
                     max_difference(batch.class_probability,
                                    reference_after.class_probability));

        // Compare the next model against the independent centralized
        // trajectory.  The production update uses the same mean gradient.
        Model expected = model_before;
        const real scale = reference.weight_sum > 0.0L
                               ? 1.0L / reference.weight_sum
                               : 0.0L;
        for (std::size_t d = 0; d < expected.beta.size(); ++d) {
            expected.beta[d] = static_cast<double>(
                static_cast<real>(expected.beta[d]) -
                static_cast<real>(config.learning_rate) *
                    reference.grad_beta[d] * scale);
        }
        for (std::size_t k = 0; k < expected.thresholds.size(); ++k) {
            expected.thresholds[k] = static_cast<double>(
                static_cast<real>(expected.thresholds[k]) -
                static_cast<real>(config.learning_rate) *
                    reference.grad_thresholds[k] * scale);
        }
        for (std::size_t d = 0; d < expected.beta.size(); ++d) {
            max_model_error =
                std::max(max_model_error,
                         std::fabs(static_cast<real>(trainer.model().beta[d]) -
                                   static_cast<real>(expected.beta[d])));
        }
        for (std::size_t k = 0; k < expected.thresholds.size(); ++k) {
            max_model_error =
                std::max(
                    max_model_error,
                    std::fabs(
                        static_cast<real>(trainer.model().thresholds[k]) -
                        static_cast<real>(expected.thresholds[k])));
        }
        if (step.probability_order_verified && batch.probability_order_verified &&
            max_loss_error <= tolerance &&
            max_gradient_error <= tolerance &&
            max_threshold_gradient_error <= tolerance &&
            max_cumulative_error <= tolerance &&
            max_model_error <= tolerance) {
            ++checks;
        } else {
            ++failures;
        }
    }

    const bool passed = failures == 0;
    std::ofstream report("artifacts/acceptance-report.json");
    auto emit = [&](std::ostream& out) {
        out << std::setprecision(12);
        out << "{\n";
        out << "  \"schema\": \"cumulative_link.acceptance.v1\",\n";
        out << "  \"observations\": " << observations.size() << ",\n";
        out << "  \"effective_levels\": " << levels.size() << ",\n";
        out << "  \"feature_dim\": 6,\n";
        out << "  \"shards\": " << shards.size() << ",\n";
        out << "  \"steps\": 6,\n";
        out << "  \"tolerance\": 1e-6,\n";
        out << "  \"max_abs_loss_error\": "
            << static_cast<double>(max_loss_error) << ",\n";
        out << "  \"max_abs_loss_mean_error\": "
            << static_cast<double>(max_loss_mean_error) << ",\n";
        out << "  \"max_abs_beta_gradient_error\": "
            << static_cast<double>(max_gradient_error) << ",\n";
        out << "  \"max_abs_threshold_gradient_error\": "
            << static_cast<double>(max_threshold_gradient_error) << ",\n";
        out << "  \"max_abs_cumulative_error\": "
            << static_cast<double>(max_cumulative_error) << ",\n";
        out << "  \"max_abs_model_trajectory_error\": "
            << static_cast<double>(max_model_error) << ",\n";
        out << "  \"checks\": " << checks << ",\n";
        out << "  \"failures\": " << failures << ",\n";
        out << "  \"passed\": " << (passed ? "true" : "false") << "\n";
        out << "}\n";
    };
    if (report) emit(report);
    emit(std::cout);
    return passed ? 0 : 1;
}
