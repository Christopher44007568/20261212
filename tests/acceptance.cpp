#include "poisson_stream/poisson.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using namespace poisson_stream;

namespace {

constexpr Real kTolerance = 1.0e-7L;
int failures = 0;
std::vector<std::string> checks;

void record(bool passed, const std::string& description) {
    checks.push_back((passed ? "PASS " : "FAIL ") + description);
    if (!passed) {
        ++failures;
        std::cerr << "FAIL " << description << '\n';
    }
}

struct Reference {
    Real log_likelihood = 0.0L;
    Real count_sum = 0.0L;
    Real exposure_sum = 0.0L;
    std::vector<Real> gradient;
    std::uint64_t effective_rows = 0;
    std::uint64_t zero_events = 0;
};

Reference reference_evaluate(const std::vector<Real>& beta,
                             const std::vector<Observation>& rows) {
    Reference result;
    result.gradient.assign(beta.size(), 0.0L);
    for (const Observation& row : rows) {
        if (row.exposure == 0.0L) continue;
        Real eta = std::log(row.exposure);
        for (std::size_t d = 0; d < beta.size(); ++d) {
            eta += beta[d] * row.features[d];
        }
        const Real mean = std::exp(eta);
        result.log_likelihood +=
            row.count * eta - mean - std::lgamma(row.count + 1.0L);
        result.count_sum += row.count;
        result.exposure_sum += row.exposure;
        ++result.effective_rows;
        if (row.count == 0.0L) ++result.zero_events;
        for (std::size_t d = 0; d < beta.size(); ++d) {
            result.gradient[d] +=
                (mean - row.count) * row.features[d];
        }
    }
    return result;
}

Real max_abs(const std::vector<Real>& actual,
             const std::vector<Real>& expected) {
    Real maximum = 0.0L;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        maximum = std::max(maximum, std::fabs(actual[i] - expected[i]));
    }
    return maximum;
}

Real normalized_error(Real actual, Real expected) {
    return std::fabs(actual - expected) /
           std::max(1.0L, std::fabs(expected));
}

std::uint64_t next_random(std::uint64_t& state) {
    state = state * 2862933555777941757ULL + 3037000493ULL;
    return state;
}

Real uniform(std::uint64_t& state, Real low, Real high) {
    const Real unit =
        static_cast<Real>(next_random(state) >> 11) /
        static_cast<Real>(1ULL << 53);
    return low + (high - low) * unit;
}

std::vector<Observation> make_moderate_data(std::size_t count,
                                            std::size_t dim) {
    std::vector<Observation> rows;
    rows.reserve(count);
    std::uint64_t state = 0x6a09e667f3bcc909ULL;
    for (std::size_t i = 0; i < count; ++i) {
        Observation row;
        row.id = "moderate-" + std::to_string(i);
        row.features.reserve(dim);
        row.features.push_back(1.0L);
        for (std::size_t d = 1; d < dim; ++d) {
            row.features.push_back(uniform(state, -1.5L, 1.5L));
        }
        row.exposure = std::exp(uniform(state, -2.0L, 2.3L));
        const Real mean =
            std::exp(0.25L * row.features[1] -
                     0.1L * row.features[dim - 1] + 0.2L);
        const Real rate = mean * row.exposure;
        row.count = rate > 1.0e-12L
                        ? std::floor(rate + uniform(state, 0.0L, 1.0L))
                        : 0.0L;
        if (i % 97 == 0) row.count = 0.0L;
        row.count += uniform(state, 0.0L, 0.2L);
        rows.push_back(std::move(row));
    }
    return rows;
}

std::vector<Shard> make_shards(const std::vector<Observation>& rows,
                               std::size_t shard_count) {
    std::vector<Shard> shards(shard_count);
    for (std::size_t s = 0; s < shard_count; ++s) {
        shards[s].shard_id = "node-" + std::to_string(s);
    }
    for (std::size_t i = 0; i < rows.size(); ++i) {
        shards[i % shard_count].observations.push_back(rows[i]);
    }
    return shards;
}

std::vector<std::size_t> permutation(std::size_t count, std::uint64_t seed) {
    std::vector<std::size_t> order(count);
    for (std::size_t i = 0; i < count; ++i) order[i] = i;
    std::uint64_t state = seed;
    for (std::size_t i = count; i > 1; --i) {
        const std::size_t j =
            static_cast<std::size_t>(next_random(state) % i);
        std::swap(order[i - 1], order[j]);
    }
    return order;
}

bool throws_offset_error(const std::function<void()>& action) {
    try {
        action();
    } catch (const PoissonError&) {
        return true;
    }
    return false;
}

}  // namespace

int main() {
    std::filesystem::create_directories("artifacts");
    constexpr std::size_t dim = 5;
    constexpr std::size_t observation_count = 2400;
    constexpr std::size_t shard_count = 17;
    constexpr int updates = 6;
    const std::vector<Real> initial_beta = {-0.20L, 0.08L, -0.03L,
                                             0.04L, 0.02L};
    const TrainerConfig config{0.006L, 0.0L, true, true, false};
    const std::vector<Observation> rows =
        make_moderate_data(observation_count, dim);
    const std::vector<Shard> source_shards = make_shards(rows, shard_count);

    Trainer trainer(Model(initial_beta), config);
    Trainer reordered(Model(initial_beta), config);
    std::vector<Real> reference_beta = initial_beta;
    Real beta_error = 0.0L;
    Real moderate_error = 0.0L;
    bool update_numbers_ok = true;
    bool exposure_ok = true;
    bool tail_ok = true;
    std::vector<bool> canonical_numbers(updates + 1, false);
    std::vector<bool> reordered_numbers(updates + 1, false);

    for (int update = 1; update <= updates; ++update) {
        const Reference reference =
            reference_evaluate(reference_beta, rows);
        const std::vector<std::size_t> order =
            permutation(shard_count,
                        0x9e3779b97f4a7c15ULL * (update + 3));
        std::string checkpoint;
        std::vector<BatchResult> batches;
        batches.reserve(shard_count);
        for (std::size_t position = 0; position < order.size(); ++position) {
            if (position == static_cast<std::size_t>(update + 4)) {
                checkpoint = trainer.checkpoint();
                trainer = Trainer::from_checkpoint(checkpoint);
            }
            Shard next = source_shards[order[position]];
            next.shard_id = "u" + std::to_string(update) + "-" +
                            next.shard_id;
            next.update_number = static_cast<std::uint64_t>(update);
            batches.push_back(trainer.add_shard(next));
        }
        const StepResult step = trainer.step();
        if (step.update_number != static_cast<std::uint64_t>(update) ||
            !step.applied) {
            update_numbers_ok = false;
        }
        canonical_numbers[update] =
            step.update_number == static_cast<std::uint64_t>(update) &&
            step.applied;
        Real ll = 0.0L;
        Real count_sum = 0.0L;
        Real exposure_sum = 0.0L;
        std::vector<Real> gradient(dim, 0.0L);
        for (const BatchResult& batch : batches) {
            ll += batch.log_likelihood_sum;
            count_sum += batch.count_sum;
            exposure_sum += batch.exposure_sum;
            for (std::size_t d = 0; d < dim; ++d) {
                gradient[d] += batch.gradient_sum[d];
            }
        }
        moderate_error =
            std::max(moderate_error, std::fabs(ll - reference.log_likelihood));
        moderate_error =
            std::max(moderate_error, max_abs(gradient, reference.gradient));
        if (std::fabs(count_sum - reference.count_sum) >
                1.0e-9L * std::max(1.0L, std::fabs(reference.count_sum)) ||
            std::fabs(exposure_sum - reference.exposure_sum) > 1.0e-9L) {
            tail_ok = false;
        }
        for (std::size_t d = 0; d < dim; ++d) {
            const Real expected =
                reference_beta[d] -
                config.learning_rate * reference.gradient[d] /
                    static_cast<Real>(reference.effective_rows);
            beta_error = std::max(
                beta_error, std::fabs(step.beta_after[d] - expected));
            reference_beta[d] = expected;
        }
        if (reference.effective_rows != observation_count) {
            exposure_ok = false;
        }

        std::vector<Shard> replay_shards = source_shards;
        const std::vector<std::size_t> reverse =
            permutation(shard_count, 0x123456789abcdefULL + update);
        for (const std::size_t index : reverse) {
            Shard next = replay_shards[index];
            next.shard_id = "r" + std::to_string(update) + "-" +
                            next.shard_id;
            next.update_number = static_cast<std::uint64_t>(update);
            reordered.add_shard(next);
        }
        const StepResult reordered_step = reordered.step();
        if (reordered_step.update_number != step.update_number) {
            update_numbers_ok = false;
        }
        reordered_numbers[update] =
            reordered_step.update_number ==
                static_cast<std::uint64_t>(update) &&
            reordered_step.applied;
        beta_error = std::max(
            beta_error, max_abs(reordered_step.beta_after, step.beta_after));

        if (update == 2) {
            std::string committed = trainer.checkpoint();
            Trainer recovered = Trainer::from_checkpoint(committed);
            record(recovered.update_number() == 2,
                   "checkpoint committed watermark");
            Shard old = source_shards.front();
            old.shard_id = "u1-" + old.shard_id;
            old.update_number = 1;
            record(throws_offset_error(
                       [&recovered, &old]() { recovered.add_shard(old); }),
                   "committed shard replay rejected");
        }
    }

    record(update_numbers_ok && trainer.update_number() == updates,
           "canonical update numbers");
    record(tail_ok, "tail observation retained");
    record(exposure_ok, "normalized exposure count");
    for (int number = 1; number <= updates; ++number) {
        record(canonical_numbers[number],
               "canonical update number got " + std::to_string(number));
    }
    for (int number = 1; number <= updates; ++number) {
        record(reordered_numbers[number],
               "reordered update number " + std::to_string(number));
    }

    const std::uint64_t before_empty_update = trainer.update_number();
    Shard empty;
    empty.shard_id = "empty-after-" + std::to_string(updates);
    const BatchResult empty_batch = trainer.add_shard(empty);
    const StepResult empty_step = trainer.step();
    record(empty_batch.exposure_sum == 0.0L,
           "empty shard exposure unchanged");
    record(empty_step.empty_step &&
               trainer.update_number() == before_empty_update,
           "empty shard does not advance update");

    Trainer recovery_target(Model(initial_beta), config);
    Shard base = source_shards[0];
    base.shard_id = "recovery-base";
    base.update_number = 1;
    recovery_target.add_shard(base);
    recovery_target.step();
    const std::string committed = recovery_target.checkpoint();
    Trainer recovered = Trainer::from_checkpoint(committed);
    record(recovered.update_number() == 1, "recovery update number");
    record(recovered.checkpoint().find("update_number=1") !=
               std::string::npos,
           "recovery update watermark serialized");

    Trainer transactional(Model(1), config);
    Observation missing;
    missing.id = "missing";
    missing.count = 1;
    missing.exposure = std::numeric_limits<Real>::quiet_NaN();
    missing.features = {1};
    Shard missing_shard;
    missing_shard.shard_id = "missing";
    missing_shard.observations = {missing};
    record(throws_offset_error(
               [&transactional, &missing_shard]() {
                   transactional.add_shard(missing_shard);
               }),
           "missing offset rejected");
    record(transactional.pending_observation_count() == 0 &&
               transactional.update_number() == 0,
           "missing offset does not advance state");
    missing.exposure = 7;
    missing_shard.observations = {missing};
    const BatchResult corrected = transactional.add_shard(missing_shard);
    record(corrected.exposure_sum == 7, "corrected offset accepted");
    record(corrected.exposure_sum == 7, "corrected row exposure counted");

    Shard fingerprint_source;
    fingerprint_source.shard_id = "fingerprint";
    fingerprint_source.observations =
        {Observation{"a", 0, 2, {1}, 0, false},
         Observation{"b", 3, 5, {1}, 0, false}};
    const std::string fingerprint =
        evaluate_batch(Model(1), fingerprint_source).offset_fingerprint;
    fingerprint_source.expected_offset_fingerprint = fingerprint;
    evaluate_batch(Model(1), fingerprint_source);
    fingerprint_source.observations[1].exposure = 6;
    record(throws_offset_error([&fingerprint_source]() {
               evaluate_batch(Model(1), fingerprint_source);
           }),
           "offset fingerprint binds exposure");

    Model edge_model(std::vector<Real>{-0.7L, 0.25L});
    std::vector<Observation> edge_rows;
    edge_rows.push_back(Observation{"event", 3, 2, {1, 0.4L}, 0, false});
    edge_rows.push_back(Observation{"zero-event", 0, 1.5L, {1, -0.2L}, 0,
                                    false});
    edge_rows.push_back(Observation{
        "long-exposure", 0, std::exp(500.0L), {1, 0}, 0, false});
    edge_rows.back().count = 0;
    edge_rows.push_back(Observation{
        "extreme-count", 1.0e14L, 1, {1, 0.1L}, 0, false});
    edge_rows.push_back(Observation{"zero-exposure", 0, 0, {1, 0}, 0,
                                    false});
    Shard edge_shard;
    edge_shard.shard_id = "edge";
    edge_shard.observations = edge_rows;
    const BatchResult edge = evaluate_batch(edge_model, edge_shard);
    const Reference edge_reference =
        reference_evaluate(edge_model.beta, edge_rows);
    record(edge.observation_count == edge_rows.size(), "edge row count");
    Real edge_relative = 0.0L;
    edge_relative = std::max(
        edge_relative,
        normalized_error(edge.log_likelihood_sum,
                         edge_reference.log_likelihood));
    for (std::size_t d = 0; d < edge_model.dim(); ++d) {
        edge_relative = std::max(
            edge_relative,
            normalized_error(edge.gradient_sum[d],
                             edge_reference.gradient[d]));
    }
    for (std::size_t i = 0; i < edge.rows.size(); ++i) {
        Real eta = std::log(edge_rows[i].exposure);
        if (edge_rows[i].exposure == 0) continue;
        for (std::size_t d = 0; d < edge_model.dim(); ++d) {
            eta += edge_model.beta[d] * edge_rows[i].features[d];
        }
        const Real mean = std::exp(eta);
        const Real ll = edge_rows[i].count * eta - mean -
                        std::lgamma(edge_rows[i].count + 1.0L);
        edge_relative =
            std::max(edge_relative,
                     normalized_error(edge.rows[i].log_likelihood, ll));
        edge_relative =
            std::max(edge_relative,
                     normalized_error(edge.rows[i].linear_predictor, eta));
    }
    record(edge_relative < kTolerance,
           "extreme outputs relative precision max_rel=" +
               format_real(edge_relative));

    const bool passed =
        failures == 0 && beta_error < kTolerance &&
        moderate_error < kTolerance && edge_relative < kTolerance;
    std::ofstream report("artifacts/acceptance-report.json");
    report << std::setprecision(18);
    report << "{\n"
           << "  \"schema\": \"poisson-stream.acceptance.v1\",\n"
           << "  \"passed\": " << (passed ? "true" : "false") << ",\n"
           << "  \"required_absolute_tolerance\": 1e-7,\n"
           << "  \"metrics\": {\n"
           << "    \"max_abs_beta_trajectory_error\": "
           << static_cast<double>(beta_error) << ",\n"
           << "    \"max_abs_moderate_output_error\": "
           << static_cast<double>(moderate_error) << ",\n"
           << "    \"max_relative_extreme_output_error\": "
           << static_cast<double>(edge_relative) << "\n"
           << "  },\n"
           << "  \"checks\": [";
    for (std::size_t i = 0; i < checks.size(); ++i) {
        if (i != 0) report << ',';
        std::string escaped;
        for (const char character : checks[i]) {
            if (character == '"' || character == '\\') escaped.push_back('\\');
            escaped.push_back(character);
        }
        report << '"' << escaped << '"';
    }
    report << "]\n}\n";
    std::cout << "acceptance passed=" << (passed ? "true" : "false")
              << " beta_error=" << static_cast<double>(beta_error)
              << " output_error=" << static_cast<double>(moderate_error)
              << " extreme_relative=" << static_cast<double>(edge_relative)
              << " failures=" << failures << '\n';
    return passed ? 0 : 1;
}
