#include "cumulative_link/ordinal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace cumulative_link;

namespace {

std::vector<Observation> make_workload(std::size_t n, std::size_t dim,
                                       const std::vector<LevelId>& levels) {
    std::vector<Observation> observations;
    observations.reserve(n);
    std::uint64_t state = 0x9e3779b97f4a7c15ULL;
    auto next = [&]() {
        state ^= state << 7;
        state ^= state >> 9;
        state ^= state << 8;
        return state;
    };
    for (std::size_t i = 0; i < n; ++i) {
        Observation observation;
        observation.features.resize(dim);
        for (std::size_t d = 0; d < dim; ++d) {
            const std::int64_t raw =
                static_cast<std::int64_t>((next() >> 20) % 2001) - 1000;
            observation.features[d] = static_cast<double>(raw) / 1000.0;
        }
        // Every level is represented, but features repeat heavily and every
        // 257th row is an exact duplicate of the preceding row.
        observation.level = levels[(i * 5 + i / 13) % levels.size()];
        if (i % 257 == 0 && i > 0) {
            observation.features = observations.back().features;
            observation.level = observations.back().level;
        }
        observation.weight = (i % 97 == 0) ? 2.0 : 1.0;
        observations.push_back(std::move(observation));
    }
    return observations;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    if (values.size() % 2 == 1) return values[middle];
    return 0.5 * (values[middle - 1] + values[middle]);
}

}  // namespace

int main(int argc, char** argv) {
    ::mkdir("artifacts", 0755);
    std::size_t n = 1000000;
    int rounds = 3;
    if (argc > 1) n = static_cast<std::size_t>(std::stoull(argv[1]));
    if (argc > 2) rounds = std::max(1, std::stoi(argv[2]));

    const std::vector<LevelId> levels = {0, 1, 2, 3, 4, 5, 6, 7};
    Model model(LevelUniverse(levels), 8);
    for (std::size_t d = 0; d < model.beta.size(); ++d) {
        model.beta[d] = 0.013 * static_cast<double>(d + 1) -
                        0.052;
    }
    for (std::size_t k = 0; k < model.thresholds.size(); ++k) {
        model.thresholds[k] = -3.0 + static_cast<double>(k);
    }
    const std::vector<Observation> observations =
        make_workload(n, model.feature_dim(), levels);

    std::vector<double> throughputs;
    double last_loss = 0.0;
    std::uint64_t last_observations = 0;
    std::size_t last_allocated = 0;
    for (int round = 0; round < rounds; ++round) {
        const auto start = std::chrono::steady_clock::now();
        BatchResult result = evaluate_batch(model, observations);
        const auto stop = std::chrono::steady_clock::now();
        const double seconds =
            std::chrono::duration<double>(stop - start).count();
        throughputs.push_back(static_cast<double>(result.observation_count) /
                              seconds);
        last_loss = result.loss_sum;
        last_observations = result.observation_count;
        last_allocated = result.cumulative.size() +
                         result.class_probability.size() +
                         result.sample_loss.size();
        if (!result.probability_order_verified) return 1;
    }

    const double median_rate = median(throughputs);
    const double gate = 700000.0;
    auto emit = [&](std::ostream& out) {
        out << std::setprecision(12);
        out << "{\n";
        out << "  \"schema\": \"cumulative_link.benchmark.v1\",\n";
        out << "  \"workload\": {\"observations\": " << last_observations
            << ", \"levels\": " << levels.size()
            << ", \"feature_dim\": " << model.feature_dim()
            << ", \"rounds\": " << rounds << "},\n";
        out << "  \"includes\": [\"all-level cumulative probabilities\", "
               "\"threshold identity\", \"loss\", \"beta gradient\", "
               "\"threshold gradient\", \"order verification\"],\n";
        out << "  \"median_observations_per_second\": " << median_rate
            << ",\n";
        out << "  \"round_observations_per_second\": [";
        for (std::size_t i = 0; i < throughputs.size(); ++i) {
            if (i) out << ", ";
            out << throughputs[i];
        }
        out << "],\n";
        out << "  \"last_loss_sum\": " << last_loss << ",\n";
        out << "  \"materialized_double_values\": " << last_allocated
            << ",\n";
        out << "  \"gate_observations_per_second\": " << gate << ",\n";
        out << "  \"passed\": "
            << (median_rate >= gate ? "true" : "false") << "\n";
        out << "}\n";
    };
    std::ofstream report("artifacts/benchmark-report.json");
    if (report) emit(report);
    emit(std::cout);
    return median_rate >= gate ? 0 : 1;
}
