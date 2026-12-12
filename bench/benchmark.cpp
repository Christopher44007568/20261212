#include "poisson_stream/poisson.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace poisson_stream;

namespace {

std::uint64_t next_random(std::uint64_t& state) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return state;
}

std::vector<Observation> make_data(std::size_t count, std::size_t dim) {
    std::vector<Observation> rows;
    rows.reserve(count);
    std::uint64_t state = 0x243f6a8885a308d3ULL;
    for (std::size_t i = 0; i < count; ++i) {
        Observation row;
        row.id = "bench-" + std::to_string(i);
        row.features.resize(dim);
        row.features[0] = 1.0L;
        for (std::size_t d = 1; d < dim; ++d) {
            const Real unit =
                static_cast<Real>(next_random(state) >> 11) /
                static_cast<Real>(1ULL << 53);
            row.features[d] = unit * 2.0L - 1.0L;
        }
        const Real unit =
            static_cast<Real>(next_random(state) >> 11) /
            static_cast<Real>(1ULL << 53);
        row.exposure = std::exp(unit * 2.0L - 1.0L);
        const Real rate = row.exposure * std::exp(0.2L);
        row.count = std::floor(rate + unit);
        rows.push_back(std::move(row));
    }
    return rows;
}

}  // namespace

int main() {
    constexpr std::size_t count = 1000000;
    constexpr std::size_t dim = 8;
    constexpr int repeats = 3;
    const std::vector<Observation> observations = make_data(count, dim);
    Model model(dim);
    model.beta = {-0.1L, 0.03L, -0.02L, 0.04L,
                  -0.01L, 0.02L, 0.01L, -0.03L};
    TrainerConfig config{0.001L, 0.0L, true, true, false};

    std::vector<double> rates;
    std::vector<double> times;
    double best_seconds = 0.0;
    for (int repeat = 0; repeat < repeats; ++repeat) {
        Shard shard;
        shard.shard_id = "bench-" + std::to_string(repeat);
        shard.observations = observations;
        Trainer trainer(model, config);
        const auto begin = std::chrono::steady_clock::now();
        const BatchResult batch = trainer.add_shard(shard);
        const StepResult step = trainer.step();
        const auto end = std::chrono::steady_clock::now();
        if (!step.applied || batch.observation_count != count) {
            std::cerr << "benchmark verification failed\n";
            return 1;
        }
        const double seconds =
            std::chrono::duration<double>(end - begin).count();
        const double rate = static_cast<double>(count) / seconds;
        rates.push_back(rate);
        times.push_back(seconds);
        if (repeat == 0 || seconds < best_seconds) best_seconds = seconds;
    }
    std::sort(rates.begin(), rates.end());
    std::sort(times.begin(), times.end());
    const double median = rates[rates.size() / 2];
    const double median_seconds = times[times.size() / 2];
    const double required = 900000.0;
    const bool passed = median >= required;
    std::ofstream report("artifacts/benchmark-report.json");
    report << std::setprecision(18)
           << "{\n"
           << "  \"schema\": \"poisson-stream.benchmark.v1\",\n"
           << "  \"observations\": " << count << ",\n"
           << "  \"feature_dim\": " << dim << ",\n"
           << "  \"repeats\": " << repeats << ",\n"
           << "  \"best_seconds\": " << best_seconds << ",\n"
           << "  \"median_seconds\": " << median_seconds << ",\n"
           << "  \"median_observations_per_second\": " << median << ",\n"
           << "  \"required_observations_per_second\": " << required
           << ",\n"
           << "  \"materialized_rows\": true,\n"
           << "  \"offset_and_update_checks_included\": true,\n"
           << "  \"passed\": " << (passed ? "true" : "false") << "\n"
           << "}\n";
    std::cout << std::fixed << std::setprecision(3)
              << "benchmark observations=" << count
              << " median_seconds=" << median_seconds
              << " median_obs_per_sec=" << median
              << " required=" << required
              << " passed=" << (passed ? "true" : "false") << '\n';
    return passed ? 0 : 1;
}
