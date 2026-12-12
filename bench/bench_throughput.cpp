#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <random>
#include <vector>

#include "fusion/engine.hpp"

using namespace fusion;
using clock_type = std::chrono::steady_clock;

namespace {

double run_benchmark(std::size_t sensor_count, std::size_t observations,
                     std::size_t reorder_window) {
    EngineConfig config;
    config.reorder_window = reorder_window;
    config.process_noise = 0.05;
    config.initial_variance = 1.0e5;
    config.default_measurement_variance = 0.09;
    config.strict_batch = true;

    FusionEngine<> engine(config);
    for (uint32_t sensor = 0; sensor < sensor_count; ++sensor) {
        engine.add_member(sensor);
    }

    std::mt19937_64 rng(0x12345678ULL);
    std::vector<uint64_t> versions(sensor_count, 0);
    std::vector<Observation> batch;
    batch.reserve(reorder_window);
    uint64_t sink_count = 0;
    engine.set_sink([&](const Posterior&) { ++sink_count; });

    const auto start = clock_type::now();
    double timestamp = 0.0;
    std::size_t emitted = 0;
    std::size_t rotation = 0;
    while (emitted < observations) {
        batch.clear();
        const uint32_t sensor = static_cast<uint32_t>(rng() % sensor_count);
        const uint64_t base_version = versions[sensor];
        for (std::size_t j = 0; j < reorder_window; ++j) {
            Observation obs;
            obs.sensor_id = sensor;
            obs.generation = 1;
            obs.version = base_version + j;
            obs.timestamp = timestamp;
            obs.position[0] = 0.01 * emitted;
            obs.position[1] = 0.0;
            batch.push_back(obs);
            timestamp += 0.001;
            ++emitted;
            if (emitted >= observations) break;
        }
        versions[sensor] += batch.size();
        // Deterministic within-window rotation: out of order but no rollback.
        const std::size_t shift = (rotation++ % 3) + 1;
        std::rotate(batch.begin(),
                    batch.begin() + std::min(shift, batch.size()),
                    batch.end());
        CommitResult result = engine.submit(batch);
        if (!result.committed) {
            std::fprintf(stderr, "benchmark hit unexpected rejection\n");
            return 0.0;
        }
    }
    const auto end = clock_type::now();
    const double seconds =
        std::chrono::duration<double>(end - start).count();
    const double rate = static_cast<double>(observations) / seconds;
    std::printf("sensors=%zu window=%zu applied=%llu sink=%llu time=%.4fs rate=%.0f obs/s\n",
                sensor_count, reorder_window,
                static_cast<unsigned long long>(engine.global_seq()),
                static_cast<unsigned long long>(sink_count),
                seconds, rate);
    return rate;
}

}  // namespace

int main(int argc, char** argv) {
    std::size_t observations = 2'000'000;
    if (argc > 1) observations = std::strtoull(argv[1], nullptr, 10);

    double worst = 1e300;
    worst = std::min(worst, run_benchmark(1, observations, 32));
    worst = std::min(worst, run_benchmark(4, observations, 32));
    worst = std::min(worst, run_benchmark(16, observations, 32));
    std::printf("worst steady-state rate: %.0f obs/s (target 800000)\n", worst);
    return worst >= 800'000.0 ? 0 : 2;
}
