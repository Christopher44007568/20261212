#include "gmm_responsibility.hpp"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

std::string sample_id(std::size_t index) {
    return "s" + std::to_string(index);
}

} // namespace

int main(int argc, char** argv) {
    std::size_t n = 1'000'000;
    std::size_t k = 4;
    std::size_t d = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string option = argv[i];
        if (option == "--samples") {
            n = static_cast<std::size_t>(std::stoull(argv[i + 1]));
        } else if (option == "--components") {
            k = static_cast<std::size_t>(std::stoull(argv[i + 1]));
        } else if (option == "--dim") {
            d = static_cast<std::size_t>(std::stoull(argv[i + 1]));
        } else {
            std::cerr << "usage: gmm_bench [--samples N] [--components K] [--dim D]\n";
            return 2;
        }
    }
    if (n == 0 || k == 0 || d == 0) {
        std::cerr << "all sizes must be positive\n";
        return 2;
    }

    gmm::Model model;
    model.dim = d;
    model.covariance_floor = 1e-300L;
    for (std::size_t c = 0; c < k; ++c) {
        gmm::Component component;
        component.id = "c" + std::to_string(c);
        component.weight = 1.0L / static_cast<long double>(k);
        component.mean.assign(d, static_cast<long double>(c));
        component.covariance.assign(d * d, 0.0L);
        for (std::size_t a = 0; a < d; ++a) {
            component.covariance[a * d + a] = 1.0L + 0.125L * c;
        }
        model.components.push_back(std::move(component));
    }

    std::mt19937_64 random(0x5eed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<gmm::Sample> samples;
    samples.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        gmm::Sample sample;
        sample.id = sample_id(i);
        sample.x.resize(d);
        for (std::size_t a = 0; a < d; ++a) {
            sample.x[a] = static_cast<long double>(normal(random));
        }
        samples.push_back(std::move(sample));
    }

    gmm::EStepResult result = gmm::e_step(model, samples);
    const double ratio = result.metrics.scratch_ratio;
    std::cout << std::setprecision(15)
              << "{"
              << "\"samples\":" << n << ","
              << "\"components\":" << k << ","
              << "\"dim\":" << d << ","
              << "\"pairs\":" << result.metrics.pair_count << ","
              << "\"seconds\":" << result.metrics.elapsed_seconds << ","
              << "\"pairs_per_second\":" << result.metrics.pairs_per_second << ","
              << "\"responsibility_bytes\":" << result.metrics.responsibility_bytes << ","
              << "\"scratch_bytes\":" << result.metrics.scratch_bytes << ","
              << "\"scratch_ratio\":" << ratio << ","
              << "\"responsibility_mass\":" << static_cast<double>(result.metrics.responsibility_mass)
              << "}\n";
    if (!(result.metrics.pairs_per_second >= 1'000'000.0)) {
        std::cerr << "throughput contract failed\n";
        return 3;
    }
    if (!(ratio < 0.20)) {
        std::cerr << "scratch-memory contract failed\n";
        return 4;
    }
    return 0;
}
