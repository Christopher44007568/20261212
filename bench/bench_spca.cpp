#include "spca/spca.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

std::uint64_t splitmix64(std::uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double noise(std::uint64_t& state) {
    return static_cast<double>(splitmix64(state) >> 11) /
               static_cast<double>(1ULL << 53) *
               2.0 -
           1.0;
}

void run_case(std::size_t rows, std::size_t cols, std::size_t components) {
    std::uint64_t seed = 0x123456789abcdef0ULL;
    std::vector<double> data(rows * cols);
    for (std::size_t r = 0; r < rows; ++r) {
        const double signal = noise(seed) + noise(seed);
        for (std::size_t c = 0; c < cols; ++c) {
            data[r * cols + c] =
                signal * (c < 4 ? 1.0 - 0.1 * static_cast<double>(c) : 0.1) +
                noise(seed);
        }
    }
    spca::Config config;
    config.components = components;
    config.max_nonzero_fraction = 0.25;

    const auto start = std::chrono::steady_clock::now();
    const spca::Summary summary =
        spca::Summary::from_rows(data.data(), rows, cols, cols);
    const spca::Model model = spca::fit(summary, config);
    std::vector<double> whitened(rows * model.rank());
    std::vector<double> reconstructed(rows * cols);
    spca::whiten(model, data.data(), rows, cols, whitened.data(), model.rank());
    spca::reconstruct(model, whitened.data(), rows, model.rank(),
                      reconstructed.data(), cols);
    const auto end = std::chrono::steady_clock::now();
    const double seconds =
        std::chrono::duration<double>(end - start).count();
    const double cells = static_cast<double>(rows * cols);
    const double input_bytes =
        static_cast<double>(rows * cols * sizeof(double));
    const double state_bytes = static_cast<double>(
        summary.working_bytes() + model.working_bytes());
    std::cout << std::fixed << std::setprecision(3) << rows << ',' << cols
              << ',' << model.rank() << ',' << seconds << ','
              << cells / seconds / 1e6 << ',' << input_bytes / (1024.0 * 1024.0)
              << ',' << state_bytes / (1024.0 * 1024.0) << ','
              << state_bytes / input_bytes << '\n';
}

}  // namespace

int main() {
    std::cout << "rows,cols,rank,seconds,mcells_per_s,input_mib,"
                 "internal_state_mib,internal_state_over_input\n";
    run_case(250000, 8, 2);
    run_case(62500, 32, 3);
    run_case(25000, 64, 4);
    run_case(10000, 160, 4);
    return 0;
}
