// Self-contained C++17 kernel for identity-aligned cross-correlation lag scan.
//
// The kernel receives canonical integer time coordinates and ordered values.
// For each requested lag it maintains one independent Welford accumulator.
// Pair counts and ranges belong to that lag only; no global denominator or
// N x L pair matrix is used.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kStateOk = 0;
constexpr int kStateNoPairs = 1;
constexpr int kStateSinglePair = 2;
constexpr int kStateConstantLeft = 3;
constexpr int kStateConstantRight = 4;
constexpr int kStateNonfinite = 5;
constexpr int kDuplicateOrdered = 0;
constexpr int kDuplicateCartesian = 1;

void set_error(char* error, int error_size, const std::string& message) {
    if (error == nullptr || error_size <= 0) {
        return;
    }
    const std::size_t available = static_cast<std::size_t>(error_size) - 1;
    const std::size_t copied = std::min(message.size(), available);
    std::memcpy(error, message.data(), copied);
    error[copied] = '\0';
}

struct WelfordAccumulator {
    long double count = 0.0L;
    long double mean_x = 0.0L;
    long double mean_y = 0.0L;
    long double squared_x = 0.0L;
    long double squared_y = 0.0L;
    long double cross = 0.0L;

    void add(long double x, long double y) {
        count += 1.0L;
        const long double delta_x = x - mean_x;
        mean_x += delta_x / count;
        const long double delta_x_new = x - mean_x;
        squared_x += delta_x * delta_x_new;

        const long double delta_y = y - mean_y;
        mean_y += delta_y / count;
        const long double delta_y_new = y - mean_y;
        squared_y += delta_y * delta_y_new;

        cross += delta_x * delta_y_new;
    }
};

void update_range(int64_t& minimum, int64_t& maximum, int64_t value) {
    if (minimum == std::numeric_limits<int64_t>::min() || value < minimum) {
        minimum = value;
    }
    if (maximum == std::numeric_limits<int64_t>::min() || value > maximum) {
        maximum = value;
    }
}

}  // namespace

extern "C" {

int lag_scan_native_version() {
    return 1;
}

int lag_scan_scan(
    const int64_t* x_time,
    const double* x_value,
    const int32_t* x_rank,
    const unsigned char* x_valid,
    int nx,
    const int64_t* y_time,
    const double* y_value,
    const int32_t* y_rank,
    const unsigned char* y_valid,
    int ny,
    int64_t lag_min,
    int64_t lag_max,
    int duplicate_policy,
    double* coefficients,
    int64_t* overlap_counts,
    int* states,
    int64_t* x_index_min,
    int64_t* x_index_max,
    int64_t* y_index_min,
    int64_t* y_index_max,
    int64_t* x_time_min,
    int64_t* x_time_max,
    int64_t* y_time_min,
    int64_t* y_time_max,
    int64_t* matched_time_points,
    int64_t* aligned_pair_total,
    char* error,
    int error_size
) {
    if (x_time == nullptr || x_value == nullptr || x_rank == nullptr ||
        x_valid == nullptr || y_time == nullptr || y_value == nullptr ||
        y_rank == nullptr || y_valid == nullptr || coefficients == nullptr ||
        overlap_counts == nullptr || states == nullptr ||
        x_index_min == nullptr || x_index_max == nullptr ||
        y_index_min == nullptr || y_index_max == nullptr ||
        x_time_min == nullptr || x_time_max == nullptr ||
        y_time_min == nullptr || y_time_max == nullptr ||
        matched_time_points == nullptr || aligned_pair_total == nullptr) {
        set_error(error, error_size, "null output or input pointer");
        return -1;
    }
    if (nx < 0 || ny < 0 || lag_max < lag_min) {
        set_error(error, error_size, "invalid dimensions or lag range");
        return -2;
    }
    if (duplicate_policy != kDuplicateOrdered && duplicate_policy != kDuplicateCartesian) {
        set_error(error, error_size, "unsupported duplicate policy");
        return -3;
    }

    const int64_t lag_span = lag_max - lag_min;
    const std::size_t lag_count = static_cast<std::size_t>(lag_span) + 1U;

    std::unordered_map<int64_t, std::vector<int>> y_groups;
    y_groups.reserve(static_cast<std::size_t>(ny) * 2U + 1U);
    for (int j = 0; j < ny; ++j) {
        y_groups[y_time[j]].push_back(j);
    }

    int64_t total_pairs = 0;
    const int64_t sentinel = std::numeric_limits<int64_t>::min();

    for (std::size_t out = 0; out < lag_count; ++out) {
        const int64_t lag = lag_min + static_cast<int64_t>(out);
        WelfordAccumulator accumulator;
        int64_t count = 0;
        int64_t matched_points = 0;

        int64_t xi_min = sentinel;
        int64_t xi_max = sentinel;
        int64_t yi_min = sentinel;
        int64_t yi_max = sentinel;
        int64_t xt_min = sentinel;
        int64_t xt_max = sentinel;
        int64_t yt_min = sentinel;
        int64_t yt_max = sentinel;

        int64_t current_x_key = nx > 0 ? x_time[0] : 0;
        bool current_group_matched = false;

        for (int i = 0; i < nx; ++i) {
            if (i > 0 && x_time[i] != current_x_key) {
                if (current_group_matched) {
                    ++matched_points;
                }
                current_x_key = x_time[i];
                current_group_matched = false;
            }

            const auto group_it = y_groups.find(x_time[i] + lag);
            if (group_it == y_groups.end()) {
                continue;
            }

            const std::vector<int>* pair_indices = &group_it->second;
            std::vector<int> ordered_pair;
            if (duplicate_policy == kDuplicateOrdered) {
                const int rank = x_rank[i];
                if (rank < 0 || rank >= static_cast<int>(group_it->second.size())) {
                    continue;
                }
                ordered_pair.push_back(group_it->second[static_cast<std::size_t>(rank)]);
                pair_indices = &ordered_pair;
            }

            for (int j : *pair_indices) {
                if (!x_valid[i] || !y_valid[j]) {
                    continue;
                }

                const long double x = static_cast<long double>(x_value[i]);
                const long double y = static_cast<long double>(y_value[j]);
                accumulator.add(x, y);
                ++count;
                current_group_matched = true;

                update_range(xi_min, xi_max, static_cast<int64_t>(i));
                update_range(yi_min, yi_max, static_cast<int64_t>(j));
                update_range(xt_min, xt_max, x_time[i]);
                update_range(yt_min, yt_max, y_time[j]);
            }
        }

        if (nx > 0 && current_group_matched) {
            ++matched_points;
        }

        overlap_counts[out] = count;
        matched_time_points[out] = matched_points;
        x_index_min[out] = xi_min;
        x_index_max[out] = xi_max;
        y_index_min[out] = yi_min;
        y_index_max[out] = yi_max;
        x_time_min[out] = xt_min;
        x_time_max[out] = xt_max;
        y_time_min[out] = yt_min;
        y_time_max[out] = yt_max;
        total_pairs += count;

        double coefficient = NAN;
        int state = kStateOk;
        if (count == 0) {
            state = kStateNoPairs;
        } else if (count == 1) {
            state = kStateSinglePair;
        } else if (!std::isfinite(accumulator.squared_x) ||
                   !std::isfinite(accumulator.squared_y) ||
                   !std::isfinite(accumulator.cross)) {
            state = kStateNonfinite;
        } else if (accumulator.squared_x <= 0.0L) {
            state = kStateConstantLeft;
        } else if (accumulator.squared_y <= 0.0L) {
            state = kStateConstantRight;
        } else {
            const long double denominator =
                sqrtl(accumulator.squared_x * accumulator.squared_y);
            const long double raw_coefficient = accumulator.cross / denominator;
            if (denominator <= 0.0L || !std::isfinite(raw_coefficient)) {
                state = kStateNonfinite;
            } else {
                long double clamped = raw_coefficient;
                if (count == 2) {
                    clamped = raw_coefficient >= 0.0L ? 1.0L : -1.0L;
                } else {
                    clamped = std::max(-1.0L, std::min(1.0L, clamped));
                }
                coefficient = static_cast<double>(clamped);
            }
        }

        coefficients[out] = coefficient;
        states[out] = state;
    }

    *aligned_pair_total = total_pairs;
    return 0;
}

}  // extern "C"
