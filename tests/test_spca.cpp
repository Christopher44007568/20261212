#include "spca/spca.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

int failures = 0;

void fail(const char* file, int line, const std::string& message) {
    ++failures;
    std::cerr << file << ':' << line << ": " << message << '\n';
}

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) fail(__FILE__, __LINE__, "check failed: " #condition); \
    } while (false)

#define CHECK_NEAR(actual, expected, tolerance)                              \
    do {                                                                     \
        const double a_ = static_cast<double>(actual);                       \
        const double e_ = static_cast<double>(expected);                     \
        const double t_ = static_cast<double>(tolerance);                    \
        if (!(std::fabs(a_ - e_) <= t_)) {                                   \
            fail(__FILE__, __LINE__,                                         \
                 std::string(#actual " differs from " #expected ": ") +      \
                     std::to_string(a_) + " vs " + std::to_string(e_));       \
        }                                                                    \
    } while (false)

std::uint64_t next_random(std::uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double gaussian(std::uint64_t& state) {
    const double u1 =
        std::max(1e-15, static_cast<double>(next_random(state) >> 11) /
                              static_cast<double>(1ULL << 53));
    const double u2 = static_cast<double>(next_random(state) >> 11) /
                      static_cast<double>(1ULL << 53);
    return std::sqrt(-2.0 * std::log(u1)) *
           std::cos(6.2831853071795864769 * u2);
}

std::vector<double> make_data(std::size_t rows, std::size_t cols,
                              std::uint64_t seed) {
    std::vector<double> data(rows * cols);
    for (std::size_t r = 0; r < rows; ++r) {
        const double latent = gaussian(seed);
        for (std::size_t c = 0; c < cols; ++c) {
            data[r * cols + c] =
                0.35 * gaussian(seed) +
                (c == 0 ? 2.0 : (c == 1 ? 1.5 : std::sqrt(0.02))) * latent;
        }
    }
    return data;
}

void check_close_vector(const std::vector<double>& actual,
                        const std::vector<double>& expected,
                        double tolerance, const char* label) {
    CHECK(actual.size() == expected.size());
    if (actual.size() != expected.size()) return;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (std::fabs(actual[i] - expected[i]) > tolerance) {
            fail(__FILE__, __LINE__,
                 std::string(label) + "[" + std::to_string(i) +
                     "] differs: " + std::to_string(actual[i]) + " vs " +
                     std::to_string(expected[i]));
            return;
        }
    }
}

std::size_t packed(std::size_t n, std::size_t i, std::size_t j) {
    if (i > j) std::swap(i, j);
    return i * n - i * (i - 1) / 2 + (j - i);
}

struct ReferenceEigen {
    std::vector<long double> vector;
    long double value = 0.0L;
};

ReferenceEigen long_double_leading(const std::vector<double>& data,
                                   std::size_t rows, std::size_t cols) {
    std::vector<long double> mean(cols, 0.0L);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            mean[c] += static_cast<long double>(data[r * cols + c]);
        }
    }
    for (long double& value : mean) value /= static_cast<long double>(rows);
    std::vector<long double> sigma(cols, 0.0L);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const long double d =
                static_cast<long double>(data[r * cols + c]) - mean[c];
            sigma[c] += d * d;
        }
    }
    for (long double& value : sigma) {
        value = std::sqrt(value / static_cast<long double>(rows));
    }
    std::vector<long double> a(cols * cols, 0.0L);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t i = 0; i < cols; ++i) {
            const long double left =
                (static_cast<long double>(data[r * cols + i]) - mean[i]) /
                sigma[i];
            for (std::size_t j = 0; j < cols; ++j) {
                const long double right =
                    (static_cast<long double>(data[r * cols + j]) - mean[j]) /
                    sigma[j];
                a[i * cols + j] += left * right;
            }
        }
    }
    for (long double& value : a) {
        value /= static_cast<long double>(rows);
    }
    std::vector<long double> vectors(cols * cols, 0.0L);
    for (std::size_t i = 0; i < cols; ++i) vectors[i * cols + i] = 1.0L;
    for (std::size_t sweep = 0; sweep < 100; ++sweep) {
        long double off = 0.0L;
        for (std::size_t i = 0; i < cols; ++i) {
            for (std::size_t j = i + 1; j < cols; ++j) {
                off += std::fabs(a[i * cols + j]);
            }
        }
        if (off < 1e-28L) break;
        for (std::size_t i = 0; i < cols; ++i) {
            for (std::size_t j = i + 1; j < cols; ++j) {
                const long double aij = a[i * cols + j];
                if (aij == 0.0L) continue;
                const long double aii = a[i * cols + i];
                const long double ajj = a[j * cols + j];
                const long double theta = (ajj - aii) / (2.0L * aij);
                const long double t =
                    (theta >= 0.0L ? 1.0L : -1.0L) /
                    (std::fabs(theta) + std::sqrt(1.0L + theta * theta));
                const long double c = 1.0L / std::sqrt(1.0L + t * t);
                const long double s = t * c;
                for (std::size_t k = 0; k < cols; ++k) {
                    if (k == i || k == j) continue;
                    const long double aik = a[k * cols + i];
                    const long double akj = a[k * cols + j];
                    const long double ni = c * aik - s * akj;
                    const long double nj = s * aik + c * akj;
                    a[k * cols + i] = a[i * cols + k] = ni;
                    a[k * cols + j] = a[j * cols + k] = nj;
                }
                a[i * cols + i] =
                    c * c * aii - 2.0L * s * c * aij + s * s * ajj;
                a[j * cols + j] =
                    s * s * aii + 2.0L * s * c * aij + c * c * ajj;
                a[i * cols + j] = a[j * cols + i] = 0.0L;
                for (std::size_t k = 0; k < cols; ++k) {
                    const long double vik = vectors[k * cols + i];
                    const long double vkj = vectors[k * cols + j];
                    vectors[k * cols + i] = c * vik - s * vkj;
                    vectors[k * cols + j] = s * vik + c * vkj;
                }
            }
        }
    }
    std::size_t best = 0;
    for (std::size_t i = 1; i < cols; ++i) {
        if (a[i * cols + i] > a[best * cols + best]) best = i;
    }
    ReferenceEigen result;
    result.value = a[best * cols + best];
    result.vector.resize(cols);
    for (std::size_t i = 0; i < cols; ++i) {
        result.vector[i] = vectors[i * cols + best];
    }
    std::size_t largest = 0;
    for (std::size_t i = 1; i < cols; ++i) {
        if (std::fabs(result.vector[i]) >
            std::fabs(result.vector[largest])) {
            largest = i;
        }
    }
    if (result.vector[largest] < 0.0L) {
        for (long double& value : result.vector) value = -value;
    }
    return result;
}

void test_summary_merge_matches_long_double() {
    constexpr std::size_t kRows = 31;
    constexpr std::size_t kCols = 6;
    std::vector<double> data = make_data(kRows, kCols, 11);
    for (std::size_t r = 0; r < kRows; ++r) {
        data[r * kCols + 0] *= 1e6;
        data[r * kCols + 1] += 1e8;
    }
    const spca::Summary whole = spca::Summary::from_rows(
        data.data(), kRows, kCols, kCols);
    spca::Summary merged = spca::Summary::from_rows(
        data.data(), 7, kCols, kCols);
    merged.merge_inplace(spca::Summary::from_rows(
        data.data() + 7 * kCols, 9, kCols, kCols));
    merged.merge_inplace(spca::Summary::from_rows(
        data.data() + 16 * kCols, 15, kCols, kCols));

    std::vector<long double> mean(kCols, 0.0L);
    for (std::size_t r = 0; r < kRows; ++r) {
        for (std::size_t c = 0; c < kCols; ++c) {
            mean[c] += static_cast<long double>(data[r * kCols + c]);
        }
    }
    for (long double& value : mean) value /= static_cast<long double>(kRows);
    std::vector<long double> covariance(kCols * kCols, 0.0L);
    for (std::size_t r = 0; r < kRows; ++r) {
        for (std::size_t i = 0; i < kCols; ++i) {
            for (std::size_t j = 0; j < kCols; ++j) {
                covariance[i * kCols + j] +=
                    (static_cast<long double>(data[r * kCols + i]) - mean[i]) *
                    (static_cast<long double>(data[r * kCols + j]) - mean[j]);
            }
        }
    }
    for (std::size_t c = 0; c < kCols; ++c) {
        const double scale = std::max(1.0, std::fabs(static_cast<double>(mean[c])));
        CHECK_NEAR(merged.mean[c], whole.mean[c], 1e-12 * scale);
        CHECK_NEAR(merged.mean[c], static_cast<double>(mean[c]),
                   1e-12 * scale);
    }
    for (std::size_t i = 0; i < kCols; ++i) {
        for (std::size_t j = i; j < kCols; ++j) {
            const double reference =
                static_cast<double>(covariance[i * kCols + j]);
            const double value = merged.covariance[packed(kCols, i, j)];
            CHECK_NEAR(value, reference, 2e-7 * std::max(1.0, std::fabs(reference)));
            CHECK_NEAR(value, whole.covariance[packed(kCols, i, j)],
                       1e-8 * std::max(1.0, std::fabs(value)));
        }
    }
    CHECK(merged.rows == kRows);
    CHECK(merged.working_bytes() > 0);
}

void test_direction_matches_long_double_reference() {
    constexpr std::size_t kRows = 233;
    constexpr std::size_t kCols = 6;
    std::vector<double> data = make_data(kRows, kCols, 12);
    for (std::size_t r = 0; r < kRows; ++r) {
        data[r * kCols + 2] *= 1e7;
        data[r * kCols + 4] += 3e5;
    }
    spca::Config config;
    config.components = 1;
    config.max_nonzero_fraction = 1.0;
    const spca::Model model =
        spca::fit(data.data(), kRows, kCols, kCols, config);
    const ReferenceEigen reference =
        long_double_leading(data, kRows, kCols);
    CHECK(model.rank() == 1);
    if (model.rank() != 1) return;
    CHECK_NEAR(model.components[0].eigenvalue,
               static_cast<double>(reference.value), 1e-9);
    for (std::size_t c = 0; c < kCols; ++c) {
        CHECK_NEAR(model.components[0].loadings[c],
                   static_cast<double>(reference.vector[c]), 1e-9);
    }
}

void test_basic_sparse_whitening() {
    constexpr std::size_t kRows = 400;
    constexpr std::size_t kDataCols = 6;
    constexpr std::size_t kCols = kDataCols + 2;
    const std::vector<double> source = make_data(kRows, kDataCols, 22);
    std::vector<double> data(kRows * kCols);
    for (std::size_t r = 0; r < kRows; ++r) {
        for (std::size_t c = 0; c < kDataCols; ++c) {
            data[r * kCols + c] = source[r * kDataCols + c];
        }
        data[r * kCols + kDataCols] = 7.0;
        data[r * kCols + kDataCols + 1] = 0.0;
    }
    spca::Config config;
    config.components = 1;
    config.max_nonzero_fraction = 0.5;
    const spca::Model model = spca::fit(data.data(), kRows, kCols, kCols, config);
    CHECK(model.rank() == 1);
    if (model.rank() != 1) return;
    CHECK(model.components[0].support.size() == 3);
    for (std::size_t index : model.components[0].support) {
        CHECK(index < kDataCols);
    }
    CHECK(!model.active[kDataCols]);
    CHECK(!model.active[kDataCols + 1]);
    CHECK(model.components[0].direction_id.size() == 32);
    std::size_t best = 0;
    for (std::size_t c = 1; c < kDataCols; ++c) {
        if (std::fabs(model.components[0].loadings[c]) >
            std::fabs(model.components[0].loadings[best])) {
            best = c;
        }
    }
    CHECK(model.components[0].loadings[best] > 0.0);

    double feature_sum = 0.0;
    for (double value : model.feature_variance) feature_sum += value;
    CHECK_NEAR(feature_sum, model.original_total_variance, 1e-12);
    CHECK_NEAR(model.total_variance, 6.0, 1e-15);
    CHECK_NEAR(model.components[0].explained_variance,
               model.components[0].eigenvalue, 1e-15);
    CHECK_NEAR(model.components[0].explained_ratio,
               model.components[0].eigenvalue / model.total_variance, 1e-12);
    CHECK_NEAR(model.retained_variance + model.tail_variance,
               model.total_variance, 1e-12);
    CHECK(model.tail_variance > 0.0);
    CHECK(model.feature_variance[kDataCols] == 0.0);

    std::vector<double> whitened(kRows);
    spca::whiten(model, data.data(), kRows, kCols, whitened.data(), 1);
    long double mean = 0.0L;
    for (double value : whitened) mean += value;
    mean /= static_cast<long double>(kRows);
    long double variance = 0.0L;
    for (double value : whitened) {
        variance += (static_cast<long double>(value) - mean) *
                    (static_cast<long double>(value) - mean);
    }
    variance /= static_cast<long double>(kRows);
    CHECK_NEAR(variance, 1.0, 1e-10);
}

void test_sign_does_not_change_identity() {
    constexpr std::size_t kRows = 240;
    constexpr std::size_t kCols = 5;
    const std::vector<double> data = make_data(kRows, kCols, 33);
    spca::Config config;
    config.components = 1;
    config.max_nonzero_fraction = 0.8;
    spca::Model model = spca::fit(data.data(), kRows, kCols, kCols, config);
    CHECK(model.rank() == 1);
    if (model.rank() != 1) return;
    const std::string direction_id = model.direction_id;
    const std::string component_id = model.components[0].direction_id;
    const std::string reconstruction_id = model.reconstruction_id;
    std::vector<double> old_w(kRows);
    std::vector<double> old_xhat(kRows * kCols);
    spca::whiten(model, data.data(), kRows, kCols, old_w.data(), 1);
    spca::reconstruct(model, old_w.data(), kRows, 1, old_xhat.data(), kCols);

    model.flip_sign(0, -1.0);
    CHECK(model.direction_id == direction_id);
    CHECK(model.components[0].direction_id == component_id);
    CHECK(model.reconstruction_id == reconstruction_id);

    std::vector<double> new_w(kRows);
    std::vector<double> new_xhat(kRows * kCols);
    spca::whiten(model, data.data(), kRows, kCols, new_w.data(), 1);
    spca::reconstruct(model, new_w.data(), kRows, 1, new_xhat.data(), kCols);
    // The flipped whitened coordinates intentionally have the opposite sign.
    for (double& value : new_w) value = -value;
    check_close_vector(new_w, old_w, 1e-14, "whitened magnitude");
    check_close_vector(new_xhat, old_xhat, 1e-12, "reconstruction");
}

void test_constant_and_empty_columns() {
    constexpr std::size_t kRows = 80;
    constexpr std::size_t kCols = 5;
    std::vector<double> data(kRows * kCols, 0.0);
    for (std::size_t r = 0; r < kRows; ++r) {
        data[r * kCols + 0] = 3.0;
        data[r * kCols + 1] = 0.0;
        data[r * kCols + 2] = 1e9;
        data[r * kCols + 3] = static_cast<double>(r) - 40.0;
        data[r * kCols + 4] = static_cast<double>((r * 7) % 11);
    }
    const spca::Model model = spca::fit(data.data(), kRows, kCols, kCols);
    CHECK(model.rank() == 1);
    CHECK(!model.active[0]);
    CHECK(!model.active[1]);
    CHECK(!model.active[2]);
    CHECK(model.active[3]);
    CHECK(model.active[4]);
    for (std::size_t index : model.components[0].support) {
        CHECK(index != 0 && index != 1 && index != 2);
    }
    CHECK_NEAR(model.feature_variance[0], 0.0, 0.0);
    CHECK_NEAR(model.feature_variance[1], 0.0, 0.0);
    CHECK_NEAR(model.feature_variance[2], 0.0, 0.0);
    std::vector<double> whitened(kRows);
    spca::whiten(model, data.data(), kRows, kCols, whitened.data(), 1);
    for (double value : whitened) CHECK(std::isfinite(value));

    std::vector<double> constant(kRows * 3, 4.5);
    const spca::Model none =
        spca::fit(constant.data(), kRows, 3, 3);
    CHECK(none.rank() == 0);
    CHECK_NEAR(none.total_variance, 0.0, 0.0);
    CHECK_NEAR(none.tail_variance, 0.0, 0.0);
    for (std::uint8_t active : none.active) CHECK(active == 0);

    const spca::Model empty = spca::fit(nullptr, 0, 3, 3);
    CHECK(empty.rank() == 0);
    CHECK(empty.total_variance == 0.0);
    const spca::Model no_columns = spca::fit(nullptr, 0, 0, 0);
    CHECK(no_columns.rank() == 0);
}

void test_duplicate_samples() {
    constexpr std::size_t kUnique = 9;
    constexpr std::size_t kCols = 4;
    std::vector<double> unique = make_data(kUnique, kCols, 44);
    const spca::Summary unique_summary =
        spca::Summary::from_rows(unique.data(), kUnique, kCols, kCols);
    std::vector<double> repeated;
    repeated.reserve(kUnique * 20 * kCols);
    for (std::size_t r = 0; r < kUnique; ++r) {
        for (std::size_t copy = 0; copy < 20; ++copy) {
            for (std::size_t c = 0; c < kCols; ++c) {
                repeated.push_back(unique[r * kCols + c]);
            }
        }
    }
    const spca::Summary repeated_summary = spca::Summary::from_rows(
        repeated.data(), kUnique * 20, kCols, kCols);
    for (std::size_t c = 0; c < kCols; ++c) {
        CHECK_NEAR(repeated_summary.mean[c], unique_summary.mean[c], 1e-12);
        CHECK_NEAR(repeated_summary.m2[c], unique_summary.m2[c] * 20.0,
                   1e-9 * std::max(1.0, unique_summary.m2[c] * 20.0));
    }
    const spca::Model a =
        spca::fit(unique.data(), kUnique, kCols, kCols);
    const spca::Model b = spca::fit(repeated.data(), kUnique * 20, kCols, kCols);
    CHECK(a.rank() == b.rank());
    check_close_vector(a.components[0].loadings,
                       b.components[0].loadings, 1e-9, "duplicate loadings");
    CHECK_NEAR(a.components[0].eigenvalue, b.components[0].eigenvalue, 1e-9);

    std::vector<double> identical(50 * 3, 2.25);
    CHECK(spca::fit(identical.data(), 50, 3, 3).rank() == 0);
}

void test_scale_jump() {
    constexpr std::size_t kRows = 180;
    constexpr std::size_t kCols = 4;
    const std::vector<double> base = make_data(kRows, kCols, 55);
    std::vector<double> scaled = base;
    for (std::size_t r = 0; r < kRows; ++r) {
        scaled[r * kCols + 0] *= 1e9;
        scaled[r * kCols + 1] *= 1e-9;
        scaled[r * kCols + 2] += 1e7;
    }
    spca::Config config;
    config.components = 2;
    config.max_nonzero_fraction = 0.75;
    const spca::Model a = spca::fit(base.data(), kRows, kCols, kCols, config);
    const spca::Model b =
        spca::fit(scaled.data(), kRows, kCols, kCols, config);
    CHECK(a.rank() == b.rank());
    CHECK(a.direction_id == b.direction_id);
    CHECK(a.reconstruction_id == b.reconstruction_id);
    for (std::size_t c = 0; c < a.rank(); ++c) {
        check_close_vector(a.components[c].loadings,
                           b.components[c].loadings, 1e-8,
                           "scale-stable loadings");
        CHECK_NEAR(a.components[c].eigenvalue,
                   b.components[c].eigenvalue, 1e-8);
    }
}

void test_partitioned_sparse_solution() {
    constexpr std::size_t kRows = 503;
    constexpr std::size_t kCols = 11;
    const std::vector<double> data = make_data(kRows, kCols, 66);
    spca::Config config;
    config.components = 3;
    config.max_nonzero_fraction = 0.45;
    const spca::Model central =
        spca::fit(data.data(), kRows, kCols, kCols, config);

    const std::size_t cuts[] = {0, 37, 91, 92, 210, 211, 399, 503};
    spca::Summary merged;
    for (std::size_t i = 0; i + 1 < sizeof(cuts) / sizeof(cuts[0]); ++i) {
        const std::size_t rows = cuts[i + 1] - cuts[i];
        spca::Summary part = spca::Summary::from_rows(
            data.data() + cuts[i] * kCols, rows, kCols, kCols);
        merged.merge_inplace(part);
    }
    const spca::Model distributed = spca::fit(merged, config);
    CHECK(central.rank() == distributed.rank());
    CHECK(central.direction_id == distributed.direction_id);
    CHECK(central.reconstruction_id == distributed.reconstruction_id);
    for (std::size_t c = 0; c < central.rank(); ++c) {
        check_close_vector(central.components[c].loadings,
                           distributed.components[c].loadings, 1e-8,
                           "partitioned loadings");
        CHECK_NEAR(central.components[c].eigenvalue,
                   distributed.components[c].eigenvalue, 1e-8);
    }
    CHECK_NEAR(central.total_variance, distributed.total_variance, 1e-8);
    CHECK_NEAR(central.tail_variance, distributed.tail_variance, 1e-8);
    std::vector<double> left(kRows * central.rank());
    std::vector<double> right(kRows * distributed.rank());
    spca::whiten(central, data.data(), kRows, kCols, left.data(), central.rank());
    spca::whiten(distributed, data.data(), kRows, kCols, right.data(),
                 distributed.rank());
    check_close_vector(left, right, 1e-7, "partitioned whitening");
}

void test_tail_variance_is_counted() {
    constexpr std::size_t kRows = 320;
    constexpr std::size_t kCols = 34;
    std::uint64_t seed = 77;
    std::vector<double> data(kRows * kCols);
    for (std::size_t r = 0; r < kRows; ++r) {
        const double signal = gaussian(seed);
        for (std::size_t c = 0; c < kCols; ++c) {
            const double loading =
                c < 3 ? (3.0 - static_cast<double>(c) * 0.7)
                      : 0.01 * static_cast<double>(c);
            data[r * kCols + c] = loading * signal + gaussian(seed);
        }
    }
    spca::Config config;
    config.components = 1;
    config.max_nonzero_fraction = 0.15;
    const spca::Model model =
        spca::fit(data.data(), kRows, kCols, kCols, config);
    CHECK(model.rank() == 1);
    CHECK(model.feature_variance.size() == kCols);
    long double total = 0.0L;
    for (double value : model.feature_variance) total += value;
    CHECK_NEAR(model.original_total_variance, static_cast<double>(total), 1e-12);
    CHECK_NEAR(model.total_variance, static_cast<double>(kCols), 1e-15);
    CHECK(model.feature_variance.back() > 0.0);
    CHECK(model.tail_variance > 0.0);
    CHECK_NEAR(model.retained_variance,
               model.components[0].eigenvalue, 1e-15);
    CHECK_NEAR(model.retained_variance + model.tail_variance,
               model.total_variance, 1e-12);
    CHECK_NEAR(model.retained_ratio,
               model.retained_variance / model.total_variance, 1e-12);
    for (std::size_t index : model.components[0].support) {
        CHECK(index < kCols);
    }
}

double whitening_loss(const spca::Model& model, const std::vector<double>& data,
                      std::size_t rows, std::size_t cols,
                      const std::vector<double>& gradient) {
    std::vector<double> whitened(rows * model.rank());
    spca::whiten(model, data.data(), rows, cols, whitened.data(), model.rank());
    double loss = 0.0;
    for (std::size_t i = 0; i < whitened.size(); ++i) {
        loss += whitened[i] * gradient[i];
    }
    return loss;
}

double reconstruction_loss(const spca::Model& model,
                           const std::vector<double>& data, std::size_t rows,
                           std::size_t cols,
                           const std::vector<double>& gradient) {
    std::vector<double> whitened(rows * model.rank());
    std::vector<double> reconstructed(rows * cols);
    spca::whiten(model, data.data(), rows, cols, whitened.data(), model.rank());
    spca::reconstruct(model, whitened.data(), rows, model.rank(),
                      reconstructed.data(), cols);
    double loss = 0.0;
    for (std::size_t i = 0; i < reconstructed.size(); ++i) {
        loss += reconstructed[i] * gradient[i];
    }
    return loss;
}

void test_reverse_gradients() {
    constexpr std::size_t kRows = 13;
    constexpr std::size_t kCols = 6;
    std::vector<double> data = make_data(kRows, kCols, 88);
    for (std::size_t r = 0; r < kRows; ++r) data[r * kCols + 5] = 9.0;
    spca::Config config;
    config.components = 2;
    config.max_nonzero_fraction = 0.75;
    const spca::Model model =
        spca::fit(data.data(), kRows, kCols, kCols, config);
    CHECK(model.rank() == 2);
    for (std::size_t c = 0; c < model.rank(); ++c) {
        for (std::size_t j = 0; j < kCols; ++j) {
            if (model.scale[j] == 0.0) continue;
            CHECK_NEAR(model.components[c].direction[j],
                       model.components[c].loadings[j] / model.scale[j],
                       1e-15);
        }
    }
    std::vector<double> grad_w(kRows * model.rank());
    for (std::size_t i = 0; i < grad_w.size(); ++i) {
        grad_w[i] = std::sin(0.7 * static_cast<double>(i) + 0.2);
    }
    std::vector<double> analytic(kRows * kCols);
    spca::backward_whiten(model, grad_w.data(), kRows, model.rank(),
                          analytic.data(), kCols);
    const double epsilon = 1e-6;
    for (std::size_t r = 0; r < kRows; r += 4) {
        for (std::size_t c = 0; c < kCols; ++c) {
            std::vector<double> plus = data;
            std::vector<double> minus = data;
            plus[r * kCols + c] += epsilon;
            minus[r * kCols + c] -= epsilon;
            const double numeric =
                (whitening_loss(model, plus, kRows, kCols, grad_w) -
                 whitening_loss(model, minus, kRows, kCols, grad_w)) /
                (2.0 * epsilon);
            CHECK_NEAR(analytic[r * kCols + c], numeric, 2e-5);
        }
    }
    CHECK_NEAR(analytic[5], 0.0, 0.0);

    std::vector<double> grad_xhat(kRows * kCols);
    for (std::size_t i = 0; i < grad_xhat.size(); ++i) {
        grad_xhat[i] = std::cos(0.31 * static_cast<double>(i) + 0.4);
    }
    std::fill(analytic.begin(), analytic.end(), 0.0);
    spca::backward_reconstruct(model, grad_xhat.data(), kRows, kCols,
                               analytic.data(), kCols);
    std::vector<double> chained_w(kRows * model.rank(), 0.0);
    for (std::size_t r = 0; r < kRows; ++r) {
        for (std::size_t c = 0; c < model.rank(); ++c) {
            for (std::size_t j = 0; j < kCols; ++j) {
                chained_w[r * model.rank() + c] +=
                    model.components[c].loadings[j] * model.scale[j] *
                    grad_xhat[r * kCols + j] *
                    std::sqrt(model.components[c].eigenvalue);
            }
        }
    }
    std::vector<double> chained(kRows * kCols, 0.0);
    spca::backward_whiten(model, chained_w.data(), kRows, model.rank(),
                          chained.data(), kCols);
    check_close_vector(analytic, chained, 1e-12, "reconstruction chain");
    for (std::size_t r = 0; r < kRows; r += 4) {
        for (std::size_t c = 0; c < kCols; ++c) {
            std::vector<double> plus = data;
            std::vector<double> minus = data;
            plus[r * kCols + c] += epsilon;
            minus[r * kCols + c] -= epsilon;
            const double numeric =
                (reconstruction_loss(model, plus, kRows, kCols, grad_xhat) -
                 reconstruction_loss(model, minus, kRows, kCols, grad_xhat)) /
                (2.0 * epsilon);
            CHECK_NEAR(analytic[r * kCols + c], numeric, 2e-5);
        }
    }
    CHECK_NEAR(analytic[5], 0.0, 0.0);
}

void test_boundaries_and_degenerate_spectrum() {
    const double one_by_one[] = {7.0};
    CHECK(spca::fit(one_by_one, 1, 1, 1).rank() == 0);

    std::vector<double> one_column(101);
    for (std::size_t i = 0; i < one_column.size(); ++i) {
        one_column[i] = static_cast<double>(i) - 50.0;
    }
    const spca::Model column =
        spca::fit(one_column.data(), one_column.size(), 1, 1);
    CHECK(column.rank() == 1);
    if (column.rank() == 1) {
        CHECK(column.components[0].support.size() == 1);
        CHECK_NEAR(column.components[0].explained_ratio, 1.0, 1e-12);
        std::vector<double> whitened(one_column.size());
        spca::whiten(column, one_column.data(), one_column.size(), 1,
                     whitened.data(), 1);
        long double mean = 0.0L;
        for (double value : whitened) mean += value;
        mean /= static_cast<long double>(whitened.size());
        long double variance = 0.0L;
        for (double value : whitened) {
            variance += (static_cast<long double>(value) - mean) *
                        (static_cast<long double>(value) - mean);
        }
        variance /= static_cast<long double>(whitened.size());
        CHECK_NEAR(variance, 1.0, 1e-9);
    }

    constexpr std::size_t kRows = 260;
    constexpr std::size_t kCols = 4;
    std::vector<double> crossing(kRows * kCols);
    std::uint64_t seed = 99;
    for (std::size_t r = 0; r < kRows; ++r) {
        const double t = static_cast<double>(r) /
                         static_cast<double>(kRows - 1) * 2.0 - 1.0;
        const double first = t * 0.9 + 0.01 * gaussian(seed);
        const double second = t * 0.899999 + 0.01 * gaussian(seed);
        crossing[r * kCols + 0] = first + second;
        crossing[r * kCols + 1] = first - second;
        crossing[r * kCols + 2] = gaussian(seed);
        crossing[r * kCols + 3] = gaussian(seed);
    }
    const spca::Model whole =
        spca::fit(crossing.data(), kRows, kCols, kCols);
    spca::Summary reverse;
    reverse.merge_inplace(spca::Summary::from_rows(
        crossing.data() + 130 * kCols, 130, kCols, kCols));
    reverse.merge_inplace(spca::Summary::from_rows(
        crossing.data(), 130, kCols, kCols));
    const spca::Model merged = spca::fit(reverse);
    CHECK(whole.rank() == merged.rank());
    CHECK(whole.reconstruction_id == merged.reconstruction_id);
    check_close_vector(whole.components[0].loadings,
                       merged.components[0].loadings, 1e-8,
                       "near-degenerate loadings");
}

}  // namespace

#define RUN(test)                                                            \
    do {                                                                     \
        const int before = failures;                                         \
        test();                                                              \
        std::cout << (failures == before ? "[ok] " : "[FAIL] ") << #test     \
                  << '\n';                                                   \
    } while (false)

int main() {
    RUN(test_summary_merge_matches_long_double);
    RUN(test_direction_matches_long_double_reference);
    RUN(test_basic_sparse_whitening);
    RUN(test_sign_does_not_change_identity);
    RUN(test_constant_and_empty_columns);
    RUN(test_duplicate_samples);
    RUN(test_scale_jump);
    RUN(test_partitioned_sparse_solution);
    RUN(test_tail_variance_is_counted);
    RUN(test_reverse_gradients);
    RUN(test_boundaries_and_degenerate_spectrum);
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "all tests passed\n";
    return 0;
}
