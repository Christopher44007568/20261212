// Streaming distance-correlation kernel.
//
// The kernel computes Euclidean distances for every ordered sample pair and
// accumulates the double-centered distance products.  It never materializes
// an n x n distance matrix.  The first pass obtains row sums; the second
// pass evaluates the centered entries with the global row/grand means.
//
// The public C ABI is intentionally small so Python can load this file with
// ctypes without a build-time Python extension dependency.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Stats {
    double value = 0.0;          // Standard distance correlation R in [0, 1].
    double squared = 0.0;        // R^2 = T / sqrt(Txx * Tyy).
    double cross_sum = 0.0;      // Sum A_ij B_ij.
    double x_self_sum = 0.0;     // Sum A_ij^2.
    double y_self_sum = 0.0;     // Sum B_ij^2.
    double x_distance_total = 0.0; // Sum over ordered distances.
    double y_distance_total = 0.0;
    long long ordered_pairs = 0;
    long long unordered_pairs = 0;
    int n = 0;
    int x_dim = 0;
    int y_dim = 0;
    int threads = 1;
    int status = 0;              // 0 ok, 2 empty, 3 one sample, 4 x constant,
                                 // 5 y constant, 6 invalid input.
    char error[256] = {};
};

void set_error(Stats* out, int status, const std::string& message) {
    out->status = status;
    std::strncpy(out->error, message.c_str(), sizeof(out->error) - 1);
    out->error[sizeof(out->error) - 1] = '\0';
}

bool finite_matrix(const double* data, int rows, int cols) {
    const long long count = static_cast<long long>(rows) * cols;
    for (long long k = 0; k < count; ++k) {
        if (!std::isfinite(data[k])) return false;
    }
    return true;
}

inline double euclidean_distance(const double* a, const double* b, int dim) {
    double sum = 0.0;
    for (int k = 0; k < dim; ++k) {
        const double diff = a[k] - b[k];
        sum += diff * diff;
    }
    return std::sqrt(sum);
}

int worker_count(int requested, int n) {
    int hardware = static_cast<int>(std::thread::hardware_concurrency());
    if (hardware <= 0) hardware = 1;
    int count = requested <= 0 ? std::min(4, hardware) : requested;
    return std::max(1, std::min(count, std::max(1, n)));
}

void run_first_pass(int begin, int end, int n, int p, int q,
                    const double* x, const double* y,
                    std::vector<double>& row_x,
                    std::vector<double>& row_y,
                    long double& raw_cross,
                    long double& total_x,
                    long double& total_y) {
    long double local_cross = 0.0L;
    long double local_total_x = 0.0L;
    long double local_total_y = 0.0L;

    for (int i = begin; i < end; ++i) {
        const double* xi = x + static_cast<long long>(i) * p;
        const double* yi = y + static_cast<long long>(i) * q;
        long double rx = 0.0L;
        long double ry = 0.0L;

        for (int j = 0; j < n; ++j) {
            const double* xj = x + static_cast<long long>(j) * p;
            const double* yj = y + static_cast<long long>(j) * q;
            const double ax = euclidean_distance(xi, xj, p);
            const double by = euclidean_distance(yi, yj, q);
            rx += static_cast<long double>(ax);
            ry += static_cast<long double>(by);
            local_cross += static_cast<long double>(ax) * static_cast<long double>(by);
            local_total_x += static_cast<long double>(ax);
            local_total_y += static_cast<long double>(by);
        }
        row_x[i] = static_cast<double>(rx);
        row_y[i] = static_cast<double>(ry);
    }

    raw_cross = local_cross;
    total_x = local_total_x;
    total_y = local_total_y;
}

void run_second_pass(int begin, int end, int n, int p, int q,
                     const double* x, const double* y,
                     const std::vector<double>& row_x,
                     const std::vector<double>& row_y,
                     long double grand_x, long double grand_y,
                     long double& cross, long double& self_x,
                     long double& self_y) {
    const long double nld = static_cast<long double>(n);
    const long double mean_x = grand_x / (nld * nld);
    const long double mean_y = grand_y / (nld * nld);
    long double local_cross = 0.0L;
    long double local_xx = 0.0L;
    long double local_yy = 0.0L;

    for (int i = begin; i < end; ++i) {
        const double* xi = x + static_cast<long long>(i) * p;
        const double* yi = y + static_cast<long long>(i) * q;
        const long double row_mean_i_x = static_cast<long double>(row_x[i]) / nld;
        const long double row_mean_i_y = static_cast<long double>(row_y[i]) / nld;

        for (int j = 0; j < n; ++j) {
            const double* xj = x + static_cast<long long>(j) * p;
            const double* yj = y + static_cast<long long>(j) * q;
            const double ax = euclidean_distance(xi, xj, p);
            const double by = euclidean_distance(yi, yj, q);
            const long double row_mean_j_x = static_cast<long double>(row_x[j]) / nld;
            const long double row_mean_j_y = static_cast<long double>(row_y[j]) / nld;

            const long double centered_x =
                static_cast<long double>(ax) - row_mean_i_x - row_mean_j_x + mean_x;
            const long double centered_y =
                static_cast<long double>(by) - row_mean_i_y - row_mean_j_y + mean_y;

            local_cross += centered_x * centered_y;
            local_xx += centered_x * centered_x;
            local_yy += centered_y * centered_y;
        }
    }

    cross = local_cross;
    self_x = local_xx;
    self_y = local_yy;
}

}  // namespace

extern "C" int dcor_compute(const double* x, int n, int p,
                           const double* y, int q, int requested_threads,
                           double* out_stats, char* error_buffer, int error_length) {
    Stats stats;
    stats.n = n;
    stats.x_dim = p;
    stats.y_dim = q;
    stats.threads = worker_count(requested_threads, std::max(n, 1));

    if (error_buffer != nullptr && error_length > 0) {
        error_buffer[0] = '\0';
    }

    if (x == nullptr || y == nullptr) {
        set_error(&stats, 6, "null input matrix");
    } else if (n < 0 || p <= 0 || q <= 0) {
        set_error(&stats, 6, "invalid sample count or dimension");
    } else if (!finite_matrix(x, n, p) || !finite_matrix(y, n, q)) {
        set_error(&stats, 6, "input contains NaN or infinity");
    } else if (n == 0) {
        stats.status = 2;
        stats.value = 0.0;
        stats.squared = 0.0;
    } else if (n == 1) {
        stats.status = 3;
        stats.value = 0.0;
        stats.squared = 0.0;
    } else {
        const int threads = stats.threads;
        std::vector<int> begins(threads), ends(threads);
        for (int t = 0; t < threads; ++t) {
            begins[t] = t * n / threads;
            ends[t] = (t + 1) * n / threads;
        }

        std::vector<double> row_x(n, 0.0), row_y(n, 0.0);
        std::vector<long double> raw_cross(threads, 0.0L);
        std::vector<long double> total_x_parts(threads, 0.0L);
        std::vector<long double> total_y_parts(threads, 0.0L);
        std::vector<std::thread> pool;

        for (int t = 0; t < threads; ++t) {
            pool.emplace_back(run_first_pass, begins[t], ends[t], n, p, q,
                              x, y, std::ref(row_x), std::ref(row_y),
                              std::ref(raw_cross[t]),
                              std::ref(total_x_parts[t]),
                              std::ref(total_y_parts[t]));
        }
        for (auto& thread : pool) thread.join();
        pool.clear();

        long double grand_x = 0.0L, grand_y = 0.0L, raw_product = 0.0L;
        for (int t = 0; t < threads; ++t) {
            grand_x += total_x_parts[t];
            grand_y += total_y_parts[t];
            raw_product += raw_cross[t];
        }
        (void)raw_product;  // The centered second pass is the stable result path.

        std::vector<long double> cross_parts(threads, 0.0L);
        std::vector<long double> xx_parts(threads, 0.0L);
        std::vector<long double> yy_parts(threads, 0.0L);
        for (int t = 0; t < threads; ++t) {
            pool.emplace_back(run_second_pass, begins[t], ends[t], n, p, q,
                              x, y, std::cref(row_x), std::cref(row_y),
                              grand_x, grand_y, std::ref(cross_parts[t]),
                              std::ref(xx_parts[t]), std::ref(yy_parts[t]));
        }
        for (auto& thread : pool) thread.join();

        long double cross = 0.0L, xx = 0.0L, yy = 0.0L;
        for (int t = 0; t < threads; ++t) {
            cross += cross_parts[t];
            xx += xx_parts[t];
            yy += yy_parts[t];
        }

        stats.cross_sum = static_cast<double>(cross);
        stats.x_self_sum = static_cast<double>(xx);
        stats.y_self_sum = static_cast<double>(yy);
        stats.x_distance_total = static_cast<double>(grand_x);
        stats.y_distance_total = static_cast<double>(grand_y);
        stats.ordered_pairs = static_cast<long long>(n) * n;
        stats.unordered_pairs = static_cast<long long>(n) * (n - 1) / 2;

        const long double denominator = std::sqrt(xx * yy);
        if (xx <= 0.0L || yy <= 0.0L || denominator == 0.0L) {
            stats.value = 0.0;
            stats.squared = 0.0;
            stats.status = (xx <= yy) ? 4 : 5;
            if (xx <= 0.0L) set_error(&stats, 4, "X distance variance is zero");
            else set_error(&stats, 5, "Y distance variance is zero");
        } else {
            long double r2 = cross / denominator;
            // Remove only floating-point roundoff at the mathematical boundaries.
            if (r2 < 0.0L && r2 > -1e-12L) r2 = 0.0L;
            if (r2 > 1.0L && r2 < 1.0L + 1e-12L) r2 = 1.0L;
            if (r2 < 0.0L || r2 > 1.0L) {
                set_error(&stats, 6, "distance correlation outside [0, 1]");
            } else {
                stats.squared = static_cast<double>(r2);
                stats.value = static_cast<double>(std::sqrt(r2));
                stats.status = 0;
            }
        }
    }

    if (out_stats != nullptr) {
        out_stats[0] = stats.value;
        out_stats[1] = stats.squared;
        out_stats[2] = stats.cross_sum;
        out_stats[3] = stats.x_self_sum;
        out_stats[4] = stats.y_self_sum;
        out_stats[5] = stats.x_distance_total;
        out_stats[6] = stats.y_distance_total;
        out_stats[7] = static_cast<double>(stats.ordered_pairs);
        out_stats[8] = static_cast<double>(stats.unordered_pairs);
        out_stats[9] = static_cast<double>(stats.status);
        out_stats[10] = static_cast<double>(stats.threads);
    }
    if (error_buffer != nullptr && error_length > 0) {
        std::strncpy(error_buffer, stats.error, static_cast<size_t>(error_length) - 1);
        error_buffer[error_length - 1] = '\0';
    }
    return stats.status;
}
extern "C" int dcor_native_version(void) { return 1; }
