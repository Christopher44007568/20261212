#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

extern "C" {

struct MisqrtStats {
  int n;
  int policy;
  int symmetrize;
  int compute_gradient;
  int jacobi_sweeps;
  int positive_count;
  int negative_count;
  int zero_count;
  double input_asymmetry_fro_rel;
  double jacobi_off_norm;
  double max_abs_eigenvalue;
  double min_eigenvalue;
  double max_eigenvalue;
  double min_positive_eigenvalue;
  double condition_number;
  double residual_max_abs;
  double residual_fro;
  double residual_relative_fro;
  double reconstruction_max_abs;
  double reconstruction_fro;
  double output_symmetry_max_abs;
  double gradient_symmetry_max_abs;
  double native_scratch_bytes;
  double elapsed_seconds;
};

}

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr double kTiny = std::numeric_limits<double>::min();
thread_local std::vector<double> last_eigenvectors;
thread_local std::vector<double> last_residual;

inline double off_norm(const std::vector<double>& a, int n) {
  long double total = 0.0L;
  for (int i = 0; i < n; ++i) {
    const double* row = a.data() + static_cast<std::size_t>(i) * n;
    for (int j = i + 1; j < n; ++j) {
      const long double value = row[j];
      total += value * value;
    }
  }
  return static_cast<double>(std::sqrt(total));
}

inline double fro_norm(const std::vector<double>& a) {
  long double total = 0.0L;
  for (double value : a) {
    total += static_cast<long double>(value) * value;
  }
  return static_cast<double>(std::sqrt(total));
}

inline double max_abs(const std::vector<double>& a) {
  double result = 0.0;
  for (double value : a) {
    result = std::max(result, std::abs(value));
  }
  return result;
}

inline bool finite_matrix(const double* matrix, int n) {
  if (matrix == nullptr || n < 0) {
    return false;
  }
  const std::size_t count = static_cast<std::size_t>(n) * n;
  for (std::size_t index = 0; index < count; ++index) {
    if (!std::isfinite(matrix[index])) {
      return false;
    }
  }
  return true;
}

inline void fill_stats(MisqrtStats* stats) {
  if (stats == nullptr) {
    return;
  }
  std::memset(stats, 0, sizeof(MisqrtStats));
  stats->condition_number = std::numeric_limits<double>::infinity();
  stats->min_eigenvalue = std::numeric_limits<double>::quiet_NaN();
  stats->max_eigenvalue = std::numeric_limits<double>::quiet_NaN();
  stats->min_positive_eigenvalue = std::numeric_limits<double>::quiet_NaN();
  stats->max_abs_eigenvalue = std::numeric_limits<double>::quiet_NaN();
}

int jacobi_eigen(std::vector<double>& work, std::vector<double>& vectors, int n, MisqrtStats* stats) {
  vectors.assign(static_cast<std::size_t>(n) * n, 0.0);
  for (int i = 0; i < n; ++i) {
    vectors[static_cast<std::size_t>(i) * n + i] = 1.0;
  }
  int sweeps = 0;
  for (; sweeps < 100; ++sweeps) {
    const double off = off_norm(work, n);
    if (stats != nullptr) {
      stats->jacobi_off_norm = off;
    }
    const double scale = std::max(fro_norm(work), kTiny);
    if (off <= 8.0 * kEps * scale) {
      break;
    }
    for (int p = 0; p < n; ++p) {
      for (int q = p + 1; q < n; ++q) {
        const std::size_t pp = static_cast<std::size_t>(p) * n + p;
        const std::size_t qq = static_cast<std::size_t>(q) * n + q;
        const std::size_t pq = static_cast<std::size_t>(p) * n + q;
        const std::size_t qp = static_cast<std::size_t>(q) * n + p;
        const double apq = work[pq];
        if (apq == 0.0) {
          continue;
        }
        const double app = work[pp];
        const double aqq = work[qq];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = tau >= 0.0
            ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
            : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        for (int k = 0; k < n; ++k) {
          if (k == p || k == q) {
            continue;
          }
          const std::size_t kp = static_cast<std::size_t>(k) * n + p;
          const std::size_t kq = static_cast<std::size_t>(k) * n + q;
          const double akp = work[kp];
          const double akq = work[kq];
          const double next_kp = c * akp - s * akq;
          const double next_kq = s * akp + c * akq;
          work[kp] = next_kp;
          work[static_cast<std::size_t>(p) * n + k] = next_kp;
          work[kq] = next_kq;
          work[static_cast<std::size_t>(q) * n + k] = next_kq;
        }
        work[pp] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        work[qq] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        work[pq] = 0.0;
        work[qp] = 0.0;
        for (int k = 0; k < n; ++k) {
          const std::size_t kp = static_cast<std::size_t>(k) * n + p;
          const std::size_t kq = static_cast<std::size_t>(k) * n + q;
          const double vkp = vectors[kp];
          const double vkq = vectors[kq];
          vectors[kp] = c * vkp - s * vkq;
          vectors[kq] = s * vkp + c * vkq;
        }
      }
    }
  }
  if (stats != nullptr) {
    stats->jacobi_sweeps = sweeps;
    stats->jacobi_off_norm = off_norm(work, n);
  }
  std::vector<int> order(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    order[i] = i;
  }
  std::sort(order.begin(), order.end(), [&](int lhs, int rhs) {
    return work[static_cast<std::size_t>(lhs) * n + lhs] <
           work[static_cast<std::size_t>(rhs) * n + rhs];
  });
  std::vector<double> values(static_cast<std::size_t>(n));
  std::vector<double> sorted(static_cast<std::size_t>(n) * n);
  for (int i = 0; i < n; ++i) {
    const int source = order[i];
    values[i] = work[static_cast<std::size_t>(source) * n + source];
    for (int row = 0; row < n; ++row) {
      sorted[static_cast<std::size_t>(row) * n + i] =
          vectors[static_cast<std::size_t>(row) * n + source];
    }
  }
  vectors.swap(sorted);
  for (int i = 0; i < n; ++i) {
    work[static_cast<std::size_t>(i) * n + i] = values[i];
  }
  return sweeps;
}

}  // namespace

extern "C" int misqrt_transform(
    const double* input,
    int n,
    int policy,
    int symmetrize,
    int compute_gradient,
    const double* upstream,
    double* output,
    double* gradient,
    double* eigenvalues,
    MisqrtStats* stats) {
  const auto started = std::chrono::steady_clock::now();
  fill_stats(stats);
  if (stats != nullptr) {
    stats->n = n;
    stats->policy = policy;
    stats->symmetrize = symmetrize;
    stats->compute_gradient = compute_gradient;
  }
  if (n < 0 || !finite_matrix(input, n)) {
    return 1;
  }
  if (n == 0) {
    return 0;
  }
  if (output == nullptr || eigenvalues == nullptr || (compute_gradient && gradient == nullptr)) {
    return 1;
  }
  try {
    const std::size_t count = static_cast<std::size_t>(n) * n;
    std::vector<double> work(count);
    std::vector<double> vectors;
    double asymmetry_max = 0.0;
    long double input_fro_sq = 0.0L;
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        const std::size_t ij = static_cast<std::size_t>(i) * n + j;
        const std::size_t ji = static_cast<std::size_t>(j) * n + i;
        const double value = symmetrize ? 0.5 * (input[ij] + input[ji]) : input[ij];
        work[ij] = value;
        asymmetry_max = std::max(asymmetry_max, std::abs(input[ij] - input[ji]));
        input_fro_sq += static_cast<long double>(input[ij]) * input[ij];
      }
    }
    if (stats != nullptr) {
      const double norm = static_cast<double>(std::sqrt(input_fro_sq));
      stats->input_asymmetry_fro_rel = norm > 0.0 ? asymmetry_max / norm : 0.0;
    }
    jacobi_eigen(work, vectors, n, stats);
    last_eigenvectors = vectors;
    std::vector<double> values(static_cast<std::size_t>(n));
    for (int column = 0; column < n; ++column) {
      long double rayleigh = 0.0L;
      for (int row = 0; row < n; ++row) {
        const double qr = vectors[static_cast<std::size_t>(row) * n + column];
        long double row_sum = 0.0L;
        for (int inner = 0; inner < n; ++inner) {
          const std::size_t index = static_cast<std::size_t>(row) * n + inner;
          const double a = symmetrize ? 0.5 * (input[index] + input[static_cast<std::size_t>(inner) * n + row])
                                      : input[index];
          row_sum += static_cast<long double>(a) *
                     vectors[static_cast<std::size_t>(inner) * n + column];
        }
        rayleigh += static_cast<long double>(qr) * row_sum;
      }
      values[column] = static_cast<double>(rayleigh);
      work[static_cast<std::size_t>(column) * n + column] = values[column];
      eigenvalues[column] = values[column];
    }
    double scale = 0.0;
    for (double value : values) {
      scale = std::max(scale, std::abs(value));
    }
    const double negative_tolerance = 64.0 * kEps * std::max(scale, kTiny);
    int positive_count = 0;
    int negative_count = 0;
    int zero_count = 0;
    double min_positive = std::numeric_limits<double>::infinity();
    double max_positive = 0.0;
    std::vector<unsigned char> positive(static_cast<std::size_t>(n), 0);
    for (int i = 0; i < n; ++i) {
      if (values[i] > 0.0) {
        positive[i] = 1;
        ++positive_count;
        min_positive = std::min(min_positive, values[i]);
        max_positive = std::max(max_positive, values[i]);
      } else if (values[i] < -negative_tolerance) {
        ++negative_count;
      } else {
        ++zero_count;
      }
    }
    const bool all_positive = positive_count == n;
    bool usable = all_positive;
    if (!all_positive && (policy == 1 || policy == 2)) {
      usable = policy == 1 || (negative_count == 0 && positive_count > 0);
    }
    if (stats != nullptr) {
      stats->positive_count = positive_count;
      stats->negative_count = negative_count;
      stats->zero_count = zero_count;
      stats->max_abs_eigenvalue = scale;
      stats->min_eigenvalue = values[0];
      stats->max_eigenvalue = values[n - 1];
      stats->min_positive_eigenvalue =
          positive_count ? min_positive : std::numeric_limits<double>::quiet_NaN();
      stats->condition_number =
          positive_count ? max_positive / min_positive : std::numeric_limits<double>::infinity();
    }
    if (!usable) {
      const double nan = std::numeric_limits<double>::quiet_NaN();
      std::fill(output, output + count, nan);
      if (compute_gradient) {
        std::fill(gradient, gradient + count, nan);
      }
      if (stats != nullptr) {
        const auto finished = std::chrono::steady_clock::now();
        stats->elapsed_seconds =
            std::chrono::duration<double>(finished - started).count();
        stats->native_scratch_bytes =
            static_cast<double>(count * sizeof(double) + static_cast<std::size_t>(n) * sizeof(double));
      }
      return 2;
    }
    std::vector<double> weights(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
      if (positive[i]) {
        weights[i] = 1.0 / std::sqrt(values[i]);
      }
    }
    if (!all_positive) {
      double floor = std::max(scale * 16.0 * kEps, kTiny);
      if (policy == 1) {
        for (int i = 0; i < n; ++i) {
          if (!positive[i]) {
            weights[i] = 1.0 / std::sqrt(floor);
          }
        }
      }
    }
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        long double total = 0.0L;
        for (int k = 0; k < n; ++k) {
          total += static_cast<long double>(vectors[static_cast<std::size_t>(i) * n + k]) *
                   weights[k] *
                   vectors[static_cast<std::size_t>(j) * n + k];
        }
        work[static_cast<std::size_t>(i) * n + j] = static_cast<double>(total);
      }
    }
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        const double value =
            0.5 * (work[static_cast<std::size_t>(i) * n + j] +
                   work[static_cast<std::size_t>(j) * n + i]);
        output[static_cast<std::size_t>(i) * n + j] = value;
      }
    }
    if (compute_gradient) {
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
          long double total = 0.0L;
          for (int k = 0; k < n; ++k) {
            double factor = 0.0;
            if (positive[k]) {
              factor = -0.5 / (values[k] * values[k]);
            } else if (!all_positive && policy == 1) {
              const double floor = std::max(scale * 16.0 * kEps, kTiny);
              factor = -0.5 / (floor * floor);
            }
            total += static_cast<long double>(vectors[static_cast<std::size_t>(i) * n + k]) *
                     factor *
                     vectors[static_cast<std::size_t>(j) * n + k];
          }
          work[static_cast<std::size_t>(i) * n + j] = static_cast<double>(total);
        }
      }
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
          gradient[static_cast<std::size_t>(i) * n + j] =
              0.5 * (work[static_cast<std::size_t>(i) * n + j] +
                     work[static_cast<std::size_t>(j) * n + i]);
        }
      }
      double symmetry = 0.0;
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
          symmetry = std::max(
              symmetry,
              std::abs(gradient[static_cast<std::size_t>(i) * n + j] -
                       gradient[static_cast<std::size_t>(j) * n + i]));
        }
      }
      if (stats != nullptr) {
        stats->gradient_symmetry_max_abs = symmetry;
      }
    }
    // R = Y A Y - I, using work as the temporary A Y product.
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        long double total = 0.0L;
        for (int k = 0; k < n; ++k) {
          const std::size_t index = static_cast<std::size_t>(i) * n + k;
          const double a = symmetrize ? 0.5 * (input[index] + input[static_cast<std::size_t>(k) * n + i])
                                      : input[index];
          total += static_cast<long double>(a) * output[static_cast<std::size_t>(k) * n + j];
        }
        work[static_cast<std::size_t>(i) * n + j] = static_cast<double>(total);
      }
    }
    long double residual_fro_sq = 0.0L;
    double residual_max = 0.0;
    std::vector<double> residual_matrix(count, 0.0);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        long double total = 0.0L;
        for (int k = 0; k < n; ++k) {
          total += static_cast<long double>(output[static_cast<std::size_t>(i) * n + k]) *
                   work[static_cast<std::size_t>(k) * n + j];
        }
        if (i == j) {
          total -= 1.0L;
        }
        const double residual = static_cast<double>(total);
        residual_matrix[static_cast<std::size_t>(i) * n + j] = residual;
        residual_max = std::max(residual_max, std::abs(residual));
        residual_fro_sq += static_cast<long double>(residual) * residual;
      }
    }
    last_residual = residual_matrix;
    double output_symmetry = 0.0;
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        output_symmetry = std::max(
            output_symmetry,
            std::abs(output[static_cast<std::size_t>(i) * n + j] -
                     output[static_cast<std::size_t>(j) * n + i]));
      }
    }
    if (stats != nullptr) {
      const double residual_fro = static_cast<double>(std::sqrt(residual_fro_sq));
      stats->residual_max_abs = residual_max;
      stats->residual_fro = residual_fro;
      stats->residual_relative_fro =
          residual_fro / std::max(1.0, static_cast<double>(std::sqrt(input_fro_sq)));
      stats->reconstruction_max_abs = residual_max;
      stats->reconstruction_fro = residual_fro;
      stats->output_symmetry_max_abs = output_symmetry;
      stats->native_scratch_bytes =
          static_cast<double>(count * sizeof(double) + static_cast<std::size_t>(n) * sizeof(double));
      const auto finished = std::chrono::steady_clock::now();
      stats->elapsed_seconds = std::chrono::duration<double>(finished - started).count();
    }
    return 0;
  } catch (const std::bad_alloc&) {
    return 3;
  } catch (...) {
    return 4;
  }
}

extern "C" const double* misqrt_last_eigenvectors() {
  return last_eigenvectors.empty() ? nullptr : last_eigenvectors.data();
}

extern "C" const double* misqrt_last_residual() {
  return last_residual.empty() ? nullptr : last_residual.data();
}



