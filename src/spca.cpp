#include "spca/spca.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace spca {
namespace {

constexpr double kHashQuantum = 1e6;

std::size_t packed_size(std::size_t n) {
    if (n == 0) return 0;
    if (n > (std::numeric_limits<std::size_t>::max() - 1) / 2) {
        throw std::overflow_error("covariance dimension overflow");
    }
    const std::size_t pairs = n * (n + 1) / 2;
    if (pairs > std::numeric_limits<std::size_t>::max() / sizeof(double)) {
        throw std::overflow_error("covariance allocation overflow");
    }
    return pairs;
}

std::size_t packed_index(std::size_t n, std::size_t i, std::size_t j) {
    if (i > j) std::swap(i, j);
    return i * n - i * (i - 1) / 2 + (j - i);
}

bool finite_row(const double* row, std::size_t n) {
    for (std::size_t j = 0; j < n; ++j) {
        if (!std::isfinite(row[j])) return false;
    }
    return true;
}

void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

struct Hash128 {
    std::uint64_t lo = 1469598103934665603ULL;
    std::uint64_t hi = 0x9e3779b97f4a7c15ULL;

    static std::uint64_t avalanche(std::uint64_t x) {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }

    void byte(std::uint8_t value) {
        lo ^= value;
        lo *= 1099511628211ULL;
        hi = avalanche(hi ^ (static_cast<std::uint64_t>(value) + 0x9e37U));
    }

    void u64(std::uint64_t value) {
        for (int shift = 0; shift < 64; shift += 8) {
            byte(static_cast<std::uint8_t>((value >> shift) & 0xffU));
        }
    }

    void i64(std::int64_t value) { u64(static_cast<std::uint64_t>(value)); }

    void number(double value) {
        if (value == 0.0) value = 0.0;
        const long double scaled =
            static_cast<long double>(value) * kHashQuantum;
        const long double rounded = std::round(scaled);
        if (rounded > static_cast<long double>(
                          std::numeric_limits<std::int64_t>::max())) {
            i64(std::numeric_limits<std::int64_t>::max());
        } else if (rounded < static_cast<long double>(
                               std::numeric_limits<std::int64_t>::min())) {
            i64(std::numeric_limits<std::int64_t>::min());
        } else {
            i64(static_cast<std::int64_t>(rounded));
        }
    }

    std::string hex() const {
        static constexpr char digits[] = "0123456789abcdef";
        std::array<char, 32> out{};
        for (int i = 0; i < 16; ++i) {
            const unsigned shift = static_cast<unsigned>(60 - 4 * i);
            out[static_cast<std::size_t>(i)] =
                digits[(hi >> shift) & 0xfU];
            out[static_cast<std::size_t>(16 + i)] =
                digits[(lo >> shift) & 0xfU];
        }
        return std::string(out.data(), out.size());
    }
};

std::vector<std::size_t> top_abs_indices(const std::vector<long double>& values,
                                         std::size_t count) {
    std::vector<std::size_t> order(values.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(
        order.begin(), order.begin() + static_cast<std::ptrdiff_t>(count),
        order.end(), [&](std::size_t a, std::size_t b) {
            const long double aa = std::fabs(values[a]);
            const long double bb = std::fabs(values[b]);
            if (aa != bb) return aa > bb;
            return a < b;
        });
    order.resize(count);
    std::sort(order.begin(), order.end());
    return order;
}

}  // namespace

Summary Summary::from_rows(const double* data, std::size_t rows,
                           std::size_t cols, std::size_t stride) {
    Summary summary;
    summary.cols = cols;
    summary.covariance.assign(packed_size(cols), 0.0);
    summary.mean.assign(cols, 0.0);
    summary.m2.assign(cols, 0.0);
    summary.minimum.assign(cols, std::numeric_limits<double>::infinity());
    summary.maximum.assign(cols, -std::numeric_limits<double>::infinity());
    summary.add_rows(data, rows, stride == 0 ? cols : stride);
    return summary;
}

void Summary::add_rows(const double* data, std::size_t rows,
                       std::size_t stride) {
    if (rows == 0) return;
    require(data != nullptr, "data must not be null for non-empty input");
    require(cols != 0, "column count must be set before adding rows");
    if (stride == 0) stride = cols;
    require(stride >= cols, "row stride is smaller than column count");
    if (covariance.empty()) covariance.assign(packed_size(cols), 0.0);
    if (mean.empty()) mean.assign(cols, 0.0);
    if (m2.empty()) m2.assign(cols, 0.0);
    if (minimum.empty()) {
        minimum.assign(cols, std::numeric_limits<double>::infinity());
    }
    if (maximum.empty()) {
        maximum.assign(cols, -std::numeric_limits<double>::infinity());
    }

    std::vector<double> delta(cols);
    for (std::size_t r = 0; r < rows; ++r) {
        const double* row = data + r * stride;
        if (!finite_row(row, cols)) {
            ++rejected_rows;
            continue;
        }
        const double old_rows = static_cast<double>(this->rows);
        const double new_rows = old_rows + 1.0;
        const double alpha = old_rows / new_rows;
        for (std::size_t j = 0; j < cols; ++j) {
            delta[j] = row[j] - mean[j];
            mean[j] += delta[j] / new_rows;
            m2[j] += alpha * delta[j] * delta[j];
            minimum[j] = std::min(minimum[j], row[j]);
            maximum[j] = std::max(maximum[j], row[j]);
        }
        for (std::size_t i = 0; i < cols; ++i) {
            const double base = alpha * delta[i];
            if (base == 0.0) continue;
            const std::size_t offset = packed_index(cols, i, i);
            for (std::size_t j = i; j < cols; ++j) {
                covariance[offset + (j - i)] += base * delta[j];
            }
        }
        ++this->rows;
    }
    for (std::size_t j = 0; j < cols; ++j) {
        covariance[packed_index(cols, j, j)] = m2[j];
    }
}

bool Summary::is_compatible(const Summary& other) const noexcept {
    return cols == 0 || other.cols == 0 || cols == other.cols;
}

Summary Summary::merged(const Summary& left, const Summary& right) {
    if (left.rows == 0 || left.cols == 0) return right;
    if (right.rows == 0 || right.cols == 0) return left;
    require(left.cols == right.cols, "cannot merge different column counts");

    Summary out;
    out.cols = left.cols;
    out.rows = left.rows + right.rows;
    out.rejected_rows = left.rejected_rows + right.rejected_rows;
    const double a = static_cast<double>(left.rows);
    const double b = static_cast<double>(right.rows);
    const double total = a + b;
    const double alpha = a * b / total;
    out.mean.resize(out.cols);
    out.m2.resize(out.cols);
    out.minimum.resize(out.cols);
    out.maximum.resize(out.cols);
    out.covariance.assign(packed_size(out.cols), 0.0);
    std::vector<double> delta(out.cols);

    for (std::size_t j = 0; j < out.cols; ++j) {
        delta[j] = right.mean[j] - left.mean[j];
        out.mean[j] = left.mean[j] + delta[j] * (b / total);
        out.m2[j] =
            left.m2[j] + right.m2[j] + alpha * delta[j] * delta[j];
        out.minimum[j] = std::min(left.minimum[j], right.minimum[j]);
        out.maximum[j] = std::max(left.maximum[j], right.maximum[j]);
    }
    const std::size_t pairs = packed_size(out.cols);
    for (std::size_t k = 0; k < pairs; ++k) {
        out.covariance[k] = left.covariance[k] + right.covariance[k];
    }
    for (std::size_t i = 0; i < out.cols; ++i) {
        const double base = alpha * delta[i];
        if (base == 0.0) continue;
        const std::size_t offset = packed_index(out.cols, i, i);
        for (std::size_t j = i; j < out.cols; ++j) {
            out.covariance[offset + (j - i)] += base * delta[j];
        }
    }
    for (std::size_t j = 0; j < out.cols; ++j) {
        out.covariance[packed_index(out.cols, j, j)] = out.m2[j];
    }
    return out;
}

void Summary::merge_inplace(const Summary& other) {
    *this = Summary::merged(*this, other);
}

std::size_t Summary::working_bytes() const noexcept {
    return sizeof(*this) +
           (mean.size() + m2.size() + minimum.size() + maximum.size() +
            covariance.size()) *
               sizeof(double);
}

namespace {

struct EigenResult {
    std::vector<long double> vector;
    long double value = 0.0;
};

long double dot(const std::vector<long double>& a,
                const std::vector<long double>& b) {
    long double out = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) out += a[i] * b[i];
    return out;
}

void normalize(std::vector<long double>& v) {
    long double norm = std::sqrt(std::max<long double>(0.0, dot(v, v)));
    if (norm == 0.0) {
        std::fill(v.begin(), v.end(), 0.0L);
        if (!v.empty()) v[0] = 1.0L;
        return;
    }
    for (long double& x : v) x /= norm;
}

EigenResult jacobi_leading(const std::vector<double>& matrix,
                           std::size_t n) {
    std::vector<long double> a(n * n, 0.0L);
    std::vector<long double> vectors(n * n, 0.0L);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            a[i * n + j] = static_cast<long double>(matrix[i * n + j]);
        }
        vectors[i * n + i] = 1.0L;
    }

    const long double eps = 8.0L * std::numeric_limits<double>::epsilon();
    const std::size_t max_sweeps = 80;
    for (std::size_t sweep = 0; sweep < max_sweeps; ++sweep) {
        long double off_diag = 0.0L;
        long double diag = 0.0L;
        for (std::size_t i = 0; i < n; ++i) {
            diag += std::fabs(a[i * n + i]);
            for (std::size_t j = i + 1; j < n; ++j) {
                off_diag += std::fabs(a[i * n + j]);
            }
        }
        if (off_diag <= eps * std::max<long double>(1.0L, diag)) break;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i + 1; j < n; ++j) {
                const long double aij = a[i * n + j];
                if (aij == 0.0L) continue;
                const long double aii = a[i * n + i];
                const long double ajj = a[j * n + j];
                const long double theta = (ajj - aii) / (2.0L * aij);
                const long double t =
                    (theta >= 0.0L
                         ? 1.0L
                         : -1.0L) /
                    (std::fabs(theta) +
                     std::sqrt(1.0L + theta * theta));
                const long double c = 1.0L / std::sqrt(1.0L + t * t);
                const long double s = t * c;
                for (std::size_t k = 0; k < n; ++k) {
                    if (k == i || k == j) continue;
                    const long double aik = a[k * n + i];
                    const long double akj = a[k * n + j];
                    const long double ni = c * aik - s * akj;
                    const long double nj = s * aik + c * akj;
                    a[k * n + i] = ni;
                    a[i * n + k] = ni;
                    a[k * n + j] = nj;
                    a[j * n + k] = nj;
                }
                a[i * n + i] =
                    c * c * aii - 2.0L * s * c * aij + s * s * ajj;
                a[j * n + j] =
                    s * s * aii + 2.0L * s * c * aij + c * c * ajj;
                a[i * n + j] = 0.0L;
                a[j * n + i] = 0.0L;
                for (std::size_t k = 0; k < n; ++k) {
                    const long double vik = vectors[k * n + i];
                    const long double vkj = vectors[k * n + j];
                    vectors[k * n + i] = c * vik - s * vkj;
                    vectors[k * n + j] = s * vik + c * vkj;
                }
            }
        }
    }

    std::size_t best = 0;
    for (std::size_t i = 1; i < n; ++i) {
        if (a[i * n + i] > a[best * n + best]) best = i;
    }
    EigenResult result;
    result.value = a[best * n + best];
    result.vector.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        result.vector[i] = vectors[i * n + best];
    }
    normalize(result.vector);
    return result;
}

std::uint64_t splitmix64(std::uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

EigenResult power_leading(const std::vector<double>& matrix, std::size_t n,
                          const Config& config) {
    EigenResult result;
    result.vector.resize(n);
    std::uint64_t state = config.seed;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t bits = splitmix64(state);
        const long double unit =
            static_cast<long double>(bits >> 11) /
            static_cast<long double>(1ULL << 53);
        result.vector[i] = 2.0L * unit - 1.0L;
    }
    normalize(result.vector);
    std::vector<long double> product(n);
    const long double tolerance =
        std::max<long double>(config.eigen_tolerance, 1e-15L);
    for (std::size_t iteration = 0; iteration < config.power_iterations;
         ++iteration) {
        std::fill(product.begin(), product.end(), 0.0L);
        for (std::size_t i = 0; i < n; ++i) {
            long double sum = 0.0L;
            for (std::size_t j = 0; j < n; ++j) {
                sum += static_cast<long double>(matrix[i * n + j]) *
                       result.vector[j];
            }
            product[i] = sum;
        }
        const long double eigenvalue = dot(result.vector, product);
        long double residual = 0.0L;
        for (std::size_t i = 0; i < n; ++i) {
            const long double d =
                product[i] - eigenvalue * result.vector[i];
            residual += d * d;
        }
        residual = std::sqrt(residual);
        result.value = eigenvalue;
        if (residual <= tolerance * std::max<long double>(1.0L,
                                                           std::fabs(eigenvalue))) {
            break;
        }
        result.vector = product;
        normalize(result.vector);
    }
    result.value = 0.0L;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            result.value +=
                static_cast<long double>(matrix[i * n + j]) *
                result.vector[i] * result.vector[j];
        }
    }
    return result;
}

EigenResult leading_eigen(const std::vector<double>& matrix, std::size_t n,
                          const Config& config) {
    if (n <= 384) return jacobi_leading(matrix, n);
    return power_leading(matrix, n, config);
}

EigenResult sparse_leading(const std::vector<double>& matrix, std::size_t n,
                           const Config& config) {
    EigenResult dense = leading_eigen(matrix, n, config);
    const double fraction =
        std::clamp(config.max_nonzero_fraction, 1e-12, 1.0);
    std::size_t keep = static_cast<std::size_t>(
        std::ceil(fraction * static_cast<double>(n)));
    keep = std::max<std::size_t>(1, std::min(n, keep));
    if (keep == n) return dense;

    const std::vector<std::size_t> support =
        top_abs_indices(dense.vector, keep);
    std::vector<double> sub(keep * keep, 0.0);
    for (std::size_t i = 0; i < keep; ++i) {
        for (std::size_t j = 0; j < keep; ++j) {
            sub[i * keep + j] = matrix[support[i] * n + support[j]];
        }
    }
    const EigenResult reduced = leading_eigen(sub, keep, config);
    EigenResult result;
    result.vector.assign(n, 0.0L);
    for (std::size_t i = 0; i < keep; ++i) {
        result.vector[support[i]] = reduced.vector[i];
    }
    result.value = reduced.value;
    normalize(result.vector);
    return result;
}

void canonical_direction(std::vector<long double>& v) {
    std::size_t best = 0;
    long double best_abs = -1.0L;
    for (std::size_t i = 0; i < v.size(); ++i) {
        const long double value = std::fabs(v[i]);
        if (value > best_abs) {
            best_abs = value;
            best = i;
        }
    }
    if (v[best] < 0.0L) {
        for (long double& x : v) x = -x;
    }
}

long double rayleigh(const std::vector<double>& matrix,
                     const std::vector<long double>& v) {
    const std::size_t n = v.size();
    long double out = 0.0L;
    for (std::size_t i = 0; i < n; ++i) {
        long double row = 0.0L;
        for (std::size_t j = 0; j < n; ++j) {
            row += static_cast<long double>(matrix[i * n + j]) * v[j];
        }
        out += v[i] * row;
    }
    return out;
}

}  // namespace

std::size_t Model::working_bytes() const noexcept {
    std::size_t bytes =
        sizeof(*this) +
        (mean.size() + scale.size() + active.size() + feature_variance.size()) *
            sizeof(double);
    for (const Component& component : components) {
        bytes += sizeof(component) +
                 (component.loadings.size() + component.direction.size()) *
                     sizeof(double) +
                 component.support.size() * sizeof(std::size_t) +
                 component.direction_id.size();
    }
    bytes += direction_id.size() + reconstruction_id.size();
    return bytes;
}

void Model::canonicalize() {
    for (Component& component : components) {
        std::size_t best = 0;
        double best_abs = -1.0;
        for (std::size_t j = 0; j < component.loadings.size(); ++j) {
            const double value = std::fabs(component.loadings[j]);
            if (value > best_abs) {
                best_abs = value;
                best = j;
            }
        }
        if (!component.loadings.empty() && component.loadings[best] < 0.0) {
            for (double& value : component.loadings) value = -value;
            for (double& value : component.direction) value = -value;
        }
    }
    rebuild_identities();
}

void Model::flip_sign(std::size_t component_index, double sign) {
    if (component_index >= components.size()) {
        throw std::out_of_range("component index out of range");
    }
    if (sign >= 0.0) {
        rebuild_identities();
        return;
    }
    Component& component = components[component_index];
    for (double& value : component.loadings) value = -value;
    for (double& value : component.direction) value = -value;
    rebuild_identities();
}

std::string Model::rebuild_identities() {
    Hash128 model_hash;
    model_hash.u64(components.size());
    for (std::size_t c = 0; c < components.size(); ++c) {
        Component& component = components[c];
        std::vector<long double> canonical(component.loadings.begin(),
                                           component.loadings.end());
        canonical_direction(canonical);
        Hash128 hash;
        hash.u64(cols);
        hash.u64(c);
        hash.u64(component.support.size());
        for (std::size_t index : component.support) hash.u64(index);
        for (std::size_t j = 0; j < canonical.size(); ++j) {
            hash.number(static_cast<double>(canonical[j]));
        }
        component.direction_id = hash.hex();
        for (char ch : component.direction_id) {
            model_hash.byte(static_cast<std::uint8_t>(ch));
        }
    }
    direction_id = model_hash.hex();

    std::vector<std::uint8_t> used(cols, 0);
    for (const Component& component : components) {
        for (std::size_t index : component.support) used[index] = 1;
    }
    std::vector<std::size_t> support;
    for (std::size_t j = 0; j < cols; ++j) {
        if (used[j]) support.push_back(j);
    }
    Hash128 reconstruction;
    reconstruction.u64(components.size());
    reconstruction.u64(support.size());
    for (std::size_t index : support) reconstruction.u64(index);
    for (std::size_t a = 0; a < support.size(); ++a) {
        for (std::size_t b = a; b < support.size(); ++b) {
            long double value = 0.0L;
            for (const Component& component : components) {
                value += static_cast<long double>(component.eigenvalue) *
                         component.loadings[support[a]] *
                         component.loadings[support[b]];
            }
            reconstruction.number(static_cast<double>(value));
        }
    }
    reconstruction_id = reconstruction.hex();
    return reconstruction_id;
}

Model fit(const Summary& summary, const Config& config) {
    Model model;
    model.config = config;
    model.rows = summary.rows;
    model.cols = summary.cols;
    model.mean = summary.mean;
    model.scale.assign(summary.cols, 0.0);
    model.active.assign(summary.cols, 0);
    model.feature_variance.assign(summary.cols, 0.0);
    if (summary.rows == 0 || summary.cols == 0) {
        model.rebuild_identities();
        return model;
    }

    std::vector<std::size_t> active_index(summary.cols,
                                          std::numeric_limits<std::size_t>::max());
    std::size_t active_count = 0;
    for (std::size_t j = 0; j < summary.cols; ++j) {
        const double variance = std::max(0.0, summary.m2[j] /
                                                  static_cast<double>(summary.rows));
        model.feature_variance[j] = variance;
        const double sigma = std::sqrt(variance);
        model.scale[j] = sigma;
        const double natural_scale =
            std::max({1.0, std::fabs(summary.mean[j]),
                      std::fabs(summary.minimum[j]),
                      std::fabs(summary.maximum[j])});
        const double spread = summary.maximum[j] - summary.minimum[j];
        const bool constant =
            !std::isfinite(sigma) || sigma == 0.0 ||
            spread <= config.constant_relative_tolerance * natural_scale ||
            variance <= (config.constant_relative_tolerance * natural_scale) *
                            (config.constant_relative_tolerance * natural_scale);
        if (!constant && std::isfinite(sigma) && sigma > 0.0) {
            model.active[j] = 1;
            active_index[j] = active_count++;
        }
    }
    model.total_variance = static_cast<double>(active_count);
    model.original_total_variance =
        std::accumulate(model.feature_variance.begin(),
                        model.feature_variance.end(), 0.0);
    if (active_count == 0 || config.components == 0) {
        model.retained_variance = 0.0;
        model.tail_variance = model.total_variance;
        model.rebuild_identities();
        return model;
    }

    std::vector<double> residual(active_count * active_count, 0.0);
    const double rows = static_cast<double>(summary.rows);
    for (std::size_t j = 0; j < summary.cols; ++j) {
        if (!model.active[j]) continue;
        const std::size_t a = active_index[j];
        for (std::size_t k = j; k < summary.cols; ++k) {
            if (!model.active[k]) continue;
            const std::size_t b = active_index[k];
            double value =
                summary.covariance[packed_index(summary.cols, j, k)] /
                (rows * model.scale[j] * model.scale[k]);
            value = std::clamp(value, -1.0, 1.0);
            residual[a * active_count + b] = value;
            residual[b * active_count + a] = value;
        }
        residual[a * active_count + a] = 1.0;
    }

    double total_active = static_cast<double>(active_count);
    const long double rank_floor =
        std::max<long double>(1e-14L, static_cast<long double>(active_count) *
                                           std::numeric_limits<double>::epsilon() *
                                           std::max<long double>(1.0L,
                                                                 total_active));
    for (std::size_t c = 0; c < config.components; ++c) {
        EigenResult eig = sparse_leading(residual, active_count, config);
        canonical_direction(eig.vector);
        const long double eigenvalue = rayleigh(residual, eig.vector);
        if (!std::isfinite(static_cast<double>(eigenvalue)) ||
            eigenvalue <= rank_floor) {
            break;
        }

        Component component;
        component.loadings.assign(summary.cols, 0.0);
        component.direction.assign(summary.cols, 0.0);
        for (std::size_t j = 0; j < summary.cols; ++j) {
            if (!model.active[j]) continue;
            const std::size_t a = active_index[j];
            const double value = static_cast<double>(eig.vector[a]);
            if (value == 0.0) continue;
            component.loadings[j] = value;
            component.direction[j] = value / model.scale[j];
            component.support.push_back(j);
        }
        component.eigenvalue = static_cast<double>(eigenvalue);
        model.components.push_back(std::move(component));

        for (std::size_t a = 0; a < active_count; ++a) {
            const long double left = eigenvalue * eig.vector[a];
            for (std::size_t b = a; b < active_count; ++b) {
                residual[a * active_count + b] -=
                    static_cast<double>(left * eig.vector[b]);
                residual[b * active_count + a] =
                    residual[a * active_count + b];
            }
        }
    }

    model.retained_variance = 0.0;
    for (Component& component : model.components) {
        model.retained_variance += component.eigenvalue;
        component.explained_variance = component.eigenvalue;
        component.explained_ratio =
            model.total_variance > 0.0
                ? component.eigenvalue / model.total_variance
                : 0.0;
    }
    if (model.retained_variance > model.total_variance &&
        model.retained_variance - model.total_variance <=
            1e-12 * std::max(1.0, model.total_variance)) {
        model.retained_variance = model.total_variance;
    }
    model.tail_variance =
        std::max(0.0, model.total_variance - model.retained_variance);
    model.retained_ratio = model.total_variance > 0.0
                               ? model.retained_variance /
                                     model.total_variance
                               : 0.0;
    model.rebuild_identities();
    return model;
}

Model fit(const double* data, std::size_t rows, std::size_t cols,
          std::size_t stride, const Config& config) {
    return fit(Summary::from_rows(data, rows, cols, stride), config);
}

void whiten(const Model& model, const double* input, std::size_t rows,
            std::size_t input_stride, double* output,
            std::size_t output_stride) {
    const std::size_t rank = model.rank();
    if (rank == 0) return;
    require(input != nullptr && output != nullptr,
            "whiten requires non-null matrices");
    if (input_stride == 0) input_stride = model.cols;
    if (output_stride == 0) output_stride = rank;
    require(input_stride >= model.cols, "input stride is too small");
    require(output_stride >= rank, "output stride is too small");
    std::vector<double> inverse_root(rank);
    for (std::size_t c = 0; c < rank; ++c) {
        inverse_root[c] = 1.0 / std::sqrt(model.components[c].eigenvalue);
    }
    for (std::size_t r = 0; r < rows; ++r) {
        const double* row = input + r * input_stride;
        double* out = output + r * output_stride;
        for (std::size_t c = 0; c < rank; ++c) {
            const Component& component = model.components[c];
            double score = 0.0;
            for (std::size_t j = 0; j < model.cols; ++j) {
                if (component.loadings[j] == 0.0) continue;
                score += component.loadings[j] *
                         ((row[j] - model.mean[j]) / model.scale[j]);
            }
            out[c] = score * inverse_root[c];
        }
    }
}

void reconstruct(const Model& model, const double* whitened, std::size_t rows,
                 std::size_t input_stride, double* output,
                 std::size_t output_stride) {
    require(output != nullptr, "reconstruct requires a non-null output");
    require(model.rank() == 0 || whitened != nullptr,
            "reconstruct requires whitened coordinates");
    if (output_stride == 0) output_stride = model.cols;
    if (input_stride == 0) input_stride = model.rank();
    require(output_stride >= model.cols, "output stride is too small");
    require(input_stride >= model.rank(), "input stride is too small");
    for (std::size_t r = 0; r < rows; ++r) {
        const double* row = whitened == nullptr
                                ? nullptr
                                : whitened + r * input_stride;
        double* out = output + r * output_stride;
        for (std::size_t j = 0; j < model.cols; ++j) {
            double value = model.mean[j];
            for (std::size_t c = 0; c < model.rank(); ++c) {
                const Component& component = model.components[c];
                if (component.loadings[j] == 0.0) continue;
                value += model.scale[j] * component.loadings[j] *
                         std::sqrt(component.eigenvalue) * row[c];
            }
            out[j] = value;
        }
    }
}

void backward_whiten(const Model& model, const double* grad_whitened,
                     std::size_t rows, std::size_t grad_stride,
                     double* grad_input, std::size_t output_stride) {
    require(grad_input != nullptr, "backward requires a non-null gradient");
    if (model.rank() == 0) {
        if (output_stride == 0) output_stride = model.cols;
        for (std::size_t r = 0; r < rows; ++r) {
            std::fill(grad_input + r * output_stride,
                      grad_input + r * output_stride + model.cols, 0.0);
        }
        return;
    }
    require(grad_whitened != nullptr,
            "backward whiten requires a non-null output gradient");
    if (grad_stride == 0) grad_stride = model.rank();
    if (output_stride == 0) output_stride = model.cols;
    require(grad_stride >= model.rank(), "gradient stride is too small");
    require(output_stride >= model.cols, "output stride is too small");
    std::vector<double> inverse_root(model.rank());
    for (std::size_t c = 0; c < model.rank(); ++c) {
        inverse_root[c] = 1.0 / std::sqrt(model.components[c].eigenvalue);
    }
    for (std::size_t r = 0; r < rows; ++r) {
        const double* grow = grad_whitened + r * grad_stride;
        double* out = grad_input + r * output_stride;
        for (std::size_t j = 0; j < model.cols; ++j) {
            double value = 0.0;
            if (model.scale[j] == 0.0) {
                out[j] = 0.0;
                continue;
            }
            for (std::size_t c = 0; c < model.rank(); ++c) {
                value += model.components[c].loadings[j] *
                         inverse_root[c] * grow[c];
            }
            out[j] = value / model.scale[j];
        }
    }
}

void backward_reconstruct(const Model& model, const double* grad_reconstructed,
                          std::size_t rows, std::size_t grad_stride,
                          double* grad_input, std::size_t output_stride) {
    require(grad_input != nullptr, "backward requires a non-null gradient");
    if (model.rank() == 0) {
        if (output_stride == 0) output_stride = model.cols;
        for (std::size_t r = 0; r < rows; ++r) {
            std::fill(grad_input + r * output_stride,
                      grad_input + r * output_stride + model.cols, 0.0);
        }
        return;
    }
    require(grad_reconstructed != nullptr,
            "backward reconstruct requires a non-null output gradient");
    if (output_stride == 0) output_stride = model.cols;
    if (grad_stride == 0) grad_stride = model.cols;
    require(grad_stride >= model.cols, "gradient stride is too small");
    require(output_stride >= model.cols, "output stride is too small");
    std::vector<double> projected(model.rank());
    for (std::size_t r = 0; r < rows; ++r) {
        const double* grow = grad_reconstructed + r * grad_stride;
        double* out = grad_input + r * output_stride;
        std::fill(projected.begin(), projected.end(), 0.0);
        for (std::size_t c = 0; c < model.rank(); ++c) {
            const Component& component = model.components[c];
            for (std::size_t j = 0; j < model.cols; ++j) {
                if (component.loadings[j] == 0.0) continue;
                projected[c] += component.loadings[j] * model.scale[j] *
                                grow[j];
            }
        }
        for (std::size_t j = 0; j < model.cols; ++j) {
            double value = 0.0;
            if (model.scale[j] == 0.0) {
                out[j] = 0.0;
                continue;
            }
            for (std::size_t c = 0; c < model.rank(); ++c) {
                value += model.components[c].loadings[j] * projected[c];
            }
            out[j] = value / model.scale[j];
        }
    }
}

}  // namespace spca
