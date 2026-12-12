#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace spca {

struct Config {
    std::size_t components = 1;
    // Fraction of usable features retained by each sparse component.
    // 1 keeps the dense leading component; (0, 1) performs truncate-and-refit.
    double max_nonzero_fraction = 1.0;
    // Column standard-deviation floor, relative to the column's natural scale.
    double constant_relative_tolerance = 1e-12;
    std::size_t power_iterations = 512;
    double eigen_tolerance = 1e-12;
    std::uint64_t seed = 0x5350434150574e31ULL;
};

// Mergeable sufficient statistics. The packed covariance uses the upper
// triangle, row-major: (0,0), (0,1), ..., (0,n-1), (1,1), ...
struct Summary {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::uint64_t rejected_rows = 0;
    std::vector<double> mean;
    std::vector<double> m2;
    std::vector<double> minimum;
    std::vector<double> maximum;
    std::vector<double> covariance;

    static Summary from_rows(const double* data, std::size_t rows,
                             std::size_t cols, std::size_t stride = 0);
    static Summary merged(const Summary& left, const Summary& right);

    void add_rows(const double* data, std::size_t rows, std::size_t stride = 0);
    void merge_inplace(const Summary& other);
    std::size_t working_bytes() const noexcept;
    bool is_compatible(const Summary& other) const noexcept;
};

struct Component {
    // Unit vector in standardized feature space. Entries outside the support
    // are exactly zero.
    std::vector<double> loadings;
    // Direction in original feature units. It is not unit norm when columns
    // have different scales; score variance is eigenvalue.
    std::vector<double> direction;
    std::vector<std::size_t> support;
    double eigenvalue = 0.0;
    double explained_variance = 0.0;
    double explained_ratio = 0.0;
    std::string direction_id;
};

struct Model {
    Config config;
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<double> mean;
    std::vector<double> scale;
    std::vector<std::uint8_t> active;
    std::vector<double> feature_variance;
    std::vector<Component> components;

    // Variance totals are in standardized units: every usable column
    // contributes 1, constants contribute 0. This is the correct denominator
    // for eigendecompositions of the correlation matrix.
    double total_variance = 0.0;
    // Sum of the original-unit column variances, retained for diagnostics.
    double original_total_variance = 0.0;
    double retained_variance = 0.0;
    double tail_variance = 0.0;
    double retained_ratio = 0.0;
    std::string direction_id;
    std::string reconstruction_id;

    std::size_t rank() const noexcept { return components.size(); }
    std::size_t working_bytes() const noexcept;
    void canonicalize();
    void flip_sign(std::size_t component, double sign);
    std::string rebuild_identities();
};

Model fit(const Summary& summary, const Config& config = {});
Model fit(const double* data, std::size_t rows, std::size_t cols,
          std::size_t stride = 0, const Config& config = {});

// Output matrices are row-major. The whitened matrix has rank() columns.
void whiten(const Model& model, const double* input, std::size_t rows,
            std::size_t input_stride, double* output,
            std::size_t output_stride);
void reconstruct(const Model& model, const double* whitened, std::size_t rows,
                 std::size_t input_stride, double* output,
                 std::size_t output_stride);

// Reverse-mode gradients for a fixed fitted model. The first is dL/dX for
// L = <G, whiten(X)>; the second is dL/dX through W = whiten(X) and
// reconstruct(W), with G = dL/dreconstruct.
void backward_whiten(const Model& model, const double* grad_whitened,
                     std::size_t rows, std::size_t grad_stride,
                     double* grad_input, std::size_t output_stride);
void backward_reconstruct(const Model& model, const double* grad_reconstructed,
                          std::size_t rows, std::size_t grad_stride,
                          double* grad_input, std::size_t output_stride);

}  // namespace spca
