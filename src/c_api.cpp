#include "gmm_c_api.h"
#include "gmm_responsibility.hpp"

#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>

namespace {

thread_local std::string g_last_error;

int fail(const std::string& message) {
    g_last_error = message;
    return -1;
}

std::string generated_sample_id(std::size_t index) {
    std::ostringstream stream;
    stream << 's' << std::setw(9) << std::setfill('0') << index;
    return stream.str();
}

} // namespace

extern "C" {

const char* gmm_last_error(void) {
    return g_last_error.c_str();
}

int gmm_e_step_c(
    size_t n,
    size_t d,
    size_t k,
    const double* x,
    const char* const* sample_ids,
    const char* const* component_ids,
    const double* weights,
    const double* means,
    const double* covariances,
    double covariance_floor,
    double* responsibilities,
    uint32_t* assignments,
    double* stats_n,
    double* stats_sum_x,
    double* stats_sum_xx,
    double* log_likelihood,
    double* elapsed_seconds,
    uint64_t* scratch_bytes) {
    g_last_error.clear();
    if (d == 0 || k == 0) {
        return fail("dimension and component count must be positive");
    }
    if (n > 0 && x == nullptr) {
        return fail("sample matrix is null");
    }
    if (n > 0 && responsibilities == nullptr) {
        return fail("responsibility output is null");
    }
    if (n > 0 && assignments == nullptr) {
        return fail("assignment output is null");
    }
    if (component_ids == nullptr || weights == nullptr || means == nullptr ||
        covariances == nullptr || stats_n == nullptr || stats_sum_x == nullptr ||
        stats_sum_xx == nullptr) {
        return fail("component input or statistics output is null");
    }
    if (!std::isfinite(covariance_floor) || covariance_floor < 0.0) {
        return fail("covariance_floor must be finite and non-negative");
    }

    try {
        gmm::Model model;
        model.dim = d;
        model.covariance_floor = static_cast<long double>(covariance_floor);
        model.components.reserve(k);
        for (std::size_t c = 0; c < k; ++c) {
            if (component_ids[c] == nullptr || component_ids[c][0] == '\0') {
                return fail("component identity must not be empty");
            }
            gmm::Component component;
            component.id = component_ids[c];
            component.weight = static_cast<long double>(weights[c]);
            component.mean.resize(d);
            component.covariance.resize(d * d);
            for (std::size_t a = 0; a < d; ++a) {
                component.mean[a] = static_cast<long double>(means[c * d + a]);
            }
            for (std::size_t a = 0; a < d * d; ++a) {
                component.covariance[a] =
                    static_cast<long double>(covariances[c * d * d + a]);
            }
            model.components.push_back(std::move(component));
        }

        std::vector<gmm::Sample> samples;
        samples.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            gmm::Sample sample;
            sample.id = sample_ids != nullptr && sample_ids[i] != nullptr
                ? std::string(sample_ids[i])
                : generated_sample_id(i);
            sample.x.resize(d);
            for (std::size_t a = 0; a < d; ++a) {
                sample.x[a] = static_cast<long double>(x[i * d + a]);
            }
            samples.push_back(std::move(sample));
        }

        gmm::EStepResult result = gmm::e_step(model, samples);
        for (std::size_t i = 0; i < n * k; ++i) {
            responsibilities[i] = result.responsibilities[i];
        }
        for (std::size_t i = 0; i < n; ++i) {
            assignments[i] = result.assignments[i];
        }
        for (std::size_t c = 0; c < k; ++c) {
            stats_n[c] = static_cast<double>(result.components[c].stats.n);
            for (std::size_t a = 0; a < d; ++a) {
                stats_sum_x[c * d + a] =
                    static_cast<double>(result.components[c].stats.sum_x[a]);
            }
            for (std::size_t a = 0; a < d * d; ++a) {
                stats_sum_xx[c * d * d + a] =
                    static_cast<double>(result.components[c].stats.sum_xx[a]);
            }
        }
        if (log_likelihood != nullptr) {
            *log_likelihood = static_cast<double>(result.log_likelihood);
        }
        if (elapsed_seconds != nullptr) {
            *elapsed_seconds = result.metrics.elapsed_seconds;
        }
        if (scratch_bytes != nullptr) {
            *scratch_bytes = result.metrics.scratch_bytes;
        }
        return 0;
    } catch (const std::exception& error) {
        return fail(error.what());
    } catch (...) {
        return fail("unknown native failure");
    }
}

} // extern "C"
