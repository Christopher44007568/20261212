#ifndef GMM_RESPONSIBILITY_C_API_H
#define GMM_RESPONSIBILITY_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Compute one exact Gaussian-mixture E-step.
 *
 * Inputs are row-major:
 *   x[n*d], weights[k], means[k*d], covariances[k*d*d].
 * sample_ids and component_ids are NUL-terminated UTF-8 strings. sample_ids
 * may be NULL, in which case stable ids "s000000..." are generated.
 *
 * Outputs:
 *   responsibilities[n*k] row-major double
 *   assignments[n]
 *   stats_n[k]
 *   stats_sum_x[k*d]
 *   stats_sum_xx[k*d*d]
 *
 * Return 0 on success. On failure a negative code is returned and
 * gmm_last_error() describes the problem.
 */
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
    uint64_t* scratch_bytes);

const char* gmm_last_error(void);

#ifdef __cplusplus
}
#endif

#endif
