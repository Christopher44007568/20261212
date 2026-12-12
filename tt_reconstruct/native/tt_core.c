/*
 * Zero-dependency Tensor Train reconstruction kernel.
 *
 * Core layout is row-major (left_rank, mode_dimension, right_rank):
 *   index((a, i, b)) = ((a * d + i) * r1 + b)
 *
 * The kernel streams every output element and keeps only bond vectors, so
 * auxiliary storage is O(sum(ranks)) rather than O(output elements).
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define TT_API __declspec(dllexport)
#else
#define TT_API __attribute__((visibility("default")))
#endif

enum {
    TT_OK = 0,
    TT_BAD_ARGUMENT = 1,
    TT_OUT_OF_MEMORY = 2
};

static int tt_is_finite(double value) {
    return isfinite(value);
}

static int tt_check_dims(int m,
                         const long long *dims,
                         const long long *ranks) {
    if (m <= 0 || dims == NULL || ranks == NULL) return 0;
    if (ranks[0] != 1 || ranks[m] != 1) return 0;
    for (int k = 0; k < m; ++k) {
        if (dims[k] < 0 || ranks[k] <= 0 || ranks[k + 1] <= 0) return 0;
    }
    return 1;
}

TT_API int tt_reconstruct(int m,
                         const long long *dims,
                         const long long *ranks,
                         const double *const *cores,
                         int isolate_nonfinite,
                         double *out,
                         unsigned long long *work_bytes) {
    if (!tt_check_dims(m, dims, ranks) || cores == NULL || out == NULL) {
        return TT_BAD_ARGUMENT;
    }

    long long total = 1;
    for (int k = 0; k < m; ++k) {
        if (dims[k] == 0) {
            total = 0;
            break;
        }
        if (total > (long long)INT64_MAX / dims[k]) return TT_BAD_ARGUMENT;
        total *= dims[k];
    }

    long long max_rank = 1;
    for (int k = 0; k <= m; ++k) {
        if (ranks[k] > max_rank) max_rank = ranks[k];
    }

    unsigned long long scratch =
        (unsigned long long)(2 * max_rank * (long long)sizeof(double) +
                            m * (long long)sizeof(long long));
    if (work_bytes != NULL) *work_bytes = scratch;
    if (total == 0) return TT_OK;

    double *vector_in = (double *)malloc((size_t)max_rank * sizeof(double));
    double *vector_out = (double *)malloc((size_t)max_rank * sizeof(double));
    long long *coords = (long long *)malloc((size_t)m * sizeof(long long));
    if (vector_in == NULL || vector_out == NULL || coords == NULL) {
        free(vector_in);
        free(vector_out);
        free(coords);
        return TT_OUT_OF_MEMORY;
    }

    for (long long n = 0; n < total; ++n) {
        long long quotient = n;
        for (int k = m - 1; k >= 0; --k) {
            coords[k] = quotient % dims[k];
            quotient /= dims[k];
        }

        vector_in[0] = 1.0;
        for (int k = 0; k < m; ++k) {
            const long long left_rank = ranks[k];
            const long long right_rank = ranks[k + 1];
            const long long dimension = dims[k];
            const long long coordinate = coords[k];
            const double *core = cores[k];

            for (long long b = 0; b < right_rank; ++b) vector_out[b] = 0.0;
            for (long long a = 0; a < left_rank; ++a) {
                const double left_value = vector_in[a];
                const double *slice =
                    core + ((a * dimension + coordinate) * right_rank);
                for (long long b = 0; b < right_rank; ++b) {
                    double core_value = slice[b];
                    if (isolate_nonfinite && !tt_is_finite(core_value)) {
                        core_value = 0.0;
                    }
                    vector_out[b] += left_value * core_value;
                }
            }
            memcpy(vector_in, vector_out,
                   (size_t)right_rank * sizeof(double));
        }
        out[n] = vector_in[0];
    }

    free(vector_in);
    free(vector_out);
    free(coords);
    return TT_OK;
}

TT_API int tt_scan_finite(const double *values,
                          long long count,
                          long long *nan_count,
                          long long *inf_count,
                          double *max_abs,
                          long long *first_bad_index) {
    if (values == NULL || count < 0) return TT_BAD_ARGUMENT;
    long long nans = 0;
    long long infs = 0;
    long long first_bad = -1;
    double largest = 0.0;

    for (long long i = 0; i < count; ++i) {
        double value = values[i];
        if (isnan(value)) {
            ++nans;
            if (first_bad < 0) first_bad = i;
        } else if (isinf(value)) {
            ++infs;
            if (first_bad < 0) first_bad = i;
        } else {
            double absolute = value < 0.0 ? -value : value;
            if (absolute > largest) largest = absolute;
        }
    }

    if (nan_count != NULL) *nan_count = nans;
    if (inf_count != NULL) *inf_count = infs;
    if (max_abs != NULL) *max_abs = largest;
    if (first_bad_index != NULL) *first_bad_index = first_bad;
    return TT_OK;
}

TT_API int tt_gradients(int m,
                        const long long *dims,
                        const long long *ranks,
                        const double *const *cores,
                        const double *upstream,
                        int isolate_nonfinite,
                        double *const *gradients,
                        unsigned long long *work_bytes) {
    if (!tt_check_dims(m, dims, ranks) || cores == NULL ||
        upstream == NULL || gradients == NULL) {
        return TT_BAD_ARGUMENT;
    }

    long long total = 1;
    for (int k = 0; k < m; ++k) {
        if (dims[k] == 0) {
            total = 0;
            break;
        }
        if (total > (long long)INT64_MAX / dims[k]) return TT_BAD_ARGUMENT;
        total *= dims[k];
    }

    long long max_rank = 1;
    long long rank_storage = 0;
    for (int k = 0; k <= m; ++k) {
        if (ranks[k] > max_rank) max_rank = ranks[k];
        rank_storage += ranks[k];
    }

    unsigned long long scratch =
        (unsigned long long)(rank_storage * (long long)sizeof(double) +
                            2 * max_rank * (long long)sizeof(double) +
                            m * (long long)sizeof(long long));
    if (work_bytes != NULL) *work_bytes = scratch;
    if (total == 0) return TT_OK;

    long long *offset = (long long *)malloc((size_t)(m + 1) * sizeof(long long));
    double *left_vectors =
        (double *)malloc((size_t)rank_storage * sizeof(double));
    double *right_a = (double *)malloc((size_t)max_rank * sizeof(double));
    double *right_b = (double *)malloc((size_t)max_rank * sizeof(double));
    long long *coords = (long long *)malloc((size_t)m * sizeof(long long));
    if (offset == NULL || left_vectors == NULL || right_a == NULL ||
        right_b == NULL || coords == NULL) {
        free(offset);
        free(left_vectors);
        free(right_a);
        free(right_b);
        free(coords);
        return TT_OUT_OF_MEMORY;
    }

    offset[0] = 0;
    for (int k = 0; k < m; ++k) offset[k + 1] = offset[k] + ranks[k];

    for (long long n = 0; n < total; ++n) {
        long long quotient = n;
        for (int k = m - 1; k >= 0; --k) {
            coords[k] = quotient % dims[k];
            quotient /= dims[k];
        }

        left_vectors[offset[0]] = 1.0;
        for (int k = 0; k < m; ++k) {
            const long long r0 = ranks[k];
            const long long r1 = ranks[k + 1];
            const long long d = dims[k];
            const long long coordinate = coords[k];
            const double *core = cores[k];
            double *next_vector = left_vectors + offset[k + 1];
            const double *current_vector = left_vectors + offset[k];

            for (long long b = 0; b < r1; ++b) next_vector[b] = 0.0;
            for (long long a = 0; a < r0; ++a) {
                const double left_value = current_vector[a];
                const double *slice =
                    core + ((a * d + coordinate) * r1);
                for (long long b = 0; b < r1; ++b) {
                    double core_value = slice[b];
                    if (isolate_nonfinite && !tt_is_finite(core_value)) {
                        core_value = 0.0;
                    }
                    next_vector[b] += left_value * core_value;
                }
            }
        }

        double *right_after = right_a;
        double *right_before = right_b;
        right_after[0] = upstream[n];
        if (isolate_nonfinite && !tt_is_finite(right_after[0])) {
            right_after[0] = 0.0;
        }

        for (int k = m - 1; k >= 0; --k) {
            const long long r0 = ranks[k];
            const long long r1 = ranks[k + 1];
            const long long d = dims[k];
            const long long coordinate = coords[k];
            const double *core = cores[k];
            const double *left_before = left_vectors + offset[k];
            double *gradient = gradients[k];

            for (long long a = 0; a < r0; ++a) {
                const double left_value = left_before[a];
                const long long gradient_base =
                    (a * d + coordinate) * r1;
                for (long long b = 0; b < r1; ++b) {
                    gradient[gradient_base + b] +=
                        left_value * right_after[b];
                }
            }

            for (long long a = 0; a < r0; ++a) {
                double adjoint = 0.0;
                const double *slice =
                    core + ((a * d + coordinate) * r1);
                for (long long b = 0; b < r1; ++b) {
                    double core_value = slice[b];
                    if (isolate_nonfinite && !tt_is_finite(core_value)) {
                        core_value = 0.0;
                    }
                    adjoint += right_after[b] * core_value;
                }
                right_before[a] = adjoint;
            }

            double *temporary = right_after;
            right_after = right_before;
            right_before = temporary;
        }
    }

    free(offset);
    free(left_vectors);
    free(right_a);
    free(right_b);
    free(coords);
    return TT_OK;
}

TT_API int tt_assemble_core(long long left_rank,
                            long long dimension,
                            long long right_rank,
                            long long fragment_count,
                            const long long *starts,
                            const long long *lengths,
                            const double *const *sources,
                            double *destination) {
    if (left_rank < 0 || dimension < 0 || right_rank <= 0 ||
        fragment_count < 0 || starts == NULL || lengths == NULL ||
        sources == NULL || destination == NULL) {
        return TT_BAD_ARGUMENT;
    }

    for (long long f = 0; f < fragment_count; ++f) {
        const long long start = starts[f];
        const long long length = lengths[f];
        if (start < 0 || length < 0 || start + length > dimension) {
            return TT_BAD_ARGUMENT;
        }
        if (length == 0) continue;
        const double *source = sources[f];
        if (source == NULL) return TT_BAD_ARGUMENT;
        const size_t row_bytes =
            (size_t)(length * right_rank) * sizeof(double);
        for (long long a = 0; a < left_rank; ++a) {
            const double *source_row =
                source + a * length * right_rank;
            double *destination_row =
                destination + (a * dimension + start) * right_rank;
            memcpy(destination_row, source_row, row_bytes);
        }
    }
    return TT_OK;
}
