#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define AF_OK 0
#define AF_BAD_ARGUMENT 1
#define AF_NO_MEMORY 2
#define AF_NONFINITE 3
#define AF_ZERO_NORM 4
#define AF_BAD_LABEL 5

static inline double af_dot(const double *a, const double *b, long long dim) {
    double value = 0.0;
    long long index;
    for (index = 0; index < dim; ++index) {
        value += a[index] * b[index];
    }
    return value;
}

static inline double af_clamp_cosine(double value, double eps) {
    if (!isfinite(value)) {
        return value;
    }
    if (value >= 1.0 - eps) {
        return 1.0 - eps;
    }
    if (value <= -1.0 + eps) {
        return -1.0 + eps;
    }
    return value;
}

typedef struct {
    double angle;
    double cosine;
    double margin_cosine;
    double logit;
    double derivative;
} af_target_values;

static inline af_target_values af_target(
    double cosine,
    double scale,
    double margin,
    double cos_margin,
    double sin_margin,
    double eps,
    int easy_margin
) {
    af_target_values out;
    double clamps = af_clamp_cosine(cosine, eps);
    double sine;
    double angle;
    double margin_cosine;
    double derivative;

    if (!isfinite(clamps)) {
        out.angle = NAN;
        out.cosine = clamps;
        out.margin_cosine = NAN;
        out.logit = NAN;
        out.derivative = NAN;
        return out;
    }
    angle = acos(clamps);
    sine = sqrt(fmax(0.0, 1.0 - clamps * clamps));
    if (easy_margin && angle + margin > 3.14159265358979323846) {
        margin_cosine = clamps;
        derivative = 1.0;
    } else {
        margin_cosine = clamps * cos_margin - sine * sin_margin;
        derivative = (cos_margin * sine + clamps * sin_margin) / sine;
    }
    out.angle = angle;
    out.cosine = clamps;
    out.margin_cosine = margin_cosine;
    out.logit = scale * margin_cosine;
    out.derivative = derivative;
    return out;
}

int af_row_norms(
    const double *weights,
    long long rows,
    long long dim,
    double *norms
) {
    long long row;
    if (weights == NULL || norms == NULL || rows < 0 || dim <= 0) {
        return AF_BAD_ARGUMENT;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (row = 0; row < rows; ++row) {
        long long index;
        double total = 0.0;
        const double *source = weights + row * dim;
        for (index = 0; index < dim; ++index) {
            if (!isfinite(source[index])) {
                total = NAN;
                break;
            }
            total += source[index] * source[index];
        }
        norms[row] = total;
    }
    for (row = 0; row < rows; ++row) {
        double total = norms[row];
        if (!isfinite(total)) {
            return AF_NONFINITE;
        }
        if (!(total > 0.0)) {
            return AF_ZERO_NORM;
        }
        norms[row] = sqrt(total);
    }
    return AF_OK;
}

typedef struct {
    long long n;
    long long dim;
    long long rows;
    long long shard_count;
    const double *embeddings;
    const long long *shard_offsets;
    const double *const *shard_weights;
    const double *row_norms;
    const long long *target_rows;
    const int32_t *row_shard;
    double *inverse_embedding_norms;
    double *logsumexp;
    double *target_derivatives;
    double scale;
    double margin;
    double cos_margin;
    double sin_margin;
    double eps;
    double grad_scale;
    int normalize;
    int easy_margin;
} af_context;

static inline const double *af_weight_row(const af_context *ctx, long long q) {
    long long shard = ctx->row_shard[q];
    long long local = q - ctx->shard_offsets[shard];
    return ctx->shard_weights[shard] + local * ctx->dim;
}

static inline double af_cosine_at(const af_context *ctx, long long sample, long long q) {
    const double *x = ctx->embeddings + sample * ctx->dim;
    const double *w = af_weight_row(ctx, q);
    double value = af_dot(x, w, ctx->dim) * ctx->inverse_embedding_norms[sample];
    if (ctx->normalize) {
        value /= ctx->row_norms[q];
    }
    return value;
}

static inline double af_logit_at(
    const af_context *ctx,
    double cosine,
    long long sample,
    long long q
) {
    if (q == ctx->target_rows[sample]) {
        return ctx->scale * af_target(
            cosine,
            ctx->scale,
            ctx->margin,
            ctx->cos_margin,
            ctx->sin_margin,
            ctx->eps,
            ctx->easy_margin
        ).margin_cosine;
    }
    return ctx->scale * cosine;
}

static int af_prepare_embedding_norms(af_context *ctx, int threads) {
    long long sample;
    int bad = AF_OK;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (sample = 0; sample < ctx->n; ++sample) {
        long long index;
        double total = 0.0;
        const double *x = ctx->embeddings + sample * ctx->dim;
        for (index = 0; index < ctx->dim; ++index) {
            if (!isfinite(x[index])) {
                total = NAN;
                break;
            }
            total += x[index] * x[index];
        }
        if (!isfinite(total)) {
            ctx->inverse_embedding_norms[sample] = NAN;
#ifdef _OPENMP
#pragma omp atomic write
#endif
            bad = AF_NONFINITE;
        } else if (!(total > 0.0)) {
            ctx->inverse_embedding_norms[sample] = NAN;
#ifdef _OPENMP
#pragma omp atomic write
#endif
            bad = AF_ZERO_NORM;
        } else {
            ctx->inverse_embedding_norms[sample] =
                ctx->normalize ? 1.0 / sqrt(total) : 1.0;
        }
    }
    return bad;
}

static void af_write_target(
    const af_context *ctx,
    long long sample,
    double cosine,
    double *target_angle,
    double *target_cosine,
    double *target_margin_cosine,
    double *target_logit,
    double *sample_loss,
    double lse
) {
    af_target_values target = af_target(
        cosine,
        ctx->scale,
        ctx->margin,
        ctx->cos_margin,
        ctx->sin_margin,
        ctx->eps,
        ctx->easy_margin
    );
    target_angle[sample] = target.angle;
    target_cosine[sample] = target.cosine;
    target_margin_cosine[sample] = target.margin_cosine;
    target_logit[sample] = target.logit;
    ctx->target_derivatives[sample] = target.derivative;
    sample_loss[sample] = lse - target.logit;
}

static int af_forward_no_tile(
    af_context *ctx,
    int threads,
    double *target_angle,
    double *target_cosine,
    double *target_margin_cosine,
    double *target_logit,
    double *sample_loss
) {
    long long sample;
    int bad = AF_OK;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (sample = 0; sample < ctx->n; ++sample) {
        long long q;
        long long target_row = ctx->target_rows[sample];
        double maximum = -INFINITY;
        double sum = 0.0;
        double target_cos = 0.0;
        for (q = 0; q < ctx->rows; ++q) {
            double cosine = af_cosine_at(ctx, sample, q);
            double logit;
            if (!isfinite(cosine)) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
                bad = AF_NONFINITE;
                maximum = NAN;
                break;
            }
            if (q == target_row) {
                target_cos = cosine;
                logit = af_target(
                    cosine,
                    ctx->scale,
                    ctx->margin,
                    ctx->cos_margin,
                    ctx->sin_margin,
                    ctx->eps,
                    ctx->easy_margin
                ).logit;
            } else {
                logit = ctx->scale * cosine;
            }
            if (!isfinite(logit)) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
                bad = AF_NONFINITE;
                maximum = NAN;
                break;
            }
            if (logit > maximum) {
                sum = sum * exp(maximum - logit) + 1.0;
                maximum = logit;
            } else {
                sum += exp(logit - maximum);
            }
        }
        if (isfinite(maximum) && sum > 0.0) {
            double lse = maximum + log(sum);
            ctx->logsumexp[sample] = lse;
            af_write_target(
                ctx,
                sample,
                target_cos,
                target_angle,
                target_cosine,
                target_margin_cosine,
                target_logit,
                sample_loss,
                lse
            );
        } else {
            ctx->logsumexp[sample] = NAN;
        }
    }
    return bad;
}

static int af_fill_tile(
    const af_context *ctx,
    double *tile,
    long long start,
    long long count,
    int threads
) {
    int bad = AF_OK;
    if (ctx->rows >= (long long)threads * 2) {
        long long q;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for (q = 0; q < ctx->rows; ++q) {
            long long offset;
            const double *w = af_weight_row(ctx, q);
            double inverse_weight = ctx->normalize ? 1.0 / ctx->row_norms[q] : 1.0;
            for (offset = 0; offset < count; ++offset) {
                long long sample = start + offset;
                const double *x = ctx->embeddings + sample * ctx->dim;
                double value = af_dot(x, w, ctx->dim) *
                    ctx->inverse_embedding_norms[sample] * inverse_weight;
                tile[offset * ctx->rows + q] = value;
                if (!isfinite(value)) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
                    bad = AF_NONFINITE;
                }
            }
        }
    } else {
        long long offset;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for (offset = 0; offset < count; ++offset) {
            long long sample = start + offset;
            long long q;
            const double *x = ctx->embeddings + sample * ctx->dim;
            double inverse_x = ctx->inverse_embedding_norms[sample];
            for (q = 0; q < ctx->rows; ++q) {
                const double *w = af_weight_row(ctx, q);
                double inverse_weight = ctx->normalize ? 1.0 / ctx->row_norms[q] : 1.0;
                double value = af_dot(x, w, ctx->dim) * inverse_x * inverse_weight;
                tile[offset * ctx->rows + q] = value;
                if (!isfinite(value)) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
                    bad = AF_NONFINITE;
                }
            }
        }
    }
    return bad;
}

static int af_forward_tile(
    af_context *ctx,
    const double *tile,
    long long start,
    long long count,
    int threads,
    double *target_angle,
    double *target_cosine,
    double *target_margin_cosine,
    double *target_logit,
    double *sample_loss
) {
    long long offset;
    int bad = AF_OK;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (offset = 0; offset < count; ++offset) {
        long long sample = start + offset;
        long long target_row = ctx->target_rows[sample];
        const double *values = tile + offset * ctx->rows;
        af_target_values target = af_target(
            values[target_row],
            ctx->scale,
            ctx->margin,
            ctx->cos_margin,
            ctx->sin_margin,
            ctx->eps,
            ctx->easy_margin
        );
        double maximum = -INFINITY;
        double sum = 0.0;
        long long q;
        for (q = 0; q < ctx->rows; ++q) {
            double logit = q == target_row ? target.logit : ctx->scale * values[q];
            if (!isfinite(logit)) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
                bad = AF_NONFINITE;
                maximum = NAN;
                break;
            }
            if (logit > maximum) {
                maximum = logit;
            }
        }
        if (isfinite(maximum)) {
            for (q = 0; q < ctx->rows; ++q) {
                double logit = q == target_row ? target.logit : ctx->scale * values[q];
                sum += exp(logit - maximum);
            }
            ctx->logsumexp[sample] = maximum + log(sum);
            ctx->target_derivatives[sample] = target.derivative;
            target_angle[sample] = target.angle;
            target_cosine[sample] = target.cosine;
            target_margin_cosine[sample] = target.margin_cosine;
            target_logit[sample] = target.logit;
            sample_loss[sample] = ctx->logsumexp[sample] - target.logit;
        } else {
            ctx->logsumexp[sample] = NAN;
        }
    }
    return bad;
}

static inline double af_cached_cosine(
    const af_context *ctx,
    const double *tile,
    long long start,
    long long sample,
    long long q
) {
    if (tile != NULL) {
        return tile[(sample - start) * ctx->rows + q];
    }
    return af_cosine_at(ctx, sample, q);
}

static int af_backward_embeddings(
    af_context *ctx,
    const double *tile,
    long long start,
    long long count,
    int threads,
    const double *target_margin_cosine,
    double *grad_embeddings
) {
    long long offset;
    int bad = AF_OK;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (offset = 0; offset < count; ++offset) {
        long long sample = start + offset;
        long long target_row = ctx->target_rows[sample];
        double lse = ctx->logsumexp[sample];
        double inverse_x = ctx->inverse_embedding_norms[sample];
        const double *x = ctx->embeddings + sample * ctx->dim;
        double *gradient = grad_embeddings + sample * ctx->dim;
        long long q;
        long long index;
        memset(gradient, 0, (size_t)ctx->dim * sizeof(double));
        for (q = 0; q < ctx->rows; ++q) {
            double cosine = af_cached_cosine(ctx, tile, start, sample, q);
            double logit = q == target_row
                ? ctx->scale * target_margin_cosine[sample]
                : ctx->scale * cosine;
            double probability;
            double coefficient;
            const double *w = af_weight_row(ctx, q);
            double inverse_weight = ctx->normalize ? 1.0 / ctx->row_norms[q] : 1.0;
            if (!isfinite(logit) || !isfinite(lse)) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
                bad = AF_NONFINITE;
                break;
            }
            probability = exp(logit - lse);
            coefficient = probability;
            if (q == target_row) {
                coefficient = (probability - 1.0) * ctx->target_derivatives[sample];
            }
            coefficient *= ctx->scale;
            for (index = 0; index < ctx->dim; ++index) {
                gradient[index] += coefficient * w[index] * inverse_weight;
            }
        }
        if (ctx->normalize) {
            double dot = 0.0;
            for (index = 0; index < ctx->dim; ++index) {
                dot += gradient[index] * x[index] * inverse_x;
            }
            for (index = 0; index < ctx->dim; ++index) {
                gradient[index] =
                    inverse_x * gradient[index] -
                    x[index] * inverse_x * inverse_x * dot;
            }
        }
        for (index = 0; index < ctx->dim; ++index) {
            gradient[index] *= ctx->grad_scale;
        }
    }
    return bad;
}

static int af_backward_weights(
    af_context *ctx,
    const double *tile,
    long long start,
    long long count,
    int threads,
    const double *target_margin_cosine,
    double *const *grad_shard_weights
) {
    long long q;
    int bad = AF_OK;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (q = 0; q < ctx->rows; ++q) {
        long long shard = ctx->row_shard[q];
        long long local = q - ctx->shard_offsets[shard];
        double *gradient = grad_shard_weights[shard] + local * ctx->dim;
        long long offset;
        long long index;
        for (offset = 0; offset < count; ++offset) {
            long long sample = start + offset;
            long long target_row = ctx->target_rows[sample];
            double cosine = af_cached_cosine(ctx, tile, start, sample, q);
            double logit = q == target_row
                ? ctx->scale * target_margin_cosine[sample]
                : ctx->scale * cosine;
            double probability;
            double coefficient;
            double inverse_x = ctx->inverse_embedding_norms[sample];
            const double *x = ctx->embeddings + sample * ctx->dim;
            if (!isfinite(logit) || !isfinite(ctx->logsumexp[sample])) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
                bad = AF_NONFINITE;
                break;
            }
            probability = exp(logit - ctx->logsumexp[sample]);
            coefficient = probability;
            if (q == target_row) {
                coefficient = (probability - 1.0) * ctx->target_derivatives[sample];
            }
            coefficient *= ctx->scale;
            for (index = 0; index < ctx->dim; ++index) {
                gradient[index] += coefficient * x[index] * inverse_x;
            }
        }
    }
    return bad;
}

static int af_finalize_weight_gradients(
    af_context *ctx,
    int threads,
    double *const *grad_shard_weights
) {
    long long q;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (q = 0; q < ctx->rows; ++q) {
        long long shard = ctx->row_shard[q];
        long long local = q - ctx->shard_offsets[shard];
        const double *w = af_weight_row(ctx, q);
        double *gradient = grad_shard_weights[shard] + local * ctx->dim;
        double inverse_weight = ctx->normalize ? 1.0 / ctx->row_norms[q] : 1.0;
        long long index;
        if (ctx->normalize) {
            double dot = 0.0;
            for (index = 0; index < ctx->dim; ++index) {
                dot += gradient[index] * w[index] * inverse_weight;
            }
            for (index = 0; index < ctx->dim; ++index) {
                gradient[index] =
                    inverse_weight * (gradient[index] - w[index] * inverse_weight * dot);
            }
        }
        for (index = 0; index < ctx->dim; ++index) {
            gradient[index] *= ctx->grad_scale;
        }
    }
    return AF_OK;
}

int af_compute(
    long long n,
    long long dim,
    long long shard_count,
    const double *embeddings,
    const long long *shard_offsets,
    const double *const *shard_weights,
    const double *row_norms,
    const long long *target_rows,
    double scale,
    double margin,
    double eps,
    int normalize,
    int easy_margin,
    double grad_scale,
    long long tile_samples,
    int thread_request,
    double *target_angle,
    double *target_cosine,
    double *target_margin_cosine,
    double *target_logit,
    double *sample_loss,
    double *target_derivatives,
    double *grad_embeddings,
    double *const *grad_shard_weights,
    unsigned long long *work_bytes
) {
    af_context ctx;
    long long rows;
    long long index;
    long long shard;
    int threads = thread_request > 0 ? thread_request : 1;
    int status = AF_OK;
    double *inverse_norms = NULL;
    double *lse = NULL;
    int32_t *row_shard = NULL;
    double *tile = NULL;
    long long tile_rows = 0;

    if (n < 0 || dim <= 0 || shard_count < 0 || embeddings == NULL ||
        shard_offsets == NULL || shard_weights == NULL || row_norms == NULL ||
        target_rows == NULL || target_angle == NULL || target_cosine == NULL ||
        target_margin_cosine == NULL || target_logit == NULL ||
        sample_loss == NULL || target_derivatives == NULL ||
        grad_embeddings == NULL ||
        grad_shard_weights == NULL) {
        return AF_BAD_ARGUMENT;
    }
    if (shard_count > INT32_MAX) {
        return AF_BAD_ARGUMENT;
    }
    if (n == 0) {
        if (work_bytes != NULL) {
            *work_bytes = 0;
        }
        return AF_OK;
    }
    if (shard_offsets[0] != 0) {
        return AF_BAD_ARGUMENT;
    }
    for (shard = 0; shard < shard_count; ++shard) {
        if (shard_offsets[shard + 1] < shard_offsets[shard] ||
            (shard_offsets[shard + 1] > shard_offsets[shard] &&
             (shard_weights[shard] == NULL || grad_shard_weights[shard] == NULL))) {
            return AF_BAD_ARGUMENT;
        }
    }
    rows = shard_offsets[shard_count];
    if (rows <= 0) {
        return AF_BAD_ARGUMENT;
    }
    for (index = 0; index < n; ++index) {
        if (target_rows[index] < 0 || target_rows[index] >= rows) {
            return AF_BAD_LABEL;
        }
    }
    for (index = 0; index < rows; ++index) {
        if (!isfinite(row_norms[index]) || !(row_norms[index] > 0.0)) {
            return AF_ZERO_NORM;
        }
    }
#ifdef _OPENMP
    if (threads > omp_get_max_threads()) {
        threads = omp_get_max_threads();
    }
#endif
    if (threads < 1) {
        threads = 1;
    }

    inverse_norms = (double *)malloc((size_t)n * sizeof(double));
    lse = (double *)malloc((size_t)n * sizeof(double));
    row_shard = (int32_t *)malloc((size_t)rows * sizeof(int32_t));
    if (inverse_norms == NULL || lse == NULL || row_shard == NULL) {
        status = AF_NO_MEMORY;
        goto cleanup;
    }
    for (shard = 0; shard < shard_count; ++shard) {
        long long begin = shard_offsets[shard];
        long long end = shard_offsets[shard + 1];
        long long local;
        if (end > begin) {
            memset(
                grad_shard_weights[shard],
                0,
                (size_t)(end - begin) * (size_t)dim * sizeof(double)
            );
        }
        for (local = 0; local < end - begin; ++local) {
            row_shard[begin + local] = shard;
        }
    }
    if (tile_samples > 0 && n >= 8) {
        tile_rows = tile_samples;
        if (tile_rows > n) {
            tile_rows = n;
        }
        tile = (double *)malloc(
            (size_t)tile_rows * (size_t)rows * sizeof(double)
        );
        if (tile == NULL) {
            status = AF_NO_MEMORY;
            goto cleanup;
        }
    }
    if (work_bytes != NULL) {
        *work_bytes =
            (unsigned long long)tile_rows * (unsigned long long)rows *
                (unsigned long long)sizeof(double) +
            (unsigned long long)rows * (unsigned long long)sizeof(int32_t) +
            (unsigned long long)n * 2ULL * (unsigned long long)sizeof(double);
    }

    ctx.n = n;
    ctx.dim = dim;
    ctx.rows = rows;
    ctx.shard_count = shard_count;
    ctx.embeddings = embeddings;
    ctx.shard_offsets = shard_offsets;
    ctx.shard_weights = shard_weights;
    ctx.row_norms = row_norms;
    ctx.target_rows = target_rows;
    ctx.row_shard = row_shard;
    ctx.inverse_embedding_norms = inverse_norms;
    ctx.logsumexp = lse;
    ctx.target_derivatives = target_derivatives;
    ctx.scale = scale;
    ctx.margin = margin;
    ctx.cos_margin = cos(margin);
    ctx.sin_margin = sin(margin);
    ctx.eps = eps;
    ctx.grad_scale = grad_scale;
    ctx.normalize = normalize;
    ctx.easy_margin = easy_margin;

    status = af_prepare_embedding_norms(&ctx, threads);
    if (status != AF_OK) {
        goto cleanup;
    }
    if (tile_rows > 0) {
        long long start;
        for (start = 0; start < n; start += tile_rows) {
            long long count = n - start < tile_rows ? n - start : tile_rows;
            status = af_fill_tile(&ctx, tile, start, count, threads);
            if (status != AF_OK) {
                goto cleanup;
            }
            status = af_forward_tile(
                &ctx,
                tile,
                start,
                count,
                threads,
                target_angle,
                target_cosine,
                target_margin_cosine,
                target_logit,
                sample_loss
            );
            if (status != AF_OK) {
                goto cleanup;
            }
            status = af_backward_embeddings(
                &ctx,
                tile,
                start,
                count,
                threads,
                target_margin_cosine,
                grad_embeddings
            );
            if (status != AF_OK) {
                goto cleanup;
            }
            status = af_backward_weights(
                &ctx,
                tile,
                start,
                count,
                threads,
                target_margin_cosine,
                grad_shard_weights
            );
            if (status != AF_OK) {
                goto cleanup;
            }
        }
        status = af_finalize_weight_gradients(
            &ctx, threads, grad_shard_weights
        );
        if (status != AF_OK) {
            goto cleanup;
        }
    } else {
        status = af_forward_no_tile(
            &ctx,
            threads,
            target_angle,
            target_cosine,
            target_margin_cosine,
            target_logit,
            sample_loss
        );
        if (status != AF_OK) {
            goto cleanup;
        }
        status = af_backward_embeddings(
            &ctx,
            NULL,
            0,
            n,
            threads,
            target_margin_cosine,
            grad_embeddings
        );
        if (status != AF_OK) {
            goto cleanup;
        }
        status = af_backward_weights(
            &ctx,
            NULL,
            0,
            n,
            threads,
            target_margin_cosine,
            grad_shard_weights
        );
        if (status != AF_OK) {
            goto cleanup;
        }
        status = af_finalize_weight_gradients(
            &ctx, threads, grad_shard_weights
        );
    }

cleanup:
    free(inverse_norms);
    free(lse);
    free(row_shard);
    free(tile);
    return status;
}
