#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__)
#define PMF_EXPORT __attribute__((visibility("default")))
#else
#define PMF_EXPORT
#endif

typedef struct PMFEngine PMFEngine;

struct PMFEngine {
    int rank;
    int user_capacity;
    int user_count;
    int item_capacity;
    int item_count;
    double *user_factor;
    double *user_bias;
    long *user_version;
    long *user_update_count;
    double *item_factor;
    double *item_bias;
    long *item_version;
    long *item_update_count;
    double user_factor_square_sum;
    double user_bias_square_sum;
    double item_factor_square_sum;
    double item_bias_square_sum;
};

typedef struct PMFUpdateInfo {
    double score_before;
    double score_after;
    double residual;
    double user_factor_norm_before;
    double item_factor_norm_before;
    long user_version;
    long item_version;
    int user_count;
    int item_count;
} PMFUpdateInfo;

static int pmf_finite_double(double value) {
    return isfinite(value);
}

PMF_EXPORT PMFEngine *pmf_engine_create(int rank) {
    if (rank <= 0 || rank > 256) {
        return NULL;
    }
    PMFEngine *engine = (PMFEngine *)calloc(1, sizeof(PMFEngine));
    if (engine == NULL) {
        return NULL;
    }
    engine->rank = rank;
    engine->user_capacity = 16;
    engine->item_capacity = 16;
    engine->user_factor = (double *)calloc((size_t)engine->user_capacity * (size_t)rank, sizeof(double));
    engine->user_bias = (double *)calloc(engine->user_capacity, sizeof(double));
    engine->user_version = (long *)calloc(engine->user_capacity, sizeof(long));
    engine->user_update_count = (long *)calloc(engine->user_capacity, sizeof(long));
    engine->item_factor = (double *)calloc((size_t)engine->item_capacity * (size_t)rank, sizeof(double));
    engine->item_bias = (double *)calloc(engine->item_capacity, sizeof(double));
    engine->item_version = (long *)calloc(engine->item_capacity, sizeof(long));
    engine->item_update_count = (long *)calloc(engine->item_capacity, sizeof(long));
    if (engine->user_factor == NULL || engine->user_bias == NULL ||
        engine->user_version == NULL || engine->user_update_count == NULL ||
        engine->item_factor == NULL || engine->item_bias == NULL ||
        engine->item_version == NULL || engine->item_update_count == NULL) {
        free(engine->user_factor);
        free(engine->user_bias);
        free(engine->user_version);
        free(engine->user_update_count);
        free(engine->item_factor);
        free(engine->item_bias);
        free(engine->item_version);
        free(engine->item_update_count);
        free(engine);
        return NULL;
    }
    return engine;
}

PMF_EXPORT void pmf_engine_destroy(PMFEngine *engine) {
    if (engine == NULL) {
        return;
    }
    free(engine->user_factor);
    free(engine->user_bias);
    free(engine->user_version);
    free(engine->user_update_count);
    free(engine->item_factor);
    free(engine->item_bias);
    free(engine->item_version);
    free(engine->item_update_count);
    free(engine);
}

PMF_EXPORT int pmf_user_count(const PMFEngine *engine) {
    return engine == NULL ? -1 : engine->user_count;
}

PMF_EXPORT int pmf_item_count(const PMFEngine *engine) {
    return engine == NULL ? -1 : engine->item_count;
}

static int grow_users(PMFEngine *engine, int required) {
    if (required <= engine->user_capacity) {
        return 0;
    }
    int capacity = engine->user_capacity > 0 ? engine->user_capacity : 16;
    while (capacity < required) {
        capacity *= 2;
    }
    size_t factor_bytes = (size_t)capacity * (size_t)engine->rank * sizeof(double);
    double *factors = (double *)realloc(engine->user_factor, factor_bytes);
    double *bias = (double *)realloc(engine->user_bias, (size_t)capacity * sizeof(double));
    long *versions = (long *)realloc(engine->user_version, (size_t)capacity * sizeof(long));
    long *updates = (long *)realloc(engine->user_update_count, (size_t)capacity * sizeof(long));
    if (factors == NULL || bias == NULL || versions == NULL || updates == NULL) {
        free(factors);
        free(bias);
        free(versions);
        free(updates);
        return -1;
    }
    memset(factors + (size_t)engine->user_capacity * engine->rank, 0,
           (size_t)(capacity - engine->user_capacity) * engine->rank * sizeof(double));
    memset(bias + engine->user_capacity, 0, (size_t)(capacity - engine->user_capacity) * sizeof(double));
    memset(versions + engine->user_capacity, 0, (size_t)(capacity - engine->user_capacity) * sizeof(long));
    memset(updates + engine->user_capacity, 0, (size_t)(capacity - engine->user_capacity) * sizeof(long));
    engine->user_factor = factors;
    engine->user_bias = bias;
    engine->user_version = versions;
    engine->user_update_count = updates;
    engine->user_capacity = capacity;
    return 0;
}

static int grow_items(PMFEngine *engine, int required) {
    if (required <= engine->item_capacity) {
        return 0;
    }
    int capacity = engine->item_capacity > 0 ? engine->item_capacity : 16;
    while (capacity < required) {
        capacity *= 2;
    }
    size_t factor_bytes = (size_t)capacity * (size_t)engine->rank * sizeof(double);
    double *factors = (double *)realloc(engine->item_factor, factor_bytes);
    double *bias = (double *)realloc(engine->item_bias, (size_t)capacity * sizeof(double));
    long *versions = (long *)realloc(engine->item_version, (size_t)capacity * sizeof(long));
    long *updates = (long *)realloc(engine->item_update_count, (size_t)capacity * sizeof(long));
    if (factors == NULL || bias == NULL || versions == NULL || updates == NULL) {
        free(factors);
        free(bias);
        free(versions);
        free(updates);
        return -1;
    }
    memset(factors + (size_t)engine->item_capacity * engine->rank, 0,
           (size_t)(capacity - engine->item_capacity) * engine->rank * sizeof(double));
    memset(bias + engine->item_capacity, 0, (size_t)(capacity - engine->item_capacity) * sizeof(double));
    memset(versions + engine->item_capacity, 0, (size_t)(capacity - engine->item_capacity) * sizeof(long));
    memset(updates + engine->item_capacity, 0, (size_t)(capacity - engine->item_capacity) * sizeof(long));
    engine->item_factor = factors;
    engine->item_bias = bias;
    engine->item_version = versions;
    engine->item_update_count = updates;
    engine->item_capacity = capacity;
    return 0;
}

PMF_EXPORT int pmf_add_user(PMFEngine *engine, const double *factors, double bias,
                            long version, long update_count) {
    if (engine == NULL || factors == NULL || !pmf_finite_double(bias) ||
        version < 0 || update_count < 0) {
        return -1;
    }
    int index = engine->user_count;
    if (grow_users(engine, index + 1) != 0) {
        return -2;
    }
    double norm_square = 0.0;
    for (int k = 0; k < engine->rank; ++k) {
        double value = factors[k];
        if (!pmf_finite_double(value)) {
            return -3;
        }
        engine->user_factor[(size_t)index * engine->rank + k] = value;
        norm_square += value * value;
    }
    engine->user_bias[index] = bias;
    engine->user_version[index] = version;
    engine->user_update_count[index] = update_count;
    engine->user_count += 1;
    engine->user_factor_square_sum += norm_square;
    engine->user_bias_square_sum += bias * bias;
    return index;
}

PMF_EXPORT int pmf_add_item(PMFEngine *engine, const double *factors, double bias,
                            long version, long update_count) {
    if (engine == NULL || factors == NULL || !pmf_finite_double(bias) ||
        version < 0 || update_count < 0) {
        return -1;
    }
    int index = engine->item_count;
    if (grow_items(engine, index + 1) != 0) {
        return -2;
    }
    double norm_square = 0.0;
    for (int k = 0; k < engine->rank; ++k) {
        double value = factors[k];
        if (!pmf_finite_double(value)) {
            return -3;
        }
        engine->item_factor[(size_t)index * engine->rank + k] = value;
        norm_square += value * value;
    }
    engine->item_bias[index] = bias;
    engine->item_version[index] = version;
    engine->item_update_count[index] = update_count;
    engine->item_count += 1;
    engine->item_factor_square_sum += norm_square;
    engine->item_bias_square_sum += bias * bias;
    return index;
}

PMF_EXPORT int pmf_get_user_state(const PMFEngine *engine, int index, double *factors,
                                  double *bias, long *version, long *update_count) {
    if (engine == NULL || index < 0 || index >= engine->user_count) {
        return -1;
    }
    if (factors != NULL) {
        memcpy(factors, engine->user_factor + (size_t)index * engine->rank,
               (size_t)engine->rank * sizeof(double));
    }
    if (bias != NULL) *bias = engine->user_bias[index];
    if (version != NULL) *version = engine->user_version[index];
    if (update_count != NULL) *update_count = engine->user_update_count[index];
    return 0;
}

PMF_EXPORT int pmf_get_item_state(const PMFEngine *engine, int index, double *factors,
                                  double *bias, long *version, long *update_count) {
    if (engine == NULL || index < 0 || index >= engine->item_count) {
        return -1;
    }
    if (factors != NULL) {
        memcpy(factors, engine->item_factor + (size_t)index * engine->rank,
               (size_t)engine->rank * sizeof(double));
    }
    if (bias != NULL) *bias = engine->item_bias[index];
    if (version != NULL) *version = engine->item_version[index];
    if (update_count != NULL) *update_count = engine->item_update_count[index];
    return 0;
}

PMF_EXPORT int pmf_predict(const PMFEngine *engine, int user_index, int item_index,
                           double global_mean, double *score) {
    if (engine == NULL || score == NULL || user_index < 0 || user_index >= engine->user_count ||
        item_index < 0 || item_index >= engine->item_count || !pmf_finite_double(global_mean)) {
        return -1;
    }
    double dot = 0.0;
    const double *user = engine->user_factor + (size_t)user_index * engine->rank;
    const double *item = engine->item_factor + (size_t)item_index * engine->rank;
    for (int k = 0; k < engine->rank; ++k) {
        dot += user[k] * item[k];
    }
    *score = global_mean + engine->user_bias[user_index] + engine->item_bias[item_index] + dot;
    return pmf_finite_double(*score) ? 0 : -2;
}

PMF_EXPORT int pmf_update(PMFEngine *engine, int user_index, int item_index, double rating,
                          double global_mean, double learning_rate,
                          double factor_regularization, double bias_regularization,
                          PMFUpdateInfo *info, double *user_after, double *item_after) {
    if (engine == NULL || user_index < 0 || user_index >= engine->user_count ||
        item_index < 0 || item_index >= engine->item_count ||
        !pmf_finite_double(rating) || !pmf_finite_double(global_mean) ||
        !(learning_rate > 0.0) || learning_rate >= 10.0 ||
        factor_regularization < 0.0 || bias_regularization < 0.0) {
        return -1;
    }
    double score_before = 0.0;
    if (pmf_predict(engine, user_index, item_index, global_mean, &score_before) != 0) {
        return -2;
    }
    double residual = rating - score_before;
    double *user = engine->user_factor + (size_t)user_index * engine->rank;
    double *item = engine->item_factor + (size_t)item_index * engine->rank;
    double user_norm_before = 0.0;
    double item_norm_before = 0.0;
    double user_norm_after = 0.0;
    double item_norm_after = 0.0;
    for (int k = 0; k < engine->rank; ++k) {
        double user_value = user[k];
        double item_value = item[k];
        user_norm_before += user_value * user_value;
        item_norm_before += item_value * item_value;
        double next_user = user_value + learning_rate *
            (residual * item_value - factor_regularization * user_value);
        double next_item = item_value + learning_rate *
            (residual * user_value - factor_regularization * item_value);
        if (!pmf_finite_double(next_user) || !pmf_finite_double(next_item)) {
            return -3;
        }
        user[k] = next_user;
        item[k] = next_item;
        user_norm_after += next_user * next_user;
        item_norm_after += next_item * next_item;
        if (user_after != NULL) user_after[k] = next_user;
        if (item_after != NULL) item_after[k] = next_item;
    }
    double user_bias_before = engine->user_bias[user_index];
    double item_bias_before = engine->item_bias[item_index];
    double user_bias_after = user_bias_before +
        learning_rate * (residual - bias_regularization * user_bias_before);
    double item_bias_after = item_bias_before +
        learning_rate * (residual - bias_regularization * item_bias_before);
    if (!pmf_finite_double(user_bias_after) || !pmf_finite_double(item_bias_after)) {
        return -3;
    }
    engine->user_bias[user_index] = user_bias_after;
    engine->item_bias[item_index] = item_bias_after;
    engine->user_factor_square_sum += user_norm_after - user_norm_before;
    engine->item_factor_square_sum += item_norm_after - item_norm_before;
    engine->user_bias_square_sum += user_bias_after * user_bias_after -
        user_bias_before * user_bias_before;
    engine->item_bias_square_sum += item_bias_after * item_bias_after -
        item_bias_before * item_bias_before;
    engine->user_version[user_index] += 1;
    engine->item_version[item_index] += 1;
    engine->user_update_count[user_index] += 1;
    engine->item_update_count[item_index] += 1;
    double score_after = 0.0;
    if (pmf_predict(engine, user_index, item_index, global_mean, &score_after) != 0) {
        return -4;
    }
    if (info != NULL) {
        info->score_before = score_before;
        info->score_after = score_after;
        info->residual = residual;
        info->user_factor_norm_before = user_norm_before;
        info->item_factor_norm_before = item_norm_before;
        info->user_version = engine->user_version[user_index];
        info->item_version = engine->item_version[item_index];
        info->user_count = engine->user_count;
        info->item_count = engine->item_count;
    }
    return 0;
}

PMF_EXPORT int pmf_objective(const PMFEngine *engine, const int *user_indices,
                             const int *item_indices, const double *ratings, int count,
                             double global_mean, double factor_regularization,
                             double bias_regularization, double *data_loss,
                             double *factor_regularizer, double *bias_regularizer,
                             double *total_objective) {
    if (engine == NULL || count < 0 || (count > 0 && (user_indices == NULL ||
        item_indices == NULL || ratings == NULL)) ||
        !pmf_finite_double(global_mean) || factor_regularization < 0.0 ||
        bias_regularization < 0.0) {
        return -1;
    }
    double loss = 0.0;
    for (int record = 0; record < count; ++record) {
        int user_index = user_indices[record];
        int item_index = item_indices[record];
        double score = 0.0;
        if (pmf_predict(engine, user_index, item_index, global_mean, &score) != 0) {
            return -2;
        }
        double error = ratings[record] - score;
        loss += 0.5 * error * error;
    }
    double factor_reg = 0.5 * factor_regularization *
        (engine->user_factor_square_sum + engine->item_factor_square_sum);
    double bias_reg = 0.5 * bias_regularization *
        (engine->user_bias_square_sum + engine->item_bias_square_sum);
    if (data_loss != NULL) *data_loss = loss;
    if (factor_regularizer != NULL) *factor_regularizer = factor_reg;
    if (bias_regularizer != NULL) *bias_regularizer = bias_reg;
    if (total_objective != NULL) *total_objective = loss + factor_reg + bias_reg;
    return 0;
}

PMF_EXPORT int pmf_regularization(const PMFEngine *engine, double factor_regularization,
                                  double bias_regularization, double *factor_regularizer,
                                  double *bias_regularizer, double *total_regularizer) {
    if (engine == NULL || factor_regularization < 0.0 || bias_regularization < 0.0) {
        return -1;
    }
    double factor_reg = 0.5 * factor_regularization *
        (engine->user_factor_square_sum + engine->item_factor_square_sum);
    double bias_reg = 0.5 * bias_regularization *
        (engine->user_bias_square_sum + engine->item_bias_square_sum);
    if (factor_regularizer != NULL) *factor_regularizer = factor_reg;
    if (bias_regularizer != NULL) *bias_regularizer = bias_reg;
    if (total_regularizer != NULL) *total_regularizer = factor_reg + bias_reg;
    return 0;
}

PMF_EXPORT int pmf_update_batch(PMFEngine *engine, int count, const int *user_indices,
                                const int *item_indices, const double *ratings,
                                double global_mean, double learning_rate,
                                double factor_regularization, double bias_regularization,
                                PMFUpdateInfo *infos) {
    if (engine == NULL || count < 0 || (count > 0 && (user_indices == NULL ||
        item_indices == NULL || ratings == NULL))) {
        return -1;
    }
    for (int record = 0; record < count; ++record) {
        int status = pmf_update(engine, user_indices[record], item_indices[record],
                                ratings[record], global_mean, learning_rate,
                                factor_regularization, bias_regularization,
                                infos == NULL ? NULL : &infos[record], NULL, NULL);
        if (status != 0) {
            return status;
        }
    }
    return 0;
}
