#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__)
#define PMF_FAST_EXPORT __attribute__((visibility("default")))
#else
#define PMF_FAST_EXPORT
#endif

#define PMF_FAST_UINT64_MAX UINT64_MAX

typedef struct FastEntity {
    char *id;
    double *factor;
    double bias;
    long version;
    long update_count;
} FastEntity;

typedef struct FastPair {
    char *user_id;
    char *item_id;
} FastPair;

typedef struct FastEntityTable {
    int capacity;
    int count;
    char **keys;
    int *indices;
} FastEntityTable;

typedef struct FastPairTable {
    int capacity;
    int count;
    int *occupied;
    FastPair *keys;
} FastPairTable;

typedef struct FastPMF {
    int rank;
    double learning_rate;
    double factor_regularization;
    double bias_regularization;
    double init_scale;
    uint64_t seed;
    double global_mean;
    long sequence;
    long received;
    long accepted;
    long duplicates;
    long invalid;
    FastEntityTable users;
    FastEntityTable items;
    FastPairTable pairs;
    FastEntity *user_entities;
    FastEntity *item_entities;
    int user_capacity;
    int item_capacity;
    int *record_users;
    int *record_items;
    double *record_ratings;
    int record_capacity;
    int record_count;
    double user_factor_square_sum;
    double user_bias_square_sum;
    double item_factor_square_sum;
    double item_bias_square_sum;
} FastPMF;

typedef struct FastIngestReport {
    long received;
    long accepted;
    long duplicates;
    long invalid;
    long sequence;
    int user_count;
    int item_count;
    int unique_pairs;
    double global_mean;
} FastIngestReport;

PMF_FAST_EXPORT void pmf_fast_destroy(FastPMF *engine);

static uint64_t fast_fnv1a(const char *text) {
    uint64_t hash = 0xcbf29ce484222325ULL;
    const unsigned char *bytes = (const unsigned char *)text;
    while (*bytes) {
        hash ^= (uint64_t)(*bytes++);
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

static uint64_t fast_mix(uint64_t value) {
    value ^= value >> 30;
    value *= 0xbf58476d1ce4e5b9ULL;
    value ^= value >> 27;
    value *= 0x94d049bb133111ebULL;
    value ^= value >> 31;
    return value;
}

static int table_next_capacity(int capacity) {
    return capacity == 0 ? 1024 : capacity * 2;
}

static int entity_table_init(FastEntityTable *table, int capacity) {
    table->capacity = capacity;
    table->count = 0;
    table->keys = (char **)calloc((size_t)capacity, sizeof(char *));
    table->indices = (int *)calloc((size_t)capacity, sizeof(int));
    return table->keys && table->indices ? 0 : -1;
}

static void entity_table_free(FastEntityTable *table) {
    free(table->keys);
    free(table->indices);
    table->keys = NULL;
    table->indices = NULL;
}

static int entity_table_find(const FastEntityTable *table, const char *id, uint64_t hash) {
    if (table->capacity == 0) return -1;
    int slot = (int)(hash % (uint64_t)table->capacity);
    for (int probe = 0; probe < table->capacity; ++probe) {
        if (table->keys[slot] == NULL) return -1;
        if (strcmp(table->keys[slot], id) == 0) return table->indices[slot];
        slot = (slot + 1) % table->capacity;
    }
    return -1;
}

static int entity_table_resize(FastEntityTable *table) {
    int new_capacity = table_next_capacity(table->capacity);
    char **new_keys = (char **)calloc((size_t)new_capacity, sizeof(char *));
    int *new_indices = (int *)calloc((size_t)new_capacity, sizeof(int));
    if (!new_keys || !new_indices) {
        free(new_keys);
        free(new_indices);
        return -1;
    }
    for (int slot = 0; slot < table->capacity; ++slot) {
        if (table->keys[slot] == NULL) continue;
        const char *id = table->keys[slot];
        uint64_t hash = fast_fnv1a(id);
        int next = (int)(hash % (uint64_t)new_capacity);
        while (new_keys[next] != NULL) next = (next + 1) % new_capacity;
        new_keys[next] = table->keys[slot];
        new_indices[next] = table->indices[slot];
    }
    free(table->keys);
    free(table->indices);
    table->keys = new_keys;
    table->indices = new_indices;
    table->capacity = new_capacity;
    return 0;
}

static int entity_table_insert(FastEntityTable *table, const char *id, int index) {
    if ((table->count + 1) * 10 >= table->capacity * 7) {
        if (entity_table_resize(table) != 0) return -1;
    }
    uint64_t hash = fast_fnv1a(id);
    int slot = (int)(hash % (uint64_t)table->capacity);
    while (table->keys[slot] != NULL) {
        if (strcmp(table->keys[slot], id) == 0) return table->indices[slot];
        slot = (slot + 1) % table->capacity;
    }
    table->keys[slot] = (char *)id;
    table->indices[slot] = index;
    table->count += 1;
    return index;
}

static int pair_table_init(FastPairTable *table, int capacity) {
    table->capacity = capacity;
    table->count = 0;
    table->occupied = (int *)calloc((size_t)capacity, sizeof(int));
    table->keys = (FastPair *)calloc((size_t)capacity, sizeof(FastPair));
    return table->occupied && table->keys ? 0 : -1;
}

static void pair_table_free(FastPairTable *table) {
    for (int slot = 0; slot < table->capacity; ++slot) {
        if (table->occupied[slot]) {
            free(table->keys[slot].user_id);
            free(table->keys[slot].item_id);
        }
    }
    free(table->occupied);
    free(table->keys);
}

static int pair_table_contains(const FastPairTable *table, const char *user, const char *item) {
    if (table->capacity == 0) return 0;
    uint64_t hash = fast_mix(fast_fnv1a(user) ^ (fast_fnv1a(item) * 0x9e3779b97f4a7c15ULL));
    int slot = (int)(hash % (uint64_t)table->capacity);
    for (int probe = 0; probe < table->capacity; ++probe) {
        if (!table->occupied[slot]) return 0;
        if (strcmp(table->keys[slot].user_id, user) == 0 &&
            strcmp(table->keys[slot].item_id, item) == 0) {
            return 1;
        }
        slot = (slot + 1) % table->capacity;
    }
    return 0;
}

static int pair_table_resize(FastPairTable *table) {
    int new_capacity = table_next_capacity(table->capacity);
    int *new_occupied = (int *)calloc((size_t)new_capacity, sizeof(int));
    FastPair *new_keys = (FastPair *)calloc((size_t)new_capacity, sizeof(FastPair));
    if (!new_occupied || !new_keys) {
        free(new_occupied);
        free(new_keys);
        return -1;
    }
    for (int slot = 0; slot < table->capacity; ++slot) {
        if (!table->occupied[slot]) continue;
        char *user = table->keys[slot].user_id;
        char *item = table->keys[slot].item_id;
        uint64_t hash = fast_mix(fast_fnv1a(user) ^ (fast_fnv1a(item) * 0x9e3779b97f4a7c15ULL));
        int next = (int)(hash % (uint64_t)new_capacity);
        while (new_occupied[next]) next = (next + 1) % new_capacity;
        new_occupied[next] = 1;
        new_keys[next].user_id = user;
        new_keys[next].item_id = item;
    }
    free(table->occupied);
    free(table->keys);
    table->occupied = new_occupied;
    table->keys = new_keys;
    table->capacity = new_capacity;
    return 0;
}

static int pair_table_insert(FastPairTable *table, const char *user, const char *item) {
    if ((table->count + 1) * 10 >= table->capacity * 7) {
        if (pair_table_resize(table) != 0) return -1;
    }
    uint64_t hash = fast_mix(fast_fnv1a(user) ^ (fast_fnv1a(item) * 0x9e3779b97f4a7c15ULL));
    int slot = (int)(hash % (uint64_t)table->capacity);
    while (table->occupied[slot]) {
        if (strcmp(table->keys[slot].user_id, user) == 0 &&
            strcmp(table->keys[slot].item_id, item) == 0) {
            return 0;
        }
        slot = (slot + 1) % table->capacity;
    }
    char *user_copy = strdup(user);
    char *item_copy = strdup(item);
    if (!user_copy || !item_copy) {
        free(user_copy);
        free(item_copy);
        return -1;
    }
    table->occupied[slot] = 1;
    table->keys[slot].user_id = user_copy;
    table->keys[slot].item_id = item_copy;
    table->count += 1;
    return 0;
}

static void fast_init_factors(FastPMF *engine, const char *entity_id, int side, double *factors) {
    const uint64_t user_salt = 0x9e3779b97f4a7c15ULL;
    const uint64_t item_salt = 0xd1b54a32d192ed03ULL;
    uint64_t state = fast_fnv1a(entity_id) ^ (engine->seed & UINT64_MAX) ^
        (side == 0 ? user_salt : item_salt);
    for (int k = 0; k < engine->rank; ++k) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        double unit = (double)state / ldexp(1.0, 64);
        factors[k] = engine->init_scale * (2.0 * unit - 1.0);
    }
}

static int grow_user_entities(FastPMF *engine, int required) {
    if (required <= engine->user_capacity) return 0;
    int capacity = engine->user_capacity ? engine->user_capacity : 128;
    while (capacity < required) capacity *= 2;
    FastEntity *entities = (FastEntity *)realloc(
        engine->user_entities, (size_t)capacity * sizeof(FastEntity));
    if (!entities) return -1;
    memset(entities + engine->user_capacity, 0,
           (size_t)(capacity - engine->user_capacity) * sizeof(FastEntity));
    engine->user_entities = entities;
    engine->user_capacity = capacity;
    return 0;
}

static int grow_item_entities(FastPMF *engine, int required) {
    if (required <= engine->item_capacity) return 0;
    int capacity = engine->item_capacity ? engine->item_capacity : 128;
    while (capacity < required) capacity *= 2;
    FastEntity *entities = (FastEntity *)realloc(
        engine->item_entities, (size_t)capacity * sizeof(FastEntity));
    if (!entities) return -1;
    memset(entities + engine->item_capacity, 0,
           (size_t)(capacity - engine->item_capacity) * sizeof(FastEntity));
    engine->item_entities = entities;
    engine->item_capacity = capacity;
    return 0;
}

static int fast_get_or_create_user(FastPMF *engine, const char *id) {
    uint64_t hash = fast_fnv1a(id);
    int existing = entity_table_find(&engine->users, id, hash);
    if (existing >= 0) return existing;
    int index = engine->users.count;
    if (grow_user_entities(engine, index + 1) != 0) return -1;
    FastEntity *entity = &engine->user_entities[index];
    entity->id = strdup(id);
    entity->factor = (double *)malloc((size_t)engine->rank * sizeof(double));
    if (!entity->id || !entity->factor) {
        free(entity->id);
        free(entity->factor);
        return -1;
    }
    fast_init_factors(engine, id, 0, entity->factor);
    for (int k = 0; k < engine->rank; ++k) {
        engine->user_factor_square_sum += entity->factor[k] * entity->factor[k];
    }
    if (entity_table_insert(&engine->users, entity->id, index) < 0) return -1;
    return index;
}

static int fast_get_or_create_item(FastPMF *engine, const char *id) {
    uint64_t hash = fast_fnv1a(id);
    int existing = entity_table_find(&engine->items, id, hash);
    if (existing >= 0) return existing;
    int index = engine->items.count;
    if (grow_item_entities(engine, index + 1) != 0) return -1;
    FastEntity *entity = &engine->item_entities[index];
    entity->id = strdup(id);
    entity->factor = (double *)malloc((size_t)engine->rank * sizeof(double));
    if (!entity->id || !entity->factor) {
        free(entity->id);
        free(entity->factor);
        return -1;
    }
    fast_init_factors(engine, id, 1, entity->factor);
    for (int k = 0; k < engine->rank; ++k) {
        engine->item_factor_square_sum += entity->factor[k] * entity->factor[k];
    }
    if (entity_table_insert(&engine->items, entity->id, index) < 0) return -1;
    return index;
}

static int grow_records(FastPMF *engine) {
    if (engine->record_count < engine->record_capacity) return 0;
    int capacity = engine->record_capacity ? engine->record_capacity * 2 : 1024;
    int *users = (int *)realloc(engine->record_users, (size_t)capacity * sizeof(int));
    int *items = (int *)realloc(engine->record_items, (size_t)capacity * sizeof(int));
    double *ratings = (double *)realloc(engine->record_ratings, (size_t)capacity * sizeof(double));
    if (!users || !items || !ratings) {
        free(users);
        free(items);
        free(ratings);
        return -1;
    }
    engine->record_users = users;
    engine->record_items = items;
    engine->record_ratings = ratings;
    engine->record_capacity = capacity;
    return 0;
}

PMF_FAST_EXPORT FastPMF *pmf_fast_create(int rank, double learning_rate,
                                         double factor_regularization,
                                         double bias_regularization,
                                         double init_scale, uint64_t seed) {
    if (rank <= 0 || rank > 256 || !(learning_rate > 0.0) || learning_rate >= 10.0 ||
        factor_regularization < 0.0 || bias_regularization < 0.0 ||
        init_scale <= 0.0 || !isfinite(learning_rate) || !isfinite(factor_regularization) ||
        !isfinite(bias_regularization) || !isfinite(init_scale)) {
        return NULL;
    }
    FastPMF *engine = (FastPMF *)calloc(1, sizeof(FastPMF));
    if (!engine) return NULL;
    engine->rank = rank;
    engine->learning_rate = learning_rate;
    engine->factor_regularization = factor_regularization;
    engine->bias_regularization = bias_regularization;
    engine->init_scale = init_scale;
    engine->seed = seed;
    if (entity_table_init(&engine->users, 1024) != 0 ||
        entity_table_init(&engine->items, 1024) != 0 ||
        pair_table_init(&engine->pairs, 2048) != 0) {
        pmf_fast_destroy(engine);
        return NULL;
    }
    return engine;
}

PMF_FAST_EXPORT void pmf_fast_destroy(FastPMF *engine) {
    if (!engine) return;
    for (int i = 0; i < engine->user_capacity; ++i) {
        free(engine->user_entities[i].id);
        free(engine->user_entities[i].factor);
    }
    for (int i = 0; i < engine->item_capacity; ++i) {
        free(engine->item_entities[i].id);
        free(engine->item_entities[i].factor);
    }
    free(engine->user_entities);
    free(engine->item_entities);
    entity_table_free(&engine->users);
    entity_table_free(&engine->items);
    pair_table_free(&engine->pairs);
    free(engine->record_users);
    free(engine->record_items);
    free(engine->record_ratings);
    free(engine);
}

PMF_FAST_EXPORT int pmf_fast_ingest_strings(
    FastPMF *engine,
    int count,
    const char *const *user_ids,
    const char *const *item_ids,
    const double *ratings,
    FastIngestReport *report) {
    if (engine == NULL || count < 0 || (count > 0 && (user_ids == NULL || item_ids == NULL || ratings == NULL))) {
        return -1;
    }
    long call_received = 0;
    long call_accepted = 0;
    long call_duplicates = 0;
    long call_invalid = 0;
    for (int record_index = 0; record_index < count; ++record_index) {
        engine->received += 1;
        call_received += 1;
        const char *user_id = user_ids[record_index];
        const char *item_id = item_ids[record_index];
        double rating = ratings[record_index];
        if (user_id == NULL || item_id == NULL || user_id[0] == '\0' || item_id[0] == '\0' ||
            !isfinite(rating)) {
            engine->invalid += 1;
            call_invalid += 1;
            continue;
        }
        if (pair_table_contains(&engine->pairs, user_id, item_id)) {
            engine->duplicates += 1;
            call_duplicates += 1;
            continue;
        }
        int user_index = fast_get_or_create_user(engine, user_id);
        int item_index = fast_get_or_create_item(engine, item_id);
        if (user_index < 0 || item_index < 0) return -2;
        if (pair_table_insert(&engine->pairs, user_id, item_id) != 0) return -3;

        engine->global_mean += (rating - engine->global_mean) / (double)(engine->sequence + 1);
        FastEntity *user = &engine->user_entities[user_index];
        FastEntity *item = &engine->item_entities[item_index];
        double score_before = engine->global_mean + user->bias + item->bias;
        for (int k = 0; k < engine->rank; ++k) {
            score_before += user->factor[k] * item->factor[k];
        }
        double residual = rating - score_before;
        double user_norm_before = 0.0;
        double item_norm_before = 0.0;
        double user_norm_after = 0.0;
        double item_norm_after = 0.0;
        for (int k = 0; k < engine->rank; ++k) {
            double user_value = user->factor[k];
            double item_value = item->factor[k];
            user_norm_before += user_value * user_value;
            item_norm_before += item_value * item_value;
            double next_user = user_value + engine->learning_rate *
                (residual * item_value - engine->factor_regularization * user_value);
            double next_item = item_value + engine->learning_rate *
                (residual * user_value - engine->factor_regularization * item_value);
            user->factor[k] = next_user;
            item->factor[k] = next_item;
            user_norm_after += next_user * next_user;
            item_norm_after += next_item * next_item;
        }
        double user_bias_before = user->bias;
        double item_bias_before = item->bias;
        user->bias = user_bias_before + engine->learning_rate *
            (residual - engine->bias_regularization * user_bias_before);
        item->bias = item_bias_before + engine->learning_rate *
            (residual - engine->bias_regularization * item_bias_before);
        user->version += 1;
        item->version += 1;
        user->update_count += 1;
        item->update_count += 1;
        engine->user_factor_square_sum += user_norm_after - user_norm_before;
        engine->item_factor_square_sum += item_norm_after - item_norm_before;
        engine->user_bias_square_sum += user->bias * user->bias - user_bias_before * user_bias_before;
        engine->item_bias_square_sum += item->bias * item->bias - item_bias_before * item_bias_before;
        engine->sequence += 1;
        engine->accepted += 1;
        call_accepted += 1;

        if (grow_records(engine) != 0) return -4;
        engine->record_users[engine->record_count] = user_index;
        engine->record_items[engine->record_count] = item_index;
        engine->record_ratings[engine->record_count] = rating;
        engine->record_count += 1;
    }
    if (report != NULL) {
        report->received = call_received;
        report->accepted = call_accepted;
        report->duplicates = call_duplicates;
        report->invalid = call_invalid;
        report->sequence = engine->sequence;
        report->user_count = engine->users.count;
        report->item_count = engine->items.count;
        report->unique_pairs = engine->pairs.count;
        report->global_mean = engine->global_mean;
    }
    return 0;
}

PMF_FAST_EXPORT int pmf_fast_user_count(const FastPMF *engine) {
    return engine == NULL ? -1 : engine->users.count;
}

PMF_FAST_EXPORT int pmf_fast_item_count(const FastPMF *engine) {
    return engine == NULL ? -1 : engine->items.count;
}

PMF_FAST_EXPORT const char *pmf_fast_user_id(const FastPMF *engine, int index) {
    if (engine == NULL || index < 0 || index >= engine->users.count) return NULL;
    return engine->user_entities[index].id;
}

PMF_FAST_EXPORT const char *pmf_fast_item_id(const FastPMF *engine, int index) {
    if (engine == NULL || index < 0 || index >= engine->items.count) return NULL;
    return engine->item_entities[index].id;
}

PMF_FAST_EXPORT int pmf_fast_get_user_state(const FastPMF *engine, int index, double *factors,
                                            double *bias, long *version, long *update_count) {
    if (engine == NULL || index < 0 || index >= engine->users.count) return -1;
    const FastEntity *entity = &engine->user_entities[index];
    if (factors != NULL) memcpy(factors, entity->factor, (size_t)engine->rank * sizeof(double));
    if (bias != NULL) *bias = entity->bias;
    if (version != NULL) *version = entity->version;
    if (update_count != NULL) *update_count = entity->update_count;
    return 0;
}

PMF_FAST_EXPORT int pmf_fast_get_item_state(const FastPMF *engine, int index, double *factors,
                                            double *bias, long *version, long *update_count) {
    if (engine == NULL || index < 0 || index >= engine->items.count) return -1;
    const FastEntity *entity = &engine->item_entities[index];
    if (factors != NULL) memcpy(factors, entity->factor, (size_t)engine->rank * sizeof(double));
    if (bias != NULL) *bias = entity->bias;
    if (version != NULL) *version = entity->version;
    if (update_count != NULL) *update_count = entity->update_count;
    return 0;
}

PMF_FAST_EXPORT int pmf_fast_objective(const FastPMF *engine, double *data_loss,
                                       double *factor_regularizer, double *bias_regularizer,
                                       double *total_objective) {
    if (engine == NULL) return -1;
    double loss = 0.0;
    for (int record = 0; record < engine->record_count; ++record) {
        const FastEntity *user = &engine->user_entities[engine->record_users[record]];
        const FastEntity *item = &engine->item_entities[engine->record_items[record]];
        double score = engine->global_mean + user->bias + item->bias;
        for (int k = 0; k < engine->rank; ++k) score += user->factor[k] * item->factor[k];
        double error = engine->record_ratings[record] - score;
        loss += 0.5 * error * error;
    }
    double factor_reg = 0.5 * engine->factor_regularization *
        (engine->user_factor_square_sum + engine->item_factor_square_sum);
    double bias_reg = 0.5 * engine->bias_regularization *
        (engine->user_bias_square_sum + engine->item_bias_square_sum);
    if (data_loss != NULL) *data_loss = loss;
    if (factor_regularizer != NULL) *factor_regularizer = factor_reg;
    if (bias_regularizer != NULL) *bias_regularizer = bias_reg;
    if (total_objective != NULL) *total_objective = loss + factor_reg + bias_reg;
    return 0;
}
