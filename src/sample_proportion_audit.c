#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* Small arena                                                               */
/* ------------------------------------------------------------------------- */

typedef struct ArenaBlock ArenaBlock;
struct ArenaBlock {
    ArenaBlock *next;
    size_t size;
    size_t used;
    char data[];
};

typedef struct {
    ArenaBlock *first;
    ArenaBlock *current;
    size_t block_size;
} Arena;

static void arena_init(Arena *arena, size_t block_size) {
    memset(arena, 0, sizeof(*arena));
    arena->block_size = block_size >= 4096 ? block_size : 4096;
}

static void arena_reset(Arena *arena) {
    for (ArenaBlock *block = arena->first; block != NULL; block = block->next) {
        block->used = 0;
    }
    arena->current = arena->first;
}

static void *arena_alloc(Arena *arena, size_t size) {
    size_t alignment = 16;
    size_t needed = (size + alignment - 1) & ~(alignment - 1);
    ArenaBlock *block = arena->current;
    if (block == NULL || block->used + needed > block->size) {
        size_t capacity = arena->block_size;
        if (capacity < needed + sizeof(ArenaBlock)) {
            capacity = needed + sizeof(ArenaBlock) + 1024;
        }
        block = calloc(1, sizeof(ArenaBlock) + capacity);
        if (block == NULL) {
            fprintf(stderr, "sample-proportion-audit: out of memory\n");
            exit(2);
        }
        block->size = capacity;
        block->next = NULL;
        if (arena->first == NULL) {
            arena->first = block;
        } else {
            ArenaBlock *tail = arena->first;
            while (tail->next != NULL) tail = tail->next;
            tail->next = block;
        }
        arena->current = block;
    }
    size_t offset = (block->used + alignment - 1) & ~(alignment - 1);
    void *result = block->data + offset;
    block->used = offset + needed;
    return result;
}

static char *arena_strndup(Arena *arena, const char *text, size_t length) {
    char *copy = arena_alloc(arena, length + 1);
    if (length != 0 && text != NULL) memcpy(copy, text, length);
    copy[length] = '\0';
    return copy;
}

static void arena_free(Arena *arena) {
    ArenaBlock *block = arena->first;
    while (block != NULL) {
        ArenaBlock *next = block->next;
        free(block);
        block = next;
    }
    memset(arena, 0, sizeof(*arena));
}

/* ------------------------------------------------------------------------- */
/* Minimal JSON parser                                                       */
/* ------------------------------------------------------------------------- */

typedef enum {
    JSON_NULL,
    JSON_BOOL,
    JSON_NUMBER,
    JSON_STRING,
    JSON_ARRAY,
    JSON_OBJECT
} JsonType;

typedef struct JsonValue JsonValue;
typedef struct {
    char *key;
    JsonValue *value;
} JsonMember;

struct JsonValue {
    JsonType type;
    union {
        int boolean;
        double number;
        char *string;
        struct {
            JsonValue **items;
            size_t count;
        } array;
        struct {
            JsonMember *members;
            size_t count;
        } object;
    } value;
    char *number_text;
};

typedef struct {
    const char *begin;
    const char *p;
    const char *end;
    Arena *arena;
    char error[256];
} JsonParser;

static void json_error(JsonParser *parser, const char *message) {
    if (parser->error[0] == '\0') {
        snprintf(parser->error, sizeof(parser->error), "%s", message);
    }
}

static void json_skip_ws(JsonParser *parser) {
    while (parser->p < parser->end) {
        char c = *parser->p;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            parser->p++;
        } else {
            break;
        }
    }
}

static int hex_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void append_utf8(char *output, size_t *length, uint32_t codepoint) {
    if (codepoint < 0x80) {
        output[(*length)++] = (char)codepoint;
    } else if (codepoint < 0x800) {
        output[(*length)++] = (char)(0xC0 | (codepoint >> 6));
        output[(*length)++] = (char)(0x80 | (codepoint & 0x3F));
    } else if (codepoint < 0x10000) {
        output[(*length)++] = (char)(0xE0 | (codepoint >> 12));
        output[(*length)++] = (char)(0x80 | ((codepoint >> 6) & 0x3F));
        output[(*length)++] = (char)(0x80 | (codepoint & 0x3F));
    } else {
        output[(*length)++] = (char)(0xF0 | (codepoint >> 18));
        output[(*length)++] = (char)(0x80 | ((codepoint >> 12) & 0x3F));
        output[(*length)++] = (char)(0x80 | ((codepoint >> 6) & 0x3F));
        output[(*length)++] = (char)(0x80 | (codepoint & 0x3F));
    }
}

static char *json_parse_string(JsonParser *parser) {
    if (parser->p >= parser->end || *parser->p != '"') {
        json_error(parser, "expected JSON string");
        return NULL;
    }
    const char *raw_start = parser->p + 1;
    const char *scan = raw_start;
    size_t raw_length = 0;
    while (scan < parser->end) {
        char c = *scan++;
        if (c == '"') break;
        if (c == '\\' && scan < parser->end) scan++;
        raw_length++;
    }
    if (scan >= parser->end) {
        json_error(parser, "unterminated JSON string");
        return NULL;
    }

    char *decoded = arena_alloc(parser->arena, raw_length + 1);
    size_t length = 0;
    const char *p = raw_start;
    while (p < scan - 1) {
        char c = *p++;
        if (c != '\\') {
            decoded[length++] = c;
            continue;
        }
        if (p >= parser->end) break;
        char escape = *p++;
        switch (escape) {
            case '"': decoded[length++] = '"'; break;
            case '\\': decoded[length++] = '\\'; break;
            case '/': decoded[length++] = '/'; break;
            case 'b': decoded[length++] = '\b'; break;
            case 'f': decoded[length++] = '\f'; break;
            case 'n': decoded[length++] = '\n'; break;
            case 'r': decoded[length++] = '\r'; break;
            case 't': decoded[length++] = '\t'; break;
            case 'u': {
                if (p + 4 > parser->end) {
                    json_error(parser, "invalid unicode escape");
                    return NULL;
                }
                uint32_t codepoint = 0;
                for (int i = 0; i < 4; i++) {
                    int digit = hex_value(*p++);
                    if (digit < 0) {
                        json_error(parser, "invalid unicode hex digit");
                        return NULL;
                    }
                    codepoint = (codepoint << 4) | (uint32_t)digit;
                }
                if (codepoint >= 0xD800 && codepoint <= 0xDBFF && p + 6 <= parser->end &&
                    p[0] == '\\' && p[1] == 'u') {
                    const char *low = p + 2;
                    uint32_t low_codepoint = 0;
                    int valid = 1;
                    for (int i = 0; i < 4; i++) {
                        int digit = hex_value(low[i]);
                        if (digit < 0) valid = 0;
                        low_codepoint = (low_codepoint << 4) | (uint32_t)digit;
                    }
                    if (valid && low_codepoint >= 0xDC00 && low_codepoint <= 0xDFFF) {
                        codepoint = 0x10000 + ((codepoint - 0xD800) << 10) +
                                    (low_codepoint - 0xDC00);
                        p += 6;
                    }
                }
                append_utf8(decoded, &length, codepoint);
                break;
            }
            default:
                json_error(parser, "unsupported JSON escape");
                return NULL;
        }
    }
    decoded[length] = '\0';
    parser->p = scan;
    return decoded;
}

static JsonValue *json_parse_value(JsonParser *parser);

static JsonValue *json_new_value(JsonParser *parser, JsonType type) {
    JsonValue *value = arena_alloc(parser->arena, sizeof(JsonValue));
    memset(value, 0, sizeof(*value));
    value->type = type;
    return value;
}

static JsonValue *json_parse_array(JsonParser *parser) {
    JsonValue *array = json_new_value(parser, JSON_ARRAY);
    if (parser->p >= parser->end || *parser->p != '[') {
        json_error(parser, "expected JSON array");
        return NULL;
    }
    parser->p++;
    size_t capacity = 8;
    array->value.array.items = arena_alloc(parser->arena, capacity * sizeof(JsonValue *));
    json_skip_ws(parser);
    if (parser->p < parser->end && *parser->p == ']') {
        parser->p++;
        return array;
    }
    for (;;) {
        JsonValue *item = json_parse_value(parser);
        if (item == NULL) return NULL;
        if (array->value.array.count == capacity) {
            capacity *= 2;
            JsonValue **grown = arena_alloc(parser->arena, capacity * sizeof(JsonValue *));
            memcpy(grown, array->value.array.items,
                   array->value.array.count * sizeof(JsonValue *));
            array->value.array.items = grown;
        }
        array->value.array.items[array->value.array.count++] = item;
        json_skip_ws(parser);
        if (parser->p >= parser->end) {
            json_error(parser, "unterminated JSON array");
            return NULL;
        }
        if (*parser->p == ',') {
            parser->p++;
            json_skip_ws(parser);
        } else if (*parser->p == ']') {
            parser->p++;
            return array;
        } else {
            json_error(parser, "expected comma or ] in JSON array");
            return NULL;
        }
    }
}

static JsonValue *json_parse_object(JsonParser *parser) {
    JsonValue *object = json_new_value(parser, JSON_OBJECT);
    if (parser->p >= parser->end || *parser->p != '{') {
        json_error(parser, "expected JSON object");
        return NULL;
    }
    parser->p++;
    size_t capacity = 8;
    object->value.object.members = arena_alloc(parser->arena, capacity * sizeof(JsonMember));
    json_skip_ws(parser);
    if (parser->p < parser->end && *parser->p == '}') {
        parser->p++;
        return object;
    }
    for (;;) {
        json_skip_ws(parser);
        char *key = json_parse_string(parser);
        if (key == NULL) return NULL;
        json_skip_ws(parser);
        if (parser->p >= parser->end || *parser->p != ':') {
            json_error(parser, "expected ':' after JSON object key");
            return NULL;
        }
        parser->p++;
        json_skip_ws(parser);
        JsonValue *value = json_parse_value(parser);
        if (value == NULL) return NULL;
        if (object->value.object.count == capacity) {
            capacity *= 2;
            JsonMember *grown = arena_alloc(parser->arena, capacity * sizeof(JsonMember));
            memcpy(grown, object->value.object.members,
                   object->value.object.count * sizeof(JsonMember));
            object->value.object.members = grown;
        }
        JsonMember *member = &object->value.object.members[object->value.object.count++];
        member->key = key;
        member->value = value;
        json_skip_ws(parser);
        if (parser->p >= parser->end) {
            json_error(parser, "unterminated JSON object");
            return NULL;
        }
        if (*parser->p == ',') {
            parser->p++;
        } else if (*parser->p == '}') {
            parser->p++;
            return object;
        } else {
            json_error(parser, "expected comma or } in JSON object");
            return NULL;
        }
    }
}

static JsonValue *json_parse_value(JsonParser *parser) {
    json_skip_ws(parser);
    if (parser->p >= parser->end) {
        json_error(parser, "unexpected end of JSON");
        return NULL;
    }
    char c = *parser->p;
    if (c == '{') return json_parse_object(parser);
    if (c == '[') return json_parse_array(parser);
    if (c == '"') {
        JsonValue *value = json_new_value(parser, JSON_STRING);
        value->value.string = json_parse_string(parser);
        return value->value.string == NULL ? NULL : value;
    }
    if (c == 't' || c == 'f') {
        int expected_true = c == 't';
        const char *literal = expected_true ? "true" : "false";
        size_t length = expected_true ? 4 : 5;
        if (parser->end - parser->p < (ptrdiff_t)length ||
            memcmp(parser->p, literal, length) != 0) {
            json_error(parser, "invalid JSON boolean");
            return NULL;
        }
        parser->p += length;
        JsonValue *value = json_new_value(parser, JSON_BOOL);
        value->value.boolean = expected_true;
        return value;
    }
    if (c == 'n') {
        if (parser->end - parser->p < 4 || memcmp(parser->p, "null", 4) != 0) {
            json_error(parser, "invalid JSON null");
            return NULL;
        }
        parser->p += 4;
        return json_new_value(parser, JSON_NULL);
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        const char *start = parser->p;
        while (parser->p < parser->end) {
            char d = *parser->p;
            if ((d >= '0' && d <= '9') || d == '-' || d == '+' || d == '.' ||
                d == 'e' || d == 'E') {
                parser->p++;
            } else {
                break;
            }
        }
        size_t length = (size_t)(parser->p - start);
        char *text = arena_strndup(parser->arena, start, length);
        char *end_number = NULL;
        double number = strtod(text, &end_number);
        if (end_number != text + length) {
            json_error(parser, "invalid JSON number");
            return NULL;
        }
        JsonValue *value = json_new_value(parser, JSON_NUMBER);
        value->value.number = number;
        value->number_text = text;
        return value;
    }
    json_error(parser, "invalid JSON value");
    return NULL;
}

static int json_parse_document(const char *text, size_t length, Arena *arena,
                             JsonValue **root, char *error, size_t error_size) {
    JsonParser parser;
    memset(&parser, 0, sizeof(parser));
    parser.begin = text;
    parser.p = text;
    parser.end = text + length;
    parser.arena = arena;
    JsonValue *value = json_parse_value(&parser);
    if (value == NULL) {
        if (error != NULL && error_size > 0) snprintf(error, error_size, "%s", parser.error);
        return 0;
    }
    json_skip_ws(&parser);
    if (parser.p != parser.end) {
        if (error != NULL && error_size > 0) {
            snprintf(error, error_size, "trailing content after JSON document");
        }
        return 0;
    }
    *root = value;
    return 1;
}

static JsonValue *json_object_get(JsonValue *object, const char *key) {
    if (object == NULL || object->type != JSON_OBJECT || key == NULL) return NULL;
    for (size_t i = 0; i < object->value.object.count; i++) {
        JsonMember *member = &object->value.object.members[i];
        if (strcmp(member->key, key) == 0) return member->value;
    }
    return NULL;
}

static const char *json_string_field(JsonValue *object, const char *const *keys,
                                    size_t key_count) {
    for (size_t i = 0; i < key_count; i++) {
        JsonValue *value = json_object_get(object, keys[i]);
        if (value != NULL && value->type == JSON_STRING) return value->value.string;
    }
    return NULL;
}

static int json_integer_field(JsonValue *object, const char *const *keys,
                             size_t key_count, int64_t *result, int *present) {
    *present = 0;
    for (size_t i = 0; i < key_count; i++) {
        JsonValue *value = json_object_get(object, keys[i]);
        if (value == NULL || value->type != JSON_NUMBER) continue;
        if (value->number_text != NULL) {
            char *end = NULL;
            long long parsed = strtoll(value->number_text, &end, 10);
            if (end == value->number_text + strlen(value->number_text)) {
                *result = (int64_t)parsed;
                *present = 1;
                return 1;
            }
        }
        *result = (int64_t)value->value.number;
        *present = 1;
        return 1;
    }
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Hash tables                                                               */
/* ------------------------------------------------------------------------- */

static uint64_t hash_bytes(const void *data, size_t length) {
    const unsigned char *bytes = data;
    uint64_t hash = 1469598103934665603ULL;
    for (size_t i = 0; i < length; i++) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

typedef struct {
    int used;
    uint64_t hash;
    char *key;
    size_t key_length;
    uint32_t value;
} IndexSlot;

typedef struct {
    IndexSlot *slots;
    size_t capacity;
    size_t count;
} IndexMap;

static void index_map_init(IndexMap *map) {
    memset(map, 0, sizeof(*map));
    map->capacity = 16;
    map->slots = calloc(map->capacity, sizeof(IndexSlot));
    if (map->slots == NULL) {
        fprintf(stderr, "sample-proportion-audit: out of memory\n");
        exit(2);
    }
}

static int index_keys_equal(const IndexSlot *slot, const char *key, size_t length) {
    return slot->key_length == length && memcmp(slot->key, key, length) == 0;
}

static uint32_t *index_map_find_slot(IndexMap *map, const char *key, size_t length) {
    uint64_t hash = hash_bytes(key, length);
    size_t mask = map->capacity - 1;
    size_t position = hash & mask;
    for (size_t probes = 0; probes < map->capacity; probes++) {
        IndexSlot *slot = &map->slots[position];
        if (!slot->used) return NULL;
        if (slot->hash == hash && index_keys_equal(slot, key, length)) {
            return &slot->value;
        }
        position = (position + 1) & mask;
    }
    return NULL;
}

static uint32_t index_map_insert(IndexMap *map, const char *key, size_t length,
                                uint32_t value);

static void index_map_resize(IndexMap *map, size_t new_capacity) {
    IndexSlot *old_slots = map->slots;
    size_t old_capacity = map->capacity;
    IndexSlot *new_slots = calloc(new_capacity, sizeof(IndexSlot));
    if (new_slots == NULL) {
        fprintf(stderr, "sample-proportion-audit: out of memory\n");
        exit(2);
    }
    map->slots = new_slots;
    map->capacity = new_capacity;
    map->count = 0;
    for (size_t i = 0; i < old_capacity; i++) {
        if (!old_slots[i].used) continue;
        IndexSlot *slot = &old_slots[i];
        uint32_t value = slot->value;
        index_map_insert(map, slot->key, slot->key_length, value);
    }
    free(old_slots);
}

static uint32_t index_map_insert(IndexMap *map, const char *key, size_t length,
                                uint32_t value) {
    uint32_t *existing = index_map_find_slot(map, key, length);
    if (existing != NULL) return *existing;
    if ((map->count + 1) * 10 >= map->capacity * 7) {
        index_map_resize(map, map->capacity * 2);
    }
    uint64_t hash = hash_bytes(key, length);
    size_t mask = map->capacity - 1;
    size_t position = hash & mask;
    while (map->slots[position].used) position = (position + 1) & mask;
    IndexSlot *slot = &map->slots[position];
    slot->used = 1;
    slot->hash = hash;
    slot->key = (char *)key;
    slot->key_length = length;
    slot->value = value;
    map->count++;
    return value;
}

typedef struct {
    uint32_t first_group_index;
    uint32_t first_batch_index;
    uint64_t occurrence;
    uint64_t first_record_index;
    uint64_t first_line_number;
} UserState;

typedef struct {
    int used;
    uint64_t hash;
    char *key;
    size_t key_length;
    UserState state;
} UserSlot;

typedef struct {
    UserSlot *slots;
    size_t capacity;
    size_t count;
} UserMap;

static void user_map_init(UserMap *map) {
    memset(map, 0, sizeof(*map));
    map->capacity = 1 << 16;
    map->slots = calloc(map->capacity, sizeof(UserSlot));
    if (map->slots == NULL) {
        fprintf(stderr, "sample-proportion-audit: out of memory\n");
        exit(2);
    }
}

static void user_map_resize(UserMap *map, size_t new_capacity) {
    UserSlot *old_slots = map->slots;
    size_t old_capacity = map->capacity;
    UserSlot *new_slots = calloc(new_capacity, sizeof(UserSlot));
    if (new_slots == NULL) {
        fprintf(stderr, "sample-proportion-audit: out of memory\n");
        exit(2);
    }
    map->slots = new_slots;
    map->capacity = new_capacity;
    map->count = 0;
    for (size_t i = 0; i < old_capacity; i++) {
        if (!old_slots[i].used) continue;
        UserSlot *old_slot = &old_slots[i];
        size_t mask = new_capacity - 1;
        size_t position = old_slot->hash & mask;
        while (map->slots[position].used) position = (position + 1) & mask;
        map->slots[position] = *old_slot;
        map->count++;
    }
    free(old_slots);
}

static UserSlot *user_map_lookup(UserMap *map, const char *key, size_t length,
                                int create, Arena *arena) {
    uint64_t hash = hash_bytes(key, length);
    size_t mask = map->capacity - 1;
    size_t position = hash & mask;
    for (size_t probes = 0; probes < map->capacity; probes++) {
        UserSlot *slot = &map->slots[position];
        if (!slot->used) {
            if (!create) return NULL;
            if ((map->count + 1) * 10 >= map->capacity * 7) {
                user_map_resize(map, map->capacity * 2);
                mask = map->capacity - 1;
                position = hash & mask;
                while (map->slots[position].used) position = (position + 1) & mask;
                slot = &map->slots[position];
            }
            slot->used = 1;
            slot->hash = hash;
            slot->key = arena_strndup(arena, key, length);
            slot->key_length = length;
            memset(&slot->state, 0, sizeof(slot->state));
            slot->state.first_group_index = UINT32_MAX;
            slot->state.first_batch_index = UINT32_MAX;
            map->count++;
            return slot;
        }
        if (slot->hash == hash && slot->key_length == length &&
            memcmp(slot->key, key, length) == 0) {
            return slot;
        }
        position = (position + 1) & mask;
    }
    return NULL;
}

/* ------------------------------------------------------------------------- */
/* Domain model                                                              */
/* ------------------------------------------------------------------------- */

typedef enum {
    ANOM_DUPLICATE = 0,
    ANOM_CONFLICT = 1,
    ANOM_UNKNOWN_GROUP = 2,
    ANOM_MISSING_GROUP = 3,
    ANOM_MISSING_USER = 4
} AnomalyCode;

typedef enum {
    GROUP_KNOWN = 0,
    GROUP_UNKNOWN = 1,
    GROUP_MISSING = 2
} GroupStatus;

typedef enum {
    BATCH_ACCEPTED = 0,
    BATCH_ANOMALIES = 1,
    BATCH_CONFLICTS = 2
} BatchStatus;

typedef enum {
    ARRIVAL_UNSEQUENCED = 0,
    ARRIVAL_IN_ORDER = 1,
    ARRIVAL_LATE = 2
} ArrivalState;

typedef struct {
    int code;
    uint32_t batch_index;
    uint64_t record_index;
    uint64_t line_number;
    uint64_t occurrence;
    const char *user_id;
    const char *group_id;
    const char *raw_group;
    int known_identity;
    int has_existing;
    uint32_t existing_batch_index;
    uint64_t existing_record_index;
    uint64_t existing_line_number;
    const char *existing_group_id;
} Anomaly;

typedef struct {
    JsonValue *json;
    uint64_t record_index;
    uint64_t line_number;
} BatchRecord;

typedef struct {
    char *id;
    size_t length;
    int known;
    int observed;
    GroupStatus status;
    uint64_t count;
    uint64_t unknown_user_count;
    uint64_t duplicate_record_count;
    uint64_t conflicting_duplicate_count;
    Anomaly first_anomaly;
    int has_first_anomaly;
} Group;

typedef struct {
    char *id;
    size_t length;
    int has_sequence;
    int64_t sequence;
    uint64_t arrival_rank;
    uint64_t canonical_rank;
    uint64_t record_count;
    uint64_t accepted_user_count;
    uint64_t duplicate_record_count;
    uint64_t same_group_duplicate_count;
    uint64_t conflicting_duplicate_count;
    uint64_t unknown_group_record_count;
    uint64_t missing_group_record_count;
    uint64_t missing_user_record_count;
    uint64_t anomaly_count;
    BatchStatus status;
    ArrivalState arrival_state;
    int redelivery;
    Anomaly first_anomaly;
    int has_first_anomaly;
    BatchRecord *records;
    size_t record_count_json;
} Batch;

typedef struct {
    char *group;
    size_t group_length;
    int64_t numerator;
    int64_t denominator;
} ExpectedSpec;

typedef struct {
    Arena arena;
    IndexMap group_map;
    IndexMap batch_map;
    UserMap user_map;
    Group *groups;
    size_t group_count;
    size_t group_capacity;
    Batch *batches;
    size_t batch_count;
    size_t batch_capacity;
    char **known_ids;
    size_t known_count;
    size_t known_capacity;
    ExpectedSpec *expected;
    size_t expected_count;
    size_t expected_capacity;
    uint64_t input_record_count;
    uint64_t parsed_record_count;
    uint64_t parse_error_count;
    uint64_t unidentified_user_record_count;
    uint64_t unique_user_count;
    uint64_t duplicate_record_count;
    uint64_t conflict_record_count;
    uint64_t distinct_observed_group_count;
    uint64_t anomaly_counts[5];
    Anomaly global_first;
    int has_global_first;
    char first_parse_error[512];
} Auditor;

static void auditor_init(Auditor *auditor) {
    memset(auditor, 0, sizeof(*auditor));
    arena_init(&auditor->arena, 1 << 20);
    index_map_init(&auditor->group_map);
    index_map_init(&auditor->batch_map);
    user_map_init(&auditor->user_map);
}

static uint32_t auditor_add_known_group(Auditor *auditor, const char *id, size_t length) {
    uint32_t *existing = index_map_find_slot(&auditor->group_map, id, length);
    if (existing != NULL) {
        auditor->groups[*existing].known = 1;
        if (length == 0) auditor->groups[*existing].status = GROUP_KNOWN;
        return *existing;
    }
    if (auditor->group_count == auditor->group_capacity) {
        auditor->group_capacity = auditor->group_capacity == 0 ? 16 :
                                  auditor->group_capacity * 2;
        auditor->groups = realloc(auditor->groups,
                                  auditor->group_capacity * sizeof(Group));
        if (auditor->groups == NULL) {
            fprintf(stderr, "sample-proportion-audit: out of memory\n");
            exit(2);
        }
    }
    Group *group = &auditor->groups[auditor->group_count];
    memset(group, 0, sizeof(*group));
    group->id = arena_strndup(&auditor->arena, id, length);
    group->length = length;
    group->known = 1;
    group->status = GROUP_KNOWN;
    uint32_t index = (uint32_t)auditor->group_count++;
    index_map_insert(&auditor->group_map, group->id, length, index);
    if (auditor->known_count == auditor->known_capacity) {
        auditor->known_capacity = auditor->known_capacity == 0 ? 16 :
                                 auditor->known_capacity * 2;
        auditor->known_ids = realloc(auditor->known_ids,
                                     auditor->known_capacity * sizeof(char *));
    }
    auditor->known_ids[auditor->known_count++] = group->id;
    return index;
}

static uint32_t auditor_ensure_group(Auditor *auditor, const char *id, size_t length) {
    uint32_t *existing = index_map_find_slot(&auditor->group_map, id, length);
    if (existing != NULL) return *existing;
    if (auditor->group_count == auditor->group_capacity) {
        auditor->group_capacity = auditor->group_capacity == 0 ? 16 :
                                  auditor->group_capacity * 2;
        auditor->groups = realloc(auditor->groups,
                                  auditor->group_capacity * sizeof(Group));
    }
    Group *group = &auditor->groups[auditor->group_count];
    memset(group, 0, sizeof(*group));
    group->id = arena_strndup(&auditor->arena, id, length);
    group->length = length;
    group->known = 0;
    group->status = length == 0 ? GROUP_MISSING : GROUP_UNKNOWN;
    uint32_t index = (uint32_t)auditor->group_count++;
    index_map_insert(&auditor->group_map, group->id, length, index);
    return index;
}

static uint32_t auditor_ensure_batch(Auditor *auditor, const char *id, size_t length,
                                    uint64_t arrival_rank) {
    uint32_t *existing = index_map_find_slot(&auditor->batch_map, id, length);
    if (existing != NULL) return *existing;
    if (auditor->batch_count == auditor->batch_capacity) {
        auditor->batch_capacity = auditor->batch_capacity == 0 ? 16 :
                                   auditor->batch_capacity * 2;
        auditor->batches = realloc(auditor->batches,
                                   auditor->batch_capacity * sizeof(Batch));
    }
    Batch *batch = &auditor->batches[auditor->batch_count];
    memset(batch, 0, sizeof(*batch));
    batch->id = arena_strndup(&auditor->arena, id, length);
    batch->length = length;
    batch->arrival_rank = arrival_rank;
    batch->canonical_rank = auditor->batch_count;
    batch->status = BATCH_ACCEPTED;
    batch->arrival_state = ARRIVAL_UNSEQUENCED;
    uint32_t index = (uint32_t)auditor->batch_count++;
    index_map_insert(&auditor->batch_map, batch->id, length, index);
    return index;
}

static void batch_append_record(Batch *batch, JsonValue *json,
                               uint64_t record_index, uint64_t line_number) {
    BatchRecord *grown = realloc(batch->records,
                                  (batch->record_count_json + 1) * sizeof(BatchRecord));
    if (grown == NULL) {
        fprintf(stderr, "sample-proportion-audit: out of memory\n");
        exit(2);
    }
    batch->records = grown;
    BatchRecord *record = &batch->records[batch->record_count_json++];
    record->json = json;
    record->record_index = record_index;
    record->line_number = line_number;
}

static ExpectedSpec *auditor_find_expected(Auditor *auditor, const char *group,
                                          size_t length) {
    for (size_t i = 0; i < auditor->expected_count; i++) {
        if (auditor->expected[i].group_length == length &&
            memcmp(auditor->expected[i].group, group, length) == 0) {
            return &auditor->expected[i];
        }
    }
    return NULL;
}

static void auditor_add_expected(Auditor *auditor, const char *group, size_t group_length,
                                int64_t numerator, int64_t denominator) {
    if (auditor_find_expected(auditor, group, group_length) == NULL) {
        if (auditor->expected_count == auditor->expected_capacity) {
            auditor->expected_capacity = auditor->expected_capacity == 0 ? 8 :
                                          auditor->expected_capacity * 2;
            auditor->expected = realloc(auditor->expected,
                                         auditor->expected_capacity * sizeof(ExpectedSpec));
        }
        ExpectedSpec *spec = &auditor->expected[auditor->expected_count++];
        spec->group = arena_strndup(&auditor->arena, group, group_length);
        spec->group_length = group_length;
        spec->numerator = numerator;
        spec->denominator = denominator;
    }
    uint32_t *known = index_map_find_slot(&auditor->group_map, group, group_length);
    if (known == NULL) auditor_add_known_group(auditor, group, group_length);
}

static int parse_rational_text(const char *text, size_t length,
                               int64_t *numerator, int64_t *denominator) {
    char *copy = malloc(length + 1);
    if (copy == NULL) return 0;
    memcpy(copy, text, length);
    copy[length] = '\0';
    char *slash = strchr(copy, '/');
    int ok = 1;
    if (slash != NULL) {
        *slash = '\0';
        char *end1 = NULL;
        char *end2 = NULL;
        long long n = strtoll(copy, &end1, 10);
        long long d = strtoll(slash + 1, &end2, 10);
        if (end1 == copy || *end1 != '\0' || end2 == slash + 1 || *end2 != '\0' || d == 0) {
            ok = 0;
        } else {
            *numerator = (int64_t)n;
            *denominator = (int64_t)d;
        }
    } else {
        char *percent = strchr(copy, '%');
        if (percent != NULL) *percent = '\0';
        char *dot = strchr(copy, '.');
        if (dot == NULL) {
            char *end = NULL;
            long long value = strtoll(copy, &end, 10);
            if (end != copy + strlen(copy)) ok = 0;
            *numerator = (int64_t)(percent != NULL ? value * 100 : value);
            *denominator = percent != NULL ? 100 : 1;
        } else {
            size_t fractional_digits = strlen(dot + 1);
            uint64_t scale = 1;
            for (size_t i = 0; i < fractional_digits; i++) scale *= 10;
            char *integer_part = copy;
            *dot = '\0';
            char *end_integer = NULL;
            long long whole = integer_part[0] == '\0' ? 0 :
                              strtoll(integer_part, &end_integer, 10);
            char *end_fraction = NULL;
            unsigned long fraction = strtoul(dot + 1, &end_fraction, 10);
            if (end_fraction != dot + 1 + fractional_digits || fractional_digits > 18) {
                ok = 0;
            } else {
                uint64_t value = (uint64_t)llabs(whole) * scale + fraction;
                if (whole < 0) value = 0 - value;
                *numerator = (int64_t)value;
                *denominator = (int64_t)scale;
            }
        }
    }
    free(copy);
    if (ok) {
        int64_t a = *numerator < 0 ? -*numerator : *numerator;
        int64_t b = *denominator < 0 ? -*denominator : *denominator;
        int64_t g = 0;
        while (b != 0) { int64_t r = a % b; a = b; b = r; }
        g = a;
        if (g > 0) {
            *numerator /= g;
            *denominator /= g;
        }
        if (*denominator < 0) {
            *numerator = -*numerator;
            *denominator = -*denominator;
        }
    }
    return ok;
}

/* ------------------------------------------------------------------------- */
/* Record processing                                                         */
/* ------------------------------------------------------------------------- */

static int anomaly_severity(int code) {
    switch (code) {
        case ANOM_DUPLICATE: return 0;
        case ANOM_CONFLICT: return 2;
        default: return 1;
    }
}

static int anomaly_order_less(Auditor *auditor, const Anomaly *left,
                              const Anomaly *right) {
    Batch *left_batch = &auditor->batches[left->batch_index];
    Batch *right_batch = &auditor->batches[right->batch_index];
    if (left_batch->has_sequence != right_batch->has_sequence) {
        return left_batch->has_sequence;
    }
    if (left_batch->has_sequence && left_batch->sequence != right_batch->sequence) {
        return left_batch->sequence < right_batch->sequence;
    }
    if (left->record_index != right->record_index) {
        return left->record_index < right->record_index;
    }
    if (left_batch->arrival_rank != right_batch->arrival_rank) {
        return left_batch->arrival_rank < right_batch->arrival_rank;
    }
    return left->batch_index < right->batch_index;
}

static void auditor_add_anomaly(Auditor *auditor, uint32_t batch_index,
                               uint32_t group_index, const Anomaly *anomaly) {
    auditor->anomaly_counts[anomaly->code]++;
    Batch *batch = &auditor->batches[batch_index];
    Group *group = &auditor->groups[group_index];
    batch->anomaly_count++;
    if (!batch->has_first_anomaly) {
        batch->first_anomaly = *anomaly;
        batch->has_first_anomaly = 1;
    }
    if (!group->has_first_anomaly ||
        anomaly_order_less(auditor, anomaly, &group->first_anomaly)) {
        group->first_anomaly = *anomaly;
        group->has_first_anomaly = 1;
    }
    if (!auditor->has_global_first ||
        anomaly_order_less(auditor, anomaly, &auditor->global_first)) {
        auditor->global_first = *anomaly;
        auditor->has_global_first = 1;
    }
    if (anomaly->code == ANOM_CONFLICT) {
        batch->status = BATCH_CONFLICTS;
    } else if (batch->status == BATCH_ACCEPTED) {
        batch->status = BATCH_ANOMALIES;
    }
}

typedef struct {
    const char *user_id;
    size_t user_length;
    const char *group_id;
    size_t group_length;
    const char *batch_id;
    size_t batch_length;
    uint64_t record_index;
    uint64_t line_number;
} RecordInput;

static void process_record(Auditor *auditor, uint32_t batch_index,
                           const RecordInput *record) {
    Batch *batch = &auditor->batches[batch_index];
    batch->record_count++;

    uint32_t group_index = auditor_ensure_group(auditor, record->group_id,
                                                record->group_length);
    Group *group = &auditor->groups[group_index];
    if (!group->observed) {
        group->observed = 1;
        auditor->distinct_observed_group_count++;
    }
    if (record->group_length == 0) {
        batch->missing_group_record_count++;
    } else if (!group->known) {
        batch->unknown_group_record_count++;
    }

    if (record->user_length == 0 || record->user_id == NULL) {
        batch->missing_user_record_count++;
        auditor->unidentified_user_record_count++;
        Anomaly anomaly;
        memset(&anomaly, 0, sizeof(anomaly));
        anomaly.code = ANOM_MISSING_USER;
        anomaly.batch_index = batch_index;
        anomaly.record_index = record->record_index;
        anomaly.line_number = record->line_number;
        anomaly.user_id = "";
        anomaly.group_id = group->id;
        anomaly.raw_group = group->id;
        anomaly.known_identity = group->known;
        auditor_add_anomaly(auditor, batch_index, group_index, &anomaly);
        return;
    }

    UserSlot *user_slot = user_map_lookup(&auditor->user_map, record->user_id,
                                          record->user_length, 1, &auditor->arena);
    UserState *user = &user_slot->state;
    if (user->first_group_index == UINT32_MAX) {
        user->first_group_index = group_index;
        user->first_batch_index = batch_index;
        user->occurrence = 1;
        user->first_record_index = record->record_index;
        user->first_line_number = record->line_number;
        auditor->unique_user_count++;
        group->count++;
        if (!group->known) group->unknown_user_count++;

        if (!group->known) {
            Anomaly anomaly;
            memset(&anomaly, 0, sizeof(anomaly));
            anomaly.code = record->group_length == 0 ? ANOM_MISSING_GROUP :
                            ANOM_UNKNOWN_GROUP;
            anomaly.batch_index = batch_index;
            anomaly.record_index = record->record_index;
            anomaly.line_number = record->line_number;
            anomaly.occurrence = 1;
            anomaly.user_id = user_slot->key;
            anomaly.group_id = group->id;
            anomaly.raw_group = group->id;
            anomaly.known_identity = 0;
            auditor_add_anomaly(auditor, batch_index, group_index, &anomaly);
        }
        batch->accepted_user_count++;
        return;
    }

    user->occurrence++;
    auditor->duplicate_record_count++;
    batch->duplicate_record_count++;
    group->duplicate_record_count++;

    Anomaly anomaly;
    memset(&anomaly, 0, sizeof(anomaly));
    anomaly.batch_index = batch_index;
    anomaly.record_index = record->record_index;
    anomaly.line_number = record->line_number;
    anomaly.occurrence = user->occurrence;
    anomaly.user_id = user_slot->key;
    anomaly.group_id = group->id;
    anomaly.raw_group = group->id;
    anomaly.known_identity = group->known;
    anomaly.has_existing = 1;
    anomaly.existing_batch_index = user->first_batch_index;
    anomaly.existing_record_index = user->first_record_index;
    anomaly.existing_line_number = user->first_line_number;
    anomaly.existing_group_id = auditor->groups[user->first_group_index].id;

    if (user->first_group_index == group_index) {
        anomaly.code = ANOM_DUPLICATE;
        batch->same_group_duplicate_count++;
    } else {
        anomaly.code = ANOM_CONFLICT;
        batch->conflicting_duplicate_count++;
        group->conflicting_duplicate_count++;
        auditor->conflict_record_count++;
    }
    auditor_add_anomaly(auditor, batch_index, group_index, &anomaly);
}

/* ------------------------------------------------------------------------- */
/* File reading and input modes                                             */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint8_t *data;
    size_t size;
    int mapped;
} FileData;

static int read_file_data(const char *path, FileData *file) {
    memset(file, 0, sizeof(*file));
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        return 0;
    }
    if (st.st_size > 0) {
        void *mapped = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped != MAP_FAILED) {
            file->data = mapped;
            file->size = (size_t)st.st_size;
            file->mapped = 1;
            close(fd);
            return 1;
        }
    }
    file->data = malloc((size_t)st.st_size + 1);
    if (file->data == NULL) {
        close(fd);
        return 0;
    }
    size_t offset = 0;
    while (offset < (size_t)st.st_size) {
        ssize_t read_count = read(fd, file->data + offset, (size_t)st.st_size - offset);
        if (read_count <= 0) {
            free(file->data);
            close(fd);
            return 0;
        }
        offset += (size_t)read_count;
    }
    file->size = (size_t)st.st_size;
    close(fd);
    return 1;
}

static void release_file_data(FileData *file) {
    if (file->data == NULL) return;
    if (file->mapped) munmap(file->data, file->size);
    else free(file->data);
    memset(file, 0, sizeof(*file));
}

static const char *const USER_KEYS[] = {
    "user_id", "userId", "userID", "uid", "user", "id", "identity"
};
static const char *const GROUP_KEYS[] = {
    "group", "group_id", "groupId", "groupID", "experiment", "bucket", "arm", "variant"
};
static const char *const BATCH_KEYS[] = {
    "batch_id", "batchId", "batchID", "batch", "batch_name"
};
static const char *const BATCH_SEQUENCE_KEYS[] = {
    "batch_sequence", "batchSequence", "batch_seq"
};
static const char *const SCENARIO_SEQUENCE_KEYS[] = {
    "sequence", "batch_sequence", "batchSequence", "seq", "order"
};

static void compute_arrival_states(Auditor *auditor) {
    int64_t max_sequence = 0;
    int have_max_sequence = 0;
    for (size_t i = 0; i < auditor->batch_count; i++) {
        Batch *batch = &auditor->batches[i];
        if (!batch->has_sequence) {
            batch->arrival_state = ARRIVAL_UNSEQUENCED;
            continue;
        }
        if (have_max_sequence && batch->sequence < max_sequence) {
            batch->arrival_state = ARRIVAL_LATE;
        } else {
            batch->arrival_state = ARRIVAL_IN_ORDER;
            if (!have_max_sequence || batch->sequence > max_sequence) {
                max_sequence = batch->sequence;
                have_max_sequence = 1;
            }
        }
    }
}

static size_t count_file_lines(const FileData *file) {
    size_t count = 0;
    for (size_t i = 0; i < file->size; i++) {
        if (file->data[i] == '\n') count++;
    }
    if (file->size > 0 && file->data[file->size - 1] != '\n') count++;
    return count;
}

static size_t next_power_of_two(size_t value) {
    size_t capacity = 16;
    while (capacity < value) capacity <<= 1;
    return capacity;
}

static int run_jsonl(Auditor *auditor, const char *path) {
    FileData file;
    if (!read_file_data(path, &file)) {
        fprintf(stderr, "sample-proportion-audit: cannot read input %s\n", path);
        return 1;
    }
    size_t line_count = count_file_lines(&file);
    size_t required_capacity = (line_count * 10 + 6) / 7;
    size_t user_capacity = next_power_of_two(required_capacity);
    if (user_capacity < (1U << 16)) user_capacity = 1U << 16;
    if (user_capacity > auditor->user_map.capacity) {
        user_map_resize(&auditor->user_map, user_capacity);
    }
    Arena line_arena;
    arena_init(&line_arena, 65536);
    const char *start = (const char *)file.data;
    const char *end = start + file.size;
    uint64_t line_number = 0;
    const char *line = start;
    while (line <= end) {
        const char *newline = line;
        while (newline < end && *newline != '\n') newline++;
        line_number++;
        size_t line_length = (size_t)(newline - line);
        if (line_length > 0 && line[line_length - 1] == '\r') line_length--;
        const char *content = line;
        while (line_length > 0 && isspace((unsigned char)*content)) {
            content++;
            line_length--;
        }
        if (line_length > 0) {
            auditor->input_record_count++;
            JsonValue *root = NULL;
            char error[256] = {0};
            int parsed = json_parse_document(content, line_length, &line_arena,
                                             &root, error, sizeof(error));
            if (!parsed || root == NULL || root->type != JSON_OBJECT) {
                auditor->parse_error_count++;
                if (auditor->first_parse_error[0] == '\0') {
                    snprintf(auditor->first_parse_error,
                             sizeof(auditor->first_parse_error),
                             "line %llu: %s", (unsigned long long)line_number,
                             error[0] ? error : "invalid JSON object or unsupported field");
                }
            } else {
                auditor->parsed_record_count++;
                const char *user = json_string_field(root, USER_KEYS,
                                                     sizeof(USER_KEYS) / sizeof(USER_KEYS[0]));
                const char *group = json_string_field(root, GROUP_KEYS,
                                                      sizeof(GROUP_KEYS) / sizeof(GROUP_KEYS[0]));
                const char *batch = json_string_field(root, BATCH_KEYS,
                                                      sizeof(BATCH_KEYS) / sizeof(BATCH_KEYS[0]));
                const char *batch_id = batch != NULL ? batch : "jsonl-input";
                size_t batch_length = batch != NULL ? strlen(batch) : strlen("jsonl-input");
                uint32_t batch_index = auditor_ensure_batch(
                    auditor, batch_id, batch_length, line_number - 1);
                int64_t batch_sequence = 0;
                int has_batch_sequence = 0;
                json_integer_field(root, BATCH_SEQUENCE_KEYS,
                                   sizeof(BATCH_SEQUENCE_KEYS) / sizeof(BATCH_SEQUENCE_KEYS[0]),
                                   &batch_sequence, &has_batch_sequence);
                if (has_batch_sequence) {
                    Batch *batch_state = &auditor->batches[batch_index];
                    batch_state->has_sequence = 1;
                    batch_state->sequence = batch_sequence;
                }
                RecordInput record;
                memset(&record, 0, sizeof(record));
                record.user_id = user;
                record.user_length = user != NULL ? strlen(user) : 0;
                record.group_id = group != NULL ? group : "";
                record.group_length = group != NULL ? strlen(group) : 0;
                record.batch_id = batch_id;
                record.batch_length = batch_length;
                record.record_index = line_number - 1;
                record.line_number = line_number;
                process_record(auditor, batch_index, &record);
            }
        }
        arena_reset(&line_arena);
        if (newline >= end) break;
        line = newline + 1;
    }
    arena_free(&line_arena);
    compute_arrival_states(auditor);
    release_file_data(&file);
    return 0;
}

static Auditor *g_sort_auditor;

static int compare_batch_indices(const void *left, const void *right) {
    uint32_t a = *(const uint32_t *)left;
    uint32_t b = *(const uint32_t *)right;
    Batch *ba = &g_sort_auditor->batches[a];
    Batch *bb = &g_sort_auditor->batches[b];
    if (ba->has_sequence != bb->has_sequence) return ba->has_sequence ? 1 : -1;
    if (ba->has_sequence && ba->sequence != bb->sequence) {
        return ba->sequence < bb->sequence ? -1 : 1;
    }
    if (ba->arrival_rank != bb->arrival_rank) {
        return ba->arrival_rank < bb->arrival_rank ? -1 : 1;
    }
    return a < b ? -1 : (a > b ? 1 : 0);
}

static int run_scenario(Auditor *auditor, const char *path,
                        const char *const *cli_known, size_t cli_known_count,
                        const char *const *cli_expected, size_t cli_expected_count) {
    (void)cli_known;
    (void)cli_expected;
    FileData file;
    if (!read_file_data(path, &file)) {
        fprintf(stderr, "sample-proportion-audit: cannot read input %s\n", path);
        return 1;
    }
    JsonValue *root = NULL;
    char error[256] = {0};
    if (!json_parse_document((const char *)file.data, file.size, &auditor->arena,
                             &root, error, sizeof(error)) ||
        root->type != JSON_OBJECT) {
        fprintf(stderr, "sample-proportion-audit: invalid scenario JSON: %s\n", error);
        release_file_data(&file);
        return 1;
    }

    int use_cli_known = cli_known_count > 0;
    if (!use_cli_known) {
        JsonValue *known = json_object_get(root, "known_groups");
        if (known != NULL && known->type == JSON_ARRAY) {
            for (size_t i = 0; i < known->value.array.count; i++) {
                JsonValue *item = known->value.array.items[i];
                if (item->type == JSON_STRING) {
                    auditor_add_known_group(auditor, item->value.string,
                                           strlen(item->value.string));
                }
            }
        }
    }

    int use_cli_expected = cli_expected_count > 0;
    if (!use_cli_expected) {
        JsonValue *expected = json_object_get(root, "expected_proportions");
        if (expected != NULL && expected->type == JSON_OBJECT) {
            for (size_t i = 0; i < expected->value.object.count; i++) {
                JsonMember *member = &expected->value.object.members[i];
                JsonValue *value = member->value;
                int64_t numerator = 0;
                int64_t denominator = 1;
                int ok = 0;
                if (value->type == JSON_STRING) {
                    ok = parse_rational_text(value->value.string,
                                             strlen(value->value.string),
                                             &numerator, &denominator);
                } else if (value->type == JSON_NUMBER && value->number_text != NULL) {
                    ok = parse_rational_text(value->number_text,
                                             strlen(value->number_text),
                                             &numerator, &denominator);
                } else if (value->type == JSON_NUMBER) {
                    numerator = (int64_t)(value->value.number * 1000000);
                    denominator = 1000000;
                    ok = 1;
                }
                if (ok) {
                    auditor_add_expected(auditor, member->key, strlen(member->key),
                                          numerator, denominator);
                }
            }
        }
    }

    JsonValue *batches = json_object_get(root, "batches");
    if (batches == NULL || batches->type != JSON_ARRAY) {
        fprintf(stderr, "sample-proportion-audit: scenario requires a batches array\n");
        release_file_data(&file);
        return 1;
    }

    for (size_t batch_index = 0; batch_index < batches->value.array.count; batch_index++) {
        JsonValue *batch_json = batches->value.array.items[batch_index];
        if (batch_json->type != JSON_OBJECT) continue;
        const char *batch_id = json_string_field(batch_json, BATCH_KEYS,
                                                 sizeof(BATCH_KEYS) / sizeof(BATCH_KEYS[0]));
        char fallback_id[32];
        if (batch_id == NULL) {
            snprintf(fallback_id, sizeof(fallback_id), "batch-%llu",
                     (unsigned long long)batch_index);
            batch_id = fallback_id;
        }
        uint32_t batch_index_aud = auditor_ensure_batch(
            auditor, batch_id, strlen(batch_id), (uint64_t)batch_index);
        Batch *batch = &auditor->batches[batch_index_aud];
        int64_t sequence = 0;
        int present = 0;
        json_integer_field(batch_json, SCENARIO_SEQUENCE_KEYS,
                           sizeof(SCENARIO_SEQUENCE_KEYS) / sizeof(SCENARIO_SEQUENCE_KEYS[0]),
                           &sequence, &present);
        batch->has_sequence = present;
        batch->sequence = sequence;
        JsonValue *records = json_object_get(batch_json, "records");
        if (records != NULL && records->type == JSON_ARRAY) {
            auditor->input_record_count += records->value.array.count;
            for (size_t record_index = 0; record_index < records->value.array.count;
                 record_index++) {
                batch_append_record(batch, records->value.array.items[record_index],
                                     (uint64_t)record_index,
                                     (uint64_t)record_index + 1);
            }
        }
    }

    int64_t max_sequence = 0;
    int have_max_sequence = 0;
    for (size_t i = 0; i < auditor->batch_count; i++) {
        Batch *batch = &auditor->batches[i];
        if (!batch->has_sequence) {
            batch->arrival_state = ARRIVAL_UNSEQUENCED;
            continue;
        }
        if (have_max_sequence && batch->sequence < max_sequence) {
            batch->arrival_state = ARRIVAL_LATE;
        } else {
            batch->arrival_state = ARRIVAL_IN_ORDER;
            if (!have_max_sequence || batch->sequence > max_sequence) {
                max_sequence = batch->sequence;
                have_max_sequence = 1;
            }
        }
    }

    uint32_t *order = malloc(auditor->batch_count * sizeof(uint32_t));
    if (order == NULL) {
        fprintf(stderr, "sample-proportion-audit: out of memory\n");
        release_file_data(&file);
        return 2;
    }
    for (size_t i = 0; i < auditor->batch_count; i++) order[i] = (uint32_t)i;
    g_sort_auditor = auditor;
    qsort(order, auditor->batch_count, sizeof(uint32_t), compare_batch_indices);
    for (size_t rank = 0; rank < auditor->batch_count; rank++) {
        auditor->batches[order[rank]].canonical_rank = rank;
    }

    for (size_t rank = 0; rank < auditor->batch_count; rank++) {
        uint32_t batch_index = order[rank];
        Batch *batch = &auditor->batches[batch_index];
        for (size_t record_index = 0; record_index < batch->record_count_json; record_index++) {
            BatchRecord *batch_record = &batch->records[record_index];
            JsonValue *record_json = batch_record->json;
            if (record_json->type != JSON_OBJECT) continue;
            auditor->parsed_record_count++;
            const char *user = json_string_field(record_json, USER_KEYS,
                                                 sizeof(USER_KEYS) / sizeof(USER_KEYS[0]));
            const char *group = json_string_field(record_json, GROUP_KEYS,
                                                  sizeof(GROUP_KEYS) / sizeof(GROUP_KEYS[0]));
            RecordInput record;
            memset(&record, 0, sizeof(record));
            record.user_id = user;
            record.user_length = user != NULL ? strlen(user) : 0;
            record.group_id = group != NULL ? group : "";
            record.group_length = group != NULL ? strlen(group) : 0;
            record.batch_id = batch->id;
            record.batch_length = batch->length;
            record.record_index = batch_record->record_index;
            record.line_number = batch_record->line_number;
            process_record(auditor, batch_index, &record);
        }
    }
    free(order);
    release_file_data(&file);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Reporting                                                                 */
/* ------------------------------------------------------------------------- */

static int compare_group_pointers(const void *left, const void *right) {
    const Group *a = *(const Group *const *)left;
    const Group *b = *(const Group *const *)right;
    size_t common = a->length < b->length ? a->length : b->length;
    int comparison = memcmp(a->id, b->id, common);
    if (comparison != 0) return comparison;
    if (a->length == b->length) return 0;
    return a->length < b->length ? -1 : 1;
}

static int compare_batch_pointers(const void *left, const void *right) {
    const Batch *a = *(const Batch *const *)left;
    const Batch *b = *(const Batch *const *)right;
    if (a->has_sequence != b->has_sequence) return a->has_sequence ? 1 : -1;
    if (a->has_sequence && a->sequence != b->sequence) {
        return a->sequence < b->sequence ? -1 : 1;
    }
    if (a->arrival_rank != b->arrival_rank) {
        return a->arrival_rank < b->arrival_rank ? -1 : 1;
    }
    if (a->canonical_rank != b->canonical_rank) {
        return a->canonical_rank < b->canonical_rank ? -1 : 1;
    }
    return 0;
}

static int compare_string_pointers(const void *left, const void *right) {
    const char *const *a = left;
    const char *const *b = right;
    return strcmp(*a, *b);
}

static void write_json_string(FILE *output, const char *text) {
    fputc('"', output);
    if (text != NULL) {
        const unsigned char *p = (const unsigned char *)text;
        while (*p) {
            unsigned char c = *p++;
            switch (c) {
                case '"': fputs("\\\"", output); break;
                case '\\': fputs("\\\\", output); break;
                case '\b': fputs("\\b", output); break;
                case '\f': fputs("\\f", output); break;
                case '\n': fputs("\\n", output); break;
                case '\r': fputs("\\r", output); break;
                case '\t': fputs("\\t", output); break;
                default:
                    if (c < 0x20) fprintf(output, "\\u%04x", c);
                    else fputc((int)c, output);
                    break;
            }
        }
    }
    fputc('"', output);
}

static void format_fixed12(char *buffer, size_t size, double value) {
    if (!isfinite(value)) value = 0.0;
    snprintf(buffer, size, "%.12f", value);
}

static void format_rational_i128(char *buffer, size_t size, __int128 numerator,
                                 __int128 denominator) {
    (void)size;
    int negative = numerator < 0;
    if (denominator < 0) {
        denominator = -denominator;
        numerator = -numerator;
        negative = numerator < 0;
    }
    __int128 abs_n = numerator < 0 ? -numerator : numerator;
    __int128 g = 0;
    __int128 a = abs_n;
    __int128 b = denominator;
    while (b != 0) {
        __int128 r = a % b;
        a = b;
        b = r;
    }
    g = a;
    if (g > 0) {
        abs_n /= g;
        denominator /= g;
    }
    char number[64];
    size_t length = 0;
    do {
        number[length++] = (char)('0' + (int)(abs_n % 10));
        abs_n /= 10;
    } while (abs_n > 0 && length < sizeof(number));
    if (negative) buffer[0] = '-';
    size_t offset = negative ? 1 : 0;
    while (length > 0) buffer[offset++] = number[--length];
    buffer[offset++] = '/';
    char denominator_text[64];
    size_t denominator_length = 0;
    __int128 d = denominator;
    do {
        denominator_text[denominator_length++] = (char)('0' + (int)(d % 10));
        d /= 10;
    } while (d > 0 && denominator_length < sizeof(denominator_text));
    while (denominator_length > 0) buffer[offset++] = denominator_text[--denominator_length];
    buffer[offset] = '\0';
}

static const char *anomaly_code_name(int code) {
    switch (code) {
        case ANOM_DUPLICATE: return "duplicate_user";
        case ANOM_CONFLICT: return "conflicting_user_group";
        case ANOM_UNKNOWN_GROUP: return "unknown_group";
        case ANOM_MISSING_GROUP: return "missing_group";
        case ANOM_MISSING_USER: return "missing_user";
        default: return "unknown_anomaly";
    }
}

static const char *batch_status_name(BatchStatus status) {
    switch (status) {
        case BATCH_CONFLICTS: return "accepted_with_conflicts";
        case BATCH_ANOMALIES: return "accepted_with_anomalies";
        default: return "accepted";
    }
}

static const char *arrival_state_name(ArrivalState state) {
    switch (state) {
        case ARRIVAL_LATE: return "late_arrival";
        case ARRIVAL_IN_ORDER: return "in_order";
        default: return "unsequenced";
    }
}

static void write_anomaly(FILE *output, Auditor *auditor, const Anomaly *anomaly,
                          int indent) {
    char padding[32];
    memset(padding, ' ', (size_t)indent);
    padding[indent] = '\0';
    fputs(padding, output);
    fputs("{\n", output);
    fprintf(output, "%s  \"code\": ", padding);
    write_json_string(output, anomaly_code_name(anomaly->code));
    fprintf(output, ",\n%s  \"severity\": %d,\n", padding, anomaly_severity(anomaly->code));

    char message[1024];
    const char *user = anomaly->user_id != NULL ? anomaly->user_id : "";
    const char *group = anomaly->group_id != NULL ? anomaly->group_id : "";
    const char *existing_group = anomaly->existing_group_id != NULL ?
                                  anomaly->existing_group_id : "";
    switch (anomaly->code) {
        case ANOM_DUPLICATE:
            snprintf(message, sizeof(message),
                     "用户 %s 在同一组 %s 重复出现，重复记录不计权", user, group);
            break;
        case ANOM_CONFLICT:
            snprintf(message, sizeof(message),
                     "用户 %s 进入分组 %s，但该用户已归属 %s；保留首次稳定归属，迟到记录不改写历史",
                     user, group, existing_group);
            break;
        case ANOM_UNKNOWN_GROUP:
            snprintf(message, sizeof(message),
                     "分组 %s 不在已知身份清单中，已保留为独立未知组，没有合并到现有组", group);
            break;
        case ANOM_MISSING_GROUP:
            snprintf(message, sizeof(message),
                     "分组字段为空或缺失，已保留为独立缺失组，没有补入任何已知组");
            break;
        case ANOM_MISSING_USER:
            snprintf(message, sizeof(message), "记录缺少用户身份，未计入任何用户分组");
            break;
    }
    fprintf(output, "%s  \"message\": ", padding);
    write_json_string(output, message);
    fprintf(output, ",\n%s  \"canonical_rank\": %llu,\n", padding,
            (unsigned long long)auditor->batches[anomaly->batch_index].canonical_rank);
    fprintf(output, "%s  \"batch_id\": ", padding);
    write_json_string(output, auditor->batches[anomaly->batch_index].id);
    fputs(",\n", output);
    Batch *batch = &auditor->batches[anomaly->batch_index];
    if (batch->has_sequence) {
        fprintf(output, "%s  \"batch_sequence\": %lld,\n", padding,
                (long long)batch->sequence);
    } else {
        fprintf(output, "%s  \"batch_sequence\": null,\n", padding);
    }
    fprintf(output, "%s  \"record_index\": %llu,\n", padding,
            (unsigned long long)anomaly->record_index);
    fprintf(output, "%s  \"line_number\": %llu,\n", padding,
            (unsigned long long)anomaly->line_number);
    fprintf(output, "%s  \"user_id\": ", padding);
    write_json_string(output, user);
    fprintf(output, ",\n%s  \"group_id\": ", padding);
    write_json_string(output, anomaly->group_id != NULL ? anomaly->group_id : "");
    fprintf(output, ",\n%s  \"raw_group\": ", padding);
    write_json_string(output, anomaly->raw_group != NULL ? anomaly->raw_group : "");
    fprintf(output, ",\n%s  \"known_identity\": %s,\n", padding,
            anomaly->known_identity ? "true" : "false");
    fprintf(output, "%s  \"occurrence\": %llu,\n", padding,
            (unsigned long long)anomaly->occurrence);
    if (anomaly->has_existing) {
        Batch *existing_batch = &auditor->batches[anomaly->existing_batch_index];
        fprintf(output, "%s  \"existing_group_id\": ", padding);
        write_json_string(output, anomaly->existing_group_id);
        fputs(",\n", output);
        fprintf(output, "%s  \"existing_batch_id\": ", padding);
        write_json_string(output, existing_batch->id);
        fprintf(output, ",\n%s  \"existing_record_index\": %llu,\n", padding,
                (unsigned long long)anomaly->existing_record_index);
        fprintf(output, "%s  \"existing_line_number\": %llu\n", padding,
                (unsigned long long)anomaly->existing_line_number);
    } else {
        fprintf(output, "%s  \"existing_group_id\": null,\n", padding);
        fprintf(output, "%s  \"existing_batch_id\": null,\n", padding);
        fprintf(output, "%s  \"existing_record_index\": null,\n", padding);
        fprintf(output, "%s  \"existing_line_number\": null\n", padding);
    }
    fputs(padding, output);
    fputc('}', output);
}

static void write_optional_anomaly(FILE *output, Auditor *auditor,
                                   const Anomaly *anomaly, int indent) {
    if (anomaly == NULL) {
        fputs("null", output);
    } else {
        write_anomaly(output, auditor, anomaly, indent);
    }
}

static void write_json_report(Auditor *auditor, FILE *output) {
    Group **group_order = malloc(auditor->group_count * sizeof(Group *));
    Batch **batch_order = malloc(auditor->batch_count * sizeof(Batch *));
    if (group_order == NULL || batch_order == NULL) {
        fprintf(stderr, "sample-proportion-audit: out of memory\n");
        exit(2);
    }
    for (size_t i = 0; i < auditor->group_count; i++) group_order[i] = &auditor->groups[i];
    for (size_t i = 0; i < auditor->batch_count; i++) batch_order[i] = &auditor->batches[i];
    qsort(group_order, auditor->group_count, sizeof(Group *), compare_group_pointers);
    qsort(batch_order, auditor->batch_count, sizeof(Batch *), compare_batch_pointers);
    for (size_t rank = 0; rank < auditor->batch_count; rank++) {
        batch_order[rank]->canonical_rank = rank;
    }
    if (auditor->known_count > 1) {
        qsort(auditor->known_ids, auditor->known_count, sizeof(char *),
              compare_string_pointers);
    }

    uint64_t known_user_total = 0;
    int has_unknown_issue = auditor->anomaly_counts[ANOM_UNKNOWN_GROUP] +
                            auditor->anomaly_counts[ANOM_MISSING_GROUP] > 0;
    int has_conflict = auditor->conflict_record_count > 0;
    int has_any_anomaly = auditor->has_global_first;
    int has_expected = auditor->expected_count > 0;
    int has_nonzero_deviation = 0;
    int all_expected_balanced = 1;
    for (size_t i = 0; i < auditor->group_count; i++) {
        Group *group = &auditor->groups[i];
        if (group->known) known_user_total += group->count;
        ExpectedSpec *expected = auditor_find_expected(auditor, group->id, group->length);
        if (expected != NULL && auditor->unique_user_count > 0) {
            __int128 numerator = (__int128)group->count * expected->denominator -
                                 (__int128)expected->numerator * auditor->unique_user_count;
            if (numerator != 0) has_nonzero_deviation = 1;
            if (numerator != 0) all_expected_balanced = 0;
        } else if (expected != NULL) {
            if (expected->numerator != 0) has_nonzero_deviation = 1;
            if (expected->numerator != 0) all_expected_balanced = 0;
        }
    }

    const char *verdict;
    const char *overall_direction;
    if (has_conflict) {
        verdict = "integrity_failure";
        overall_direction = "identity_integrity_failure";
    } else if (has_unknown_issue) {
        verdict = "anomaly_detected";
        overall_direction = "mixed_with_unknown";
    } else if (has_any_anomaly || has_nonzero_deviation) {
        verdict = "anomaly_detected";
        if (has_nonzero_deviation) {
            overall_direction = "deviation_detected";
        } else if (!has_expected && auditor->unique_user_count == 0) {
            overall_direction = "empty";
        } else {
            overall_direction = "balanced";
        }
    } else if (auditor->input_record_count == 0 && !has_expected) {
        verdict = "passed";
        overall_direction = "empty";
    } else {
        verdict = "passed";
        overall_direction = has_expected && !all_expected_balanced ?
                            "deviation_detected" : "balanced";
    }

    fputs("{\n", output);
    fputs("  \"schema_version\": \"sample-proportion-check/1.0\",\n", output);
    fprintf(output, "  \"status\": \"completed\",\n");
    fputs("  \"verdict\": ", output);
    write_json_string(output, verdict);
    fputs(",\n  \"overall_direction\": ", output);
    write_json_string(output, overall_direction);
    fputs(",\n", output);

    fputs("  \"input_summary\": {\n", output);
    fprintf(output, "    \"input_record_count\": %llu,\n",
            (unsigned long long)auditor->input_record_count);
    fprintf(output, "    \"parsed_record_count\": %llu,\n",
            (unsigned long long)auditor->parsed_record_count);
    fprintf(output, "    \"parse_error_count\": %llu,\n",
            (unsigned long long)auditor->parse_error_count);
    fprintf(output, "    \"unidentified_user_record_count\": %llu,\n",
            (unsigned long long)auditor->unidentified_user_record_count);
    fprintf(output, "    \"unique_user_count\": %llu,\n",
            (unsigned long long)auditor->unique_user_count);
    fprintf(output, "    \"duplicate_record_count\": %llu,\n",
            (unsigned long long)auditor->duplicate_record_count);
    fprintf(output, "    \"distinct_user_conflict_count\": %llu,\n",
            (unsigned long long)auditor->conflict_record_count);
    fprintf(output, "    \"distinct_group_count\": %llu,\n",
            (unsigned long long)auditor->distinct_observed_group_count);
    fprintf(output, "    \"known_group_count\": %llu,\n",
            (unsigned long long)auditor->known_count);
    fprintf(output, "    \"unknown_group_count\": %llu\n",
            (unsigned long long)(auditor->group_count - auditor->known_count));
    fputs("  },\n", output);

    fputs("  \"known_identities\": [", output);
    for (size_t i = 0; i < auditor->known_count; i++) {
        if (i) fputs(", ", output);
        write_json_string(output, auditor->known_ids[i]);
    }
    fputs("],\n", output);

    fputs("  \"expected_proportions\": {", output);
    int first_expected = 1;
    for (size_t i = 0; i < auditor->known_count; i++) {
        ExpectedSpec *expected = auditor_find_expected(auditor, auditor->known_ids[i],
                                                       strlen(auditor->known_ids[i]));
        if (expected == NULL) continue;
        if (!first_expected) fputc(',', output);
        first_expected = 0;
        fputs("\n    ", output);
        write_json_string(output, auditor->known_ids[i]);
        fputs(": ", output);
        char fixed[64];
        format_fixed12(fixed, sizeof(fixed),
                       (double)expected->numerator / (double)expected->denominator);
        fputs(fixed, output);
    }
    if (!first_expected) fputc('\n', output);
    fputs("  },\n", output);

    fputs("  \"groups\": [", output);
    for (size_t gi = 0; gi < auditor->group_count; gi++) {
        Group *group = group_order[gi];
        if (gi) fputc(',', output);
        fputs("\n    {\n", output);
        fputs("      \"group_id\": ", output);
        write_json_string(output, group->id);
        fputs(",\n", output);
        fprintf(output, "      \"known_identity\": %s,\n", group->known ? "true" : "false");
        const char *status_name = group->known ? "known" :
                                  group->status == GROUP_MISSING ? "missing_group" :
                                  "unknown_group";
        fprintf(output, "      \"identity_status\": ");
        write_json_string(output, status_name);
        fprintf(output, ",\n      \"count\": %llu,\n", (unsigned long long)group->count);

        char fixed[64], exact[128];
        format_fixed12(fixed, sizeof(fixed),
                       auditor->unique_user_count ?
                           (double)group->count / (double)auditor->unique_user_count : 0.0);
        fprintf(output, "      \"proportion\": %s,\n", fixed);
        if (auditor->unique_user_count > 0) {
            snprintf(exact, sizeof(exact), "%llu/%llu",
                     (unsigned long long)group->count,
                     (unsigned long long)auditor->unique_user_count);
        } else {
            snprintf(exact, sizeof(exact), "0/0");
        }
        fprintf(output, "      \"proportion_exact\": ");
        write_json_string(output, exact);
        fputs(",\n", output);

        format_fixed12(fixed, sizeof(fixed),
                       known_user_total ? (double)group->count / (double)known_user_total : 0.0);
        fprintf(output, "      \"known_share\": %s,\n", fixed);
        if (known_user_total > 0) {
            snprintf(exact, sizeof(exact), "%llu/%llu",
                     (unsigned long long)group->count,
                     (unsigned long long)known_user_total);
        } else {
            snprintf(exact, sizeof(exact), "0/0");
        }
        fprintf(output, "      \"known_share_exact\": ");
        write_json_string(output, exact);
        fputs(",\n", output);

        ExpectedSpec *expected = auditor_find_expected(auditor, group->id, group->length);
        if (expected != NULL) {
            format_fixed12(fixed, sizeof(fixed),
                           (double)expected->numerator / (double)expected->denominator);
            fprintf(output, "      \"expected_proportion\": %s,\n", fixed);
            snprintf(exact, sizeof(exact), "%lld/%lld",
                     (long long)expected->numerator, (long long)expected->denominator);
            fprintf(output, "      \"expected_exact\": ");
            write_json_string(output, exact);
            fputs(",\n", output);

            __int128 actual_denominator = auditor->unique_user_count ?
                                          (__int128)auditor->unique_user_count : 1;
            __int128 deviation_num = (__int128)group->count * expected->denominator -
                                    (__int128)expected->numerator * actual_denominator;
            __int128 deviation_den = actual_denominator * expected->denominator;
            format_rational_i128(exact, sizeof(exact), deviation_num, deviation_den);
            double deviation_value = (double)deviation_num / (double)deviation_den;
            format_fixed12(fixed, sizeof(fixed), deviation_value);
            fprintf(output, "      \"deviation\": %s,\n", fixed);
            fprintf(output, "      \"deviation_exact\": ");
            write_json_string(output, exact);
            fputs(",\n", output);
            format_fixed12(fixed, sizeof(fixed), deviation_value * 100.0);
            fprintf(output, "      \"deviation_percentage_points\": %s,\n", fixed);
            const char *direction = deviation_num < 0 ? "under_represented" :
                                    deviation_num > 0 ? "over_represented" : "balanced";
            fprintf(output, "      \"direction\": ");
            write_json_string(output, direction);
            fputs(",\n", output);
        } else {
            fputs("      \"expected_proportion\": null,\n", output);
            fputs("      \"expected_exact\": null,\n", output);
            fputs("      \"deviation\": null,\n", output);
            fputs("      \"deviation_exact\": null,\n", output);
            fputs("      \"deviation_percentage_points\": null,\n", output);
            fprintf(output, "      \"direction\": ");
            write_json_string(output, group->known ? "not_evaluated" : "unexpected_unknown");
            fputs(",\n", output);
        }

        fprintf(output, "      \"unknown_user_count\": %llu,\n",
                (unsigned long long)group->unknown_user_count);
        fprintf(output, "      \"duplicate_record_count\": %llu,\n",
                (unsigned long long)group->duplicate_record_count);
        fprintf(output, "      \"conflicting_duplicate_count\": %llu,\n",
                (unsigned long long)group->conflicting_duplicate_count);
        fputs("      \"first_anomaly\": ", output);
        write_optional_anomaly(output, auditor,
                                group->has_first_anomaly ? &group->first_anomaly : NULL, 6);
        fputc('\n', output);
        fputs("    }", output);
    }
    fputs("\n  ],\n", output);

    fputs("  \"batches\": [", output);
    for (size_t bi = 0; bi < auditor->batch_count; bi++) {
        Batch *batch = batch_order[bi];
        if (bi) fputc(',', output);
        fputs("\n    {\n", output);
        fputs("      \"batch_id\": ", output);
        write_json_string(output, batch->id);
        fputs(",\n", output);
        if (batch->has_sequence) {
            fprintf(output, "      \"sequence\": %lld,\n", (long long)batch->sequence);
        } else {
            fputs("      \"sequence\": null,\n", output);
        }
        fprintf(output, "      \"arrival_rank\": %llu,\n",
                (unsigned long long)batch->arrival_rank);
        fprintf(output, "      \"canonical_rank\": %llu,\n",
                (unsigned long long)batch->canonical_rank);
        fprintf(output, "      \"record_count\": %llu,\n",
                (unsigned long long)batch->record_count);
        fprintf(output, "      \"accepted_user_count\": %llu,\n",
                (unsigned long long)batch->accepted_user_count);
        fprintf(output, "      \"duplicate_record_count\": %llu,\n",
                (unsigned long long)batch->duplicate_record_count);
        fprintf(output, "      \"same_group_duplicate_count\": %llu,\n",
                (unsigned long long)batch->same_group_duplicate_count);
        fprintf(output, "      \"conflicting_duplicate_count\": %llu,\n",
                (unsigned long long)batch->conflicting_duplicate_count);
        fprintf(output, "      \"unknown_group_record_count\": %llu,\n",
                (unsigned long long)batch->unknown_group_record_count);
        fprintf(output, "      \"missing_group_record_count\": %llu,\n",
                (unsigned long long)batch->missing_group_record_count);
        fprintf(output, "      \"missing_user_record_count\": %llu,\n",
                (unsigned long long)batch->missing_user_record_count);
        fprintf(output, "      \"anomaly_count\": %llu,\n",
                (unsigned long long)batch->anomaly_count);
        fprintf(output, "      \"status\": ");
        write_json_string(output, batch_status_name(batch->status));
        fputs(",\n", output);
        fprintf(output, "      \"arrival_state\": ");
        write_json_string(output, arrival_state_name(batch->arrival_state));
        fprintf(output, ",\n      \"redelivery\": %s,\n", batch->redelivery ? "true" : "false");
        fputs("      \"first_anomaly\": ", output);
        write_optional_anomaly(output, auditor,
                                batch->has_first_anomaly ? &batch->first_anomaly : NULL, 6);
        fputc('\n', output);
        fputs("    }", output);
    }
    fputs("\n  ],\n", output);

    fputs("  \"first_anomaly\": ", output);
    write_optional_anomaly(output, auditor,
                            auditor->has_global_first ? &auditor->global_first : NULL, 2);
    fputs(",\n", output);

    fputs("  \"anomaly_counts\": {", output);
    const int count_order[] = {ANOM_DUPLICATE, ANOM_CONFLICT, ANOM_UNKNOWN_GROUP,
                               ANOM_MISSING_GROUP, ANOM_MISSING_USER};
    int first_count = 1;
    for (size_t i = 0; i < sizeof(count_order) / sizeof(count_order[0]); i++) {
        int code = count_order[i];
        if (auditor->anomaly_counts[code] == 0) continue;
        if (!first_count) fputc(',', output);
        first_count = 0;
        fprintf(output, "\n    ");
        write_json_string(output, anomaly_code_name(code));
        fprintf(output, ": %llu", (unsigned long long)auditor->anomaly_counts[code]);
    }
    if (!first_count) fputc('\n', output);
    fputs("  },\n", output);

    uint64_t status_counts[3] = {0, 0, 0};
    for (size_t i = 0; i < auditor->batch_count; i++) {
        status_counts[auditor->batches[i].status]++;
    }
    fputs("  \"batch_status_counts\": {\n", output);
    fprintf(output, "    \"accepted\": %llu,\n", (unsigned long long)status_counts[BATCH_ACCEPTED]);
    fprintf(output, "    \"accepted_with_anomalies\": %llu,\n",
            (unsigned long long)status_counts[BATCH_ANOMALIES]);
    fprintf(output, "    \"accepted_with_conflicts\": %llu\n",
            (unsigned long long)status_counts[BATCH_CONFLICTS]);
    fputs("  },\n", output);

    fputs("  \"invariants\": {\n", output);
    fputs("    \"canonical_order_is_batch_sequence_then_record_index\": true,\n", output);
    fputs("    \"duplicate_users_not_reweighted\": true,\n", output);
    fputs("    \"late_batches_do_not_rewrite_ownership\": true,\n", output);
    fputs("    \"one_user_counted_in_one_group\": true,\n", output);
    fputs("    \"unknown_groups_kept_separate\": true\n", output);
    fputs("  },\n", output);

    fputs("  \"first_parse_error\": ", output);
    if (auditor->first_parse_error[0] != '\0') {
        write_json_string(output, auditor->first_parse_error);
    } else {
        fputs("null", output);
    }
    fputs("\n}\n", output);

    free(group_order);
    free(batch_order);
}

static void write_text_report(Auditor *auditor, FILE *output) {
    write_json_report(auditor, output);
}

/* ------------------------------------------------------------------------- */
/* CLI                                                                       */
/* ------------------------------------------------------------------------- */

static void print_usage(FILE *output) {
    fputs("Usage:\n", output);
    fputs("  sample-proportion-audit audit-jsonl --input PATH [--output PATH] "
           "[--format json|text] [--known-groups a,b] [--expected a=0.5,b=0.5]\n", output);
    fputs("  sample-proportion-audit scenario --input PATH [--output PATH] "
           "[--format json|text] [--known-groups a,b] [--expected a=0.5]\n", output);
    fputs("\nScenario format contains known_groups, expected_proportions and batches.\n", output);
    fputs("JSONL format has one JSON record per line with user_id and group fields.\n", output);
}

static char **split_csv(const char *text, size_t *count) {
    *count = 0;
    if (text == NULL || text[0] == '\0') return NULL;
    size_t capacity = 8;
    char **values = malloc(capacity * sizeof(char *));
    if (values == NULL) return NULL;
    const char *p = text;
    while (*p != '\0') {
        const char *comma = strchr(p, ',');
        size_t length = comma == NULL ? strlen(p) : (size_t)(comma - p);
        while (length > 0 && isspace((unsigned char)p[length - 1])) length--;
        const char *start = p;
        while (length > 0 && isspace((unsigned char)*start)) {
            start++;
            length--;
        }
        if (*count == capacity) {
            capacity *= 2;
            values = realloc(values, capacity * sizeof(char *));
        }
        values[(*count)++] = strndup(start, length);
        if (comma == NULL) break;
        p = comma + 1;
    }
    return values;
}

int main(int argc, char **argv) {
    if (argc < 2 || strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0) {
        print_usage(stdout);
        return argc < 2 ? 2 : 0;
    }
    const char *mode = argv[1];
    int is_jsonl = strcmp(mode, "audit-jsonl") == 0;
    int is_scenario = strcmp(mode, "scenario") == 0;
    if (!is_jsonl && !is_scenario) {
        fprintf(stderr, "unknown command %s\n", mode);
        print_usage(stderr);
        return 2;
    }

    const char *input_path = NULL;
    const char *output_path = NULL;
    const char *format = "json";
    const char *known_spec = NULL;
    const char *expected_spec = NULL;
    for (int i = 2; i < argc; i++) {
        const char *argument = argv[i];
        const char *value = NULL;
        if (strcmp(argument, "--input") == 0 && i + 1 < argc) value = argv[++i];
        else if (strncmp(argument, "--input=", 8) == 0) value = argument + 8;
        else if (strcmp(argument, "--output") == 0 && i + 1 < argc) value = argv[++i];
        else if (strncmp(argument, "--output=", 9) == 0) value = argument + 9;
        else if (strcmp(argument, "--format") == 0 && i + 1 < argc) value = argv[++i];
        else if (strncmp(argument, "--format=", 9) == 0) value = argument + 9;
        else if (strcmp(argument, "--known-groups") == 0 && i + 1 < argc) value = argv[++i];
        else if (strncmp(argument, "--known-groups=", 15) == 0) value = argument + 15;
        else if (strcmp(argument, "--expected") == 0 && i + 1 < argc) value = argv[++i];
        else if (strncmp(argument, "--expected=", 11) == 0) value = argument + 11;
        if (value == NULL) {
            fprintf(stderr, "missing or unknown option near %s\n", argument);
            print_usage(stderr);
            return 2;
        }
        if (strcmp(argument, "--input") == 0 || strncmp(argument, "--input=", 8) == 0) input_path = value;
        else if (strcmp(argument, "--output") == 0 || strncmp(argument, "--output=", 9) == 0) output_path = value;
        else if (strcmp(argument, "--format") == 0 || strncmp(argument, "--format=", 9) == 0) format = value;
        else if (strcmp(argument, "--known-groups") == 0 || strncmp(argument, "--known-groups=", 15) == 0) known_spec = value;
        else if (strcmp(argument, "--expected") == 0 || strncmp(argument, "--expected=", 11) == 0) expected_spec = value;
    }
    if (input_path == NULL) {
        fprintf(stderr, "error: --input is required\n");
        print_usage(stderr);
        return 2;
    }
    if (strcmp(format, "json") != 0 && strcmp(format, "text") != 0) {
        fprintf(stderr, "error: unsupported format %s\n", format);
        return 2;
    }

    size_t known_count = 0;
    char **known_values = split_csv(known_spec, &known_count);
    Auditor auditor;
    auditor_init(&auditor);
    for (size_t i = 0; i < known_count; i++) {
        auditor_add_known_group(&auditor, known_values[i], strlen(known_values[i]));
    }

    size_t expected_count = 0;
    char **expected_values = split_csv(expected_spec, &expected_count);
    for (size_t i = 0; i < expected_count; i++) {
        char *spec = expected_values[i];
        char *equals = strchr(spec, '=');
        if (equals == NULL) {
            fprintf(stderr, "error: expected specification must be group=value\n");
            return 2;
        }
        *equals = '\0';
        char *group = spec;
        char *value = equals + 1;
        int64_t numerator = 0;
        int64_t denominator = 1;
        if (!parse_rational_text(value, strlen(value), &numerator, &denominator)) {
            fprintf(stderr, "error: invalid expected proportion %s\n", value);
            return 2;
        }
        auditor_add_expected(&auditor, group, strlen(group), numerator, denominator);
    }

    int run_result;
    if (is_jsonl) {
        run_result = run_jsonl(&auditor, input_path);
    } else {
        const char *const *known_argv = (const char *const *)known_values;
        const char *const *expected_argv = (const char *const *)expected_values;
        run_result = run_scenario(&auditor, input_path, known_argv, known_count,
                                 expected_argv, expected_count);
    }
    if (run_result != 0) {
        arena_free(&auditor.arena);
        free(auditor.groups);
        free(auditor.batches);
        free(auditor.known_ids);
        free(auditor.expected);
        return run_result;
    }

    FILE *output = stdout;
    int close_output = 0;
    if (output_path != NULL && strcmp(output_path, "-") != 0) {
        output = fopen(output_path, "wb");
        if (output == NULL) {
            fprintf(stderr, "sample-proportion-audit: cannot write %s\n", output_path);
            return 2;
        }
        close_output = 1;
    }
    if (strcmp(format, "text") == 0) write_text_report(&auditor, output);
    else write_json_report(&auditor, output);
    if (close_output) fclose(output);

    for (size_t i = 0; i < known_count; i++) free(known_values[i]);
    free(known_values);
    for (size_t i = 0; i < expected_count; i++) free(expected_values[i]);
    free(expected_values);
    for (size_t i = 0; i < auditor.batch_count; i++) {
        free(auditor.batches[i].records);
    }
    free(auditor.groups);
    free(auditor.batches);
    free(auditor.known_ids);
    free(auditor.expected);
    free(auditor.group_map.slots);
    free(auditor.batch_map.slots);
    free(auditor.user_map.slots);
    arena_free(&auditor.arena);
    return 0;
}
