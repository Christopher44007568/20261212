#ifndef CUBIC_SPLINE_H
#define CUBIC_SPLINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct cspline_context cspline_context;

typedef enum cspline_status {
    CSPLINE_OK = 0,
    CSPLINE_EMPTY_INPUT = 1,
    CSPLINE_TOO_FEW_POINTS = 2,
    CSPLINE_INVALID_ARGUMENT = 3,
    CSPLINE_NON_FINITE_INPUT = 4,
    CSPLINE_UNSORTED_CONTROL_POINTS = 5,
    CSPLINE_CONFLICTING_DUPLICATE = 6,
    CSPLINE_NUMERIC_FAILURE = 7,
    CSPLINE_OUT_OF_MEMORY = 8,
    CSPLINE_BAD_SERIALIZATION = 9,
    CSPLINE_IDENTITY_MISMATCH = 10,
    CSPLINE_INVALID_STATE = 11,
    CSPLINE_BUFFER_TOO_SMALL = 12
} cspline_status;

typedef enum cspline_boundary_mode {
    CSPLINE_NATURAL = 0,
    CSPLINE_CLAMPED = 1
} cspline_boundary_mode;

typedef enum cspline_interval_state {
    CSPLINE_INTERVAL_ACTIVE = 0,
    CSPLINE_INTERVAL_EMPTY = 1,
    CSPLINE_INTERVAL_NONE = 255
} cspline_interval_state;

typedef enum cspline_query_state {
    CSPLINE_QUERY_INSIDE = 0,
    CSPLINE_QUERY_LEFT_BOUNDARY = 1,
    CSPLINE_QUERY_AT_KNOT = 2,
    CSPLINE_QUERY_RIGHT_BOUNDARY = 3,
    CSPLINE_QUERY_OUTSIDE = 4
} cspline_query_state;

typedef struct cspline_query_result {
    double value;
    double derivative;
    uint32_t left_node;
    uint32_t right_node;
    uint32_t interval_index;
    uint32_t segment_index;
    uint8_t interval_state;
    uint8_t state;
    uint8_t reserved[2];
} cspline_query_result;

typedef struct cspline_interval_info {
    uint32_t index;
    uint32_t left_node;
    uint32_t right_node;
    uint32_t segment_index;
    double x0;
    double x1;
    uint8_t state;
    uint8_t reserved[7];
} cspline_interval_info;

cspline_context* cspline_create(const double* x, const double* y, size_t count,
                                int boundary_mode, double left_derivative,
                                double right_derivative, int* out_status);
void cspline_destroy(cspline_context* context);

int cspline_evaluate(const cspline_context* context, double x,
                     cspline_query_result* out);
int cspline_evaluate_many(const cspline_context* context, const double* x,
                          size_t count, cspline_query_result* out);

size_t cspline_control_count(const cspline_context* context);
size_t cspline_knot_count(const cspline_context* context);
size_t cspline_segment_count(const cspline_context* context);
size_t cspline_interval_count(const cspline_context* context);
size_t cspline_empty_interval_count(const cspline_context* context);
size_t cspline_duplicate_group_count(const cspline_context* context);
size_t cspline_storage_bytes(const cspline_context* context);
int cspline_get_boundary_mode(const cspline_context* context);
double cspline_domain_start(const cspline_context* context);
double cspline_domain_end(const cspline_context* context);
void cspline_identity(const cspline_context* context, uint64_t* out_hi,
                      uint64_t* out_lo);

int cspline_interval_at(const cspline_context* context, size_t index,
                        cspline_interval_info* out);
size_t cspline_copy_empty_intervals(const cspline_context* context,
                                    uint32_t* out, size_t capacity);

size_t cspline_serialized_size(const cspline_context* context);
int cspline_serialize(const cspline_context* context, uint8_t* out,
                      size_t capacity, size_t* out_written);
cspline_context* cspline_deserialize(const uint8_t* data, size_t size,
                                     int* out_status);

const char* cspline_version(void);
const char* cspline_status_message(int status);

#ifdef __cplusplus
}
#endif

#endif
