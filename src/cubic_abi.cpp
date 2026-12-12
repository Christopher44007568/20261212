#include "cubic_spline.h"

#include "cubic_spline.hpp"

#include <cstring>
#include <memory>
#include <new>
#include <vector>

struct cspline_context {
    explicit cspline_context(cspline::Spline value) : spline(std::move(value)) {}
    cspline::Spline spline;
};

static_assert(sizeof(cspline_query_result) == sizeof(cspline::QueryResult),
              "query result ABI mismatch");
static_assert(sizeof(cspline_interval_info) == sizeof(cspline::IntervalInfo),
              "interval info ABI mismatch");

namespace {

int status_code(cspline::Status status) noexcept {
    return static_cast<int>(status);
}

void set_status(int* out, int value) noexcept {
    if (out != nullptr) {
        *out = value;
    }
}

}  // namespace

extern "C" {

cspline_context* cspline_create(const double* x, const double* y, size_t count,
                                int boundary_mode, double left_derivative,
                                double right_derivative, int* out_status) {
    set_status(out_status, CSPLINE_OK);
    if (count == 0) {
        set_status(out_status, CSPLINE_EMPTY_INPUT);
        return nullptr;
    }
    if (x == nullptr || y == nullptr) {
        set_status(out_status, CSPLINE_INVALID_ARGUMENT);
        return nullptr;
    }
    if (boundary_mode != CSPLINE_NATURAL &&
        boundary_mode != CSPLINE_CLAMPED) {
        set_status(out_status, CSPLINE_INVALID_ARGUMENT);
        return nullptr;
    }
    try {
        std::vector<cspline::Point> points(count);
        for (size_t i = 0; i < count; ++i) {
            points[i].x = x[i];
            points[i].y = y[i];
        }
        cspline::BuildOptions options;
        options.mode = boundary_mode == CSPLINE_CLAMPED
                           ? cspline::BoundaryMode::Clamped
                           : cspline::BoundaryMode::Natural;
        options.left_derivative = left_derivative;
        options.right_derivative = right_derivative;
        auto* context =
            new cspline_context(cspline::Spline::build(points, options));
        return context;
    } catch (const cspline::Error& error) {
        set_status(out_status, status_code(error.status()));
    } catch (const std::bad_alloc&) {
        set_status(out_status, CSPLINE_OUT_OF_MEMORY);
    } catch (...) {
        set_status(out_status, CSPLINE_INVALID_STATE);
    }
    return nullptr;
}

void cspline_destroy(cspline_context* context) {
    delete context;
}

int cspline_evaluate(const cspline_context* context, double x,
                     cspline_query_result* out) {
    if (context == nullptr || out == nullptr) {
        return CSPLINE_INVALID_ARGUMENT;
    }
    const cspline::QueryResult result = context->spline.evaluate(x);
    static_assert(sizeof(result) == sizeof(*out), "query ABI mismatch");
    std::memcpy(out, &result, sizeof(result));
    return CSPLINE_OK;
}

int cspline_evaluate_many(const cspline_context* context, const double* x,
                          size_t count, cspline_query_result* out) {
    if (context == nullptr) {
        return CSPLINE_INVALID_STATE;
    }
    if (count != 0 && (x == nullptr || out == nullptr)) {
        return CSPLINE_INVALID_ARGUMENT;
    }
    auto* target = reinterpret_cast<cspline::QueryResult*>(out);
    context->spline.evaluate_many(x, count, target);
    return CSPLINE_OK;
}

size_t cspline_control_count(const cspline_context* context) {
    return context == nullptr ? 0U : context->spline.control_count();
}

size_t cspline_knot_count(const cspline_context* context) {
    return context == nullptr ? 0U : context->spline.knot_count();
}

size_t cspline_segment_count(const cspline_context* context) {
    return context == nullptr ? 0U : context->spline.segment_count();
}

size_t cspline_interval_count(const cspline_context* context) {
    return context == nullptr ? 0U : context->spline.interval_count();
}

size_t cspline_empty_interval_count(const cspline_context* context) {
    return context == nullptr ? 0U : context->spline.empty_interval_count();
}

size_t cspline_duplicate_group_count(const cspline_context* context) {
    return context == nullptr ? 0U : context->spline.duplicate_group_count();
}

size_t cspline_storage_bytes(const cspline_context* context) {
    return context == nullptr ? 0U : context->spline.storage_bytes();
}

int cspline_get_boundary_mode(const cspline_context* context) {
    return context == nullptr
               ? CSPLINE_INVALID_STATE
               : static_cast<int>(context->spline.boundary_mode());
}

double cspline_domain_start(const cspline_context* context) {
    return context == nullptr ? 0.0 : context->spline.domain_start();
}

double cspline_domain_end(const cspline_context* context) {
    return context == nullptr ? 0.0 : context->spline.domain_end();
}

void cspline_identity(const cspline_context* context, uint64_t* out_hi,
                      uint64_t* out_lo) {
    const cspline::Identity identity =
        context == nullptr ? cspline::Identity{} : context->spline.identity();
    if (out_hi != nullptr) {
        *out_hi = identity.hi;
    }
    if (out_lo != nullptr) {
        *out_lo = identity.lo;
    }
}

int cspline_interval_at(const cspline_context* context, size_t index,
                        cspline_interval_info* out) {
    if (context == nullptr || out == nullptr) {
        return CSPLINE_INVALID_ARGUMENT;
    }
    try {
        const cspline::IntervalInfo info = context->spline.interval(index);
        static_assert(sizeof(info) == sizeof(*out), "interval ABI mismatch");
        std::memcpy(out, &info, sizeof(info));
        return CSPLINE_OK;
    } catch (const cspline::Error& error) {
        return status_code(error.status());
    } catch (...) {
        return CSPLINE_INVALID_STATE;
    }
}

size_t cspline_copy_empty_intervals(const cspline_context* context,
                                    uint32_t* out, size_t capacity) {
    if (context == nullptr) {
        return 0U;
    }
    try {
        const std::vector<uint32_t> values = context->spline.empty_intervals();
        if (out != nullptr && capacity >= values.size()) {
            std::memcpy(out, values.data(), values.size() * sizeof(uint32_t));
        }
        return values.size();
    } catch (...) {
        return 0U;
    }
}

size_t cspline_serialized_size(const cspline_context* context) {
    if (context == nullptr) {
        return 0U;
    }
    try {
        return context->spline.serialize().size();
    } catch (...) {
        return 0U;
    }
}

int cspline_serialize(const cspline_context* context, uint8_t* out,
                      size_t capacity, size_t* out_written) {
    if (out_written != nullptr) {
        *out_written = 0U;
    }
    if (context == nullptr) {
        return CSPLINE_INVALID_STATE;
    }
    try {
        const std::vector<uint8_t> bytes = context->spline.serialize();
        if (out_written != nullptr) {
            *out_written = bytes.size();
        }
        if (out == nullptr || capacity < bytes.size()) {
            return CSPLINE_BUFFER_TOO_SMALL;
        }
        std::memcpy(out, bytes.data(), bytes.size());
        return CSPLINE_OK;
    } catch (const cspline::Error& error) {
        return status_code(error.status());
    } catch (...) {
        return CSPLINE_INVALID_STATE;
    }
}

cspline_context* cspline_deserialize(const uint8_t* data, size_t size,
                                     int* out_status) {
    set_status(out_status, CSPLINE_OK);
    try {
        auto* context = new cspline_context(
            cspline::Spline::deserialize(data, size));
        return context;
    } catch (const cspline::Error& error) {
        set_status(out_status, status_code(error.status()));
    } catch (const std::bad_alloc&) {
        set_status(out_status, CSPLINE_OUT_OF_MEMORY);
    } catch (...) {
        set_status(out_status, CSPLINE_INVALID_STATE);
    }
    return nullptr;
}

const char* cspline_version(void) {
    return cspline::version();
}

const char* cspline_status_message(int status) {
    return cspline::status_message(static_cast<cspline::Status>(status));
}

}  // extern "C"
