#include "cubic_spline.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <utility>

namespace cspline {
namespace detail {
struct Knot;
struct Segment;
}  // namespace detail

namespace {

constexpr std::uint32_t kNoIndex = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint32_t kMaxControls = kNoIndex - 1U;
constexpr char kMagic[8] = {'C', 'S', 'P', 'L', 'I', 'N', 'E', '\0'};
constexpr std::uint32_t kFormatVersion = 1;
constexpr std::uint32_t kHeaderBytes = 128;
constexpr std::uint32_t kEndianMarker = 0x01020304U;
constexpr std::uint32_t kSerializedFlagAscending = 1U << 0;
constexpr std::uint32_t kSerializedFlagHasCoefficients = 1U << 1;

std::uint64_t bits(double value) noexcept {
    std::uint64_t result = 0;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

double from_bits(std::uint64_t value) noexcept {
    double result = 0.0;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

void split_long_double(long double value, double& high, double& low) noexcept {
    high = static_cast<double>(value);
    low = static_cast<double>(value - static_cast<long double>(high));
}

long double join_long_double(double high, double low) noexcept {
    const long double value =
        static_cast<long double>(high) + static_cast<long double>(low);
    double normalized_high = 0.0;
    double normalized_low = 0.0;
    split_long_double(value, normalized_high, normalized_low);
    return static_cast<long double>(normalized_high) +
           static_cast<long double>(normalized_low);
}

long double normalize_long_double(long double value) noexcept {
    double high = 0.0;
    double low = 0.0;
    split_long_double(value, high, low);
    return join_long_double(high, low);
}

std::uint64_t mix64(std::uint64_t value) noexcept {
    value ^= value >> 30U;
    value *= 0xbf58476d1ce4e5b9ULL;
    value ^= value >> 27U;
    value *= 0x94d049bb133111ebULL;
    value ^= value >> 31U;
    return value;
}

void hash_word(std::uint64_t& hi, std::uint64_t& lo,
               std::uint64_t value) noexcept {
    hi ^= mix64(value + 0x9e3779b97f4a7c15ULL + (hi << 6U) + (hi >> 2U));
    lo = mix64(lo + value + 0x517cc1b727220a95ULL);
    hi += lo;
}

void hash_double(std::uint64_t& hi, std::uint64_t& lo, double value) noexcept {
    hash_word(hi, lo, bits(value));
}

Identity finish_identity(std::uint64_t hi, std::uint64_t lo) noexcept {
    return Identity{mix64(hi + 0xa0761d6478bd642fULL), mix64(lo + 0xe7037ed1a0b428dbULL)};
}

using Bytes = std::vector<std::uint8_t>;

void append_u32(Bytes& out, std::uint32_t value) {
    for (unsigned shift = 0; shift < 32; shift += 8) {
        out.push_back(static_cast<std::uint8_t>(value >> shift));
    }
}

void append_u64(Bytes& out, std::uint64_t value) {
    for (unsigned shift = 0; shift < 64; shift += 8) {
        out.push_back(static_cast<std::uint8_t>(value >> shift));
    }
}

void append_double(Bytes& out, double value) {
    append_u64(out, bits(value));
}

void write_u32(Bytes& out, std::size_t offset, std::uint32_t value) {
    for (unsigned shift = 0; shift < 32; shift += 8) {
        out[offset++] = static_cast<std::uint8_t>(value >> shift);
    }
}

void write_u64(Bytes& out, std::size_t offset, std::uint64_t value) {
    for (unsigned shift = 0; shift < 64; shift += 8) {
        out[offset++] = static_cast<std::uint8_t>(value >> shift);
    }
}

std::uint32_t load_u32(const std::uint8_t* data) noexcept {
    std::uint32_t value = 0;
    for (unsigned shift = 0; shift < 32; shift += 8) {
        value |= static_cast<std::uint32_t>(*data++) << shift;
    }
    return value;
}

std::uint64_t load_u64(const std::uint8_t* data) noexcept {
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift < 64; shift += 8) {
        value |= static_cast<std::uint64_t>(*data++) << shift;
    }
    return value;
}

std::uint64_t checksum(const std::uint8_t* data, std::size_t size) noexcept {
    std::uint64_t value = 0xcbf29ce484222325ULL;
    for (std::size_t i = 0; i < size; ++i) {
        value ^= data[i];
        value *= 0x100000001b3ULL;
    }
    return mix64(value);
}

class Reader {
public:
    Reader(const std::uint8_t* data, std::size_t size)
        : data_(data), size_(size) {}

    bool need(std::size_t bytes) const noexcept {
        return ok_ && bytes <= size_ - position_;
    }
    std::uint32_t u32() noexcept {
        if (!need(4)) {
            ok_ = false;
            return 0;
        }
        std::uint32_t value = 0;
        for (unsigned shift = 0; shift < 32; shift += 8) {
            value |= static_cast<std::uint32_t>(data_[position_++]) << shift;
        }
        return value;
    }
    std::uint64_t u64() noexcept {
        if (!need(8)) {
            ok_ = false;
            return 0;
        }
        std::uint64_t value = 0;
        for (unsigned shift = 0; shift < 64; shift += 8) {
            value |= static_cast<std::uint64_t>(data_[position_++]) << shift;
        }
        return value;
    }
    double real() noexcept { return from_bits(u64()); }
    bool ok() const noexcept { return ok_; }
    bool at_end() const noexcept { return ok_ && position_ == size_; }
    std::size_t remaining() const noexcept {
        return ok_ ? size_ - position_ : 0U;
    }

private:
    const std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t position_ = 0;
    bool ok_ = true;
};

void throw_status(Status status, const char* message) {
    throw Error(status, message);
}

}  // namespace

namespace detail {

struct Knot {
    double x = 0.0;
    double y = 0.0;
    std::uint32_t first_control = 0;
    std::uint32_t last_control = 0;
};

struct Segment {
    long double b = 0.0L;
    long double c = 0.0L;
    long double d = 0.0L;
    std::uint32_t logical_interval = 0;
};

Identity compute_identity(BoundaryMode mode, double left_derivative,
                          double right_derivative,
                          const std::vector<double>& control_x,
                          const std::vector<double>& control_y,
                          const std::vector<Knot>& knots,
                          const std::vector<Segment>& segments) noexcept {
    std::uint64_t hi = 0xcbf29ce484222325ULL;
    std::uint64_t lo = 0x84222325cbf29ce5ULL;
    hash_word(hi, lo, static_cast<std::uint64_t>(mode));
    hash_double(hi, lo, left_derivative);
    hash_double(hi, lo, right_derivative);
    hash_word(hi, lo, control_x.size());
    hash_word(hi, lo, knots.size());
    for (std::size_t i = 0; i < control_x.size(); ++i) {
        hash_double(hi, lo, control_x[i]);
        hash_double(hi, lo, control_y[i]);
    }
    for (const Knot& knot : knots) {
        hash_word(hi, lo, knot.first_control);
        hash_word(hi, lo, knot.last_control);
    }
    for (const Segment& segment : segments) {
        double high = 0.0;
        double low = 0.0;
        split_long_double(segment.b, high, low);
        hash_double(hi, lo, high);
        hash_double(hi, lo, low);
        split_long_double(segment.c, high, low);
        hash_double(hi, lo, high);
        hash_double(hi, lo, low);
        split_long_double(segment.d, high, low);
        hash_double(hi, lo, high);
        hash_double(hi, lo, low);
        hash_word(hi, lo, segment.logical_interval);
    }
    return finish_identity(hi, lo);
}

}  // namespace detail

struct Spline::Impl {

    BoundaryMode mode = BoundaryMode::Natural;
    double left_derivative = 0.0;
    double right_derivative = 0.0;
    Identity identity;
    std::vector<double> control_x;
    std::vector<double> control_y;
    std::vector<detail::Knot> knots;
    std::vector<detail::Segment> segments;
    std::vector<IntervalInfo> intervals;
    std::vector<std::uint32_t> empty_intervals;
    std::size_t duplicate_groups = 0;
};

namespace {

using WideVector = std::vector<long double>;

std::size_t upper_knot(const std::vector<detail::Knot>& knots,
                       double x) noexcept {
    std::size_t lo = 0;
    std::size_t hi = knots.size();
    while (lo < hi) {
        const std::size_t mid = lo + ((hi - lo) >> 1U);
        if (knots[mid].x <= x) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

QueryResult outside_result() noexcept {
    QueryResult result;
    result.value = std::numeric_limits<double>::quiet_NaN();
    result.derivative = std::numeric_limits<double>::quiet_NaN();
    result.left_node = kNoIndex;
    result.right_node = kNoIndex;
    result.interval_index = kNoIndex;
    result.segment_index = kNoIndex;
    result.interval_state = IntervalState::None;
    result.state = QueryState::Outside;
    return result;
}

QueryResult query_impl(const Spline::Impl& impl, double x) noexcept {
    const double start = impl.knots.front().x;
    const double end = impl.knots.back().x;
    if (!std::isfinite(x) || x < start || x > end) {
        return outside_result();
    }

    const std::size_t upper = upper_knot(impl.knots, x);
    const bool exact = upper > 0 && impl.knots[upper - 1].x == x;
    std::size_t segment = 0;
    QueryState state = QueryState::Inside;
    if (x == start) {
        segment = 0;
        state = QueryState::LeftBoundary;
    } else if (x == end) {
        segment = impl.segments.size() - 1;
        state = QueryState::RightBoundary;
    } else {
        segment = upper - 1;
        if (exact) {
            state = QueryState::AtKnot;
        }
    }

    const detail::Segment& coefficients = impl.segments[segment];
    const detail::Knot& left = impl.knots[segment];
    const long double t = static_cast<long double>(x) -
                          static_cast<long double>(left.x);
    long double value = static_cast<long double>(left.y) +
                        t * (coefficients.b +
                             t * (coefficients.c + t * coefficients.d));
    if (x == start) {
        value = static_cast<long double>(impl.knots.front().y);
    } else if (x == end) {
        value = static_cast<long double>(impl.knots.back().y);
    } else if (exact) {
        value = static_cast<long double>(impl.knots[upper - 1].y);
    }
    const long double derivative =
        coefficients.b + t * (2.0L * coefficients.c + 3.0L * coefficients.d * t);

    QueryResult result;
    result.value = static_cast<double>(value);
    result.derivative = static_cast<double>(derivative);
    result.left_node = impl.intervals[coefficients.logical_interval].left_node;
    result.right_node = impl.intervals[coefficients.logical_interval].right_node;
    result.interval_index = coefficients.logical_interval;
    result.segment_index = static_cast<std::uint32_t>(segment);
    result.interval_state = IntervalState::Active;
    result.state = state;
    return result;
}

void thomas_solve(WideVector& lower, WideVector& diagonal, WideVector& upper,
                  WideVector& rhs) {
    const std::size_t n = diagonal.size();
    for (std::size_t i = 1; i < n; ++i) {
        const long double factor = lower[i] / diagonal[i - 1];
        diagonal[i] -= factor * upper[i - 1];
        rhs[i] -= factor * rhs[i - 1];
    }
    rhs[n - 1] /= diagonal[n - 1];
    for (std::size_t i = n - 1; i-- > 0;) {
        rhs[i] = (rhs[i] - upper[i] * rhs[i + 1]) / diagonal[i];
    }
}

WideVector second_derivatives(const std::vector<detail::Knot>& knots,
                              BoundaryMode mode, double left_derivative,
                              double right_derivative) {
    const std::size_t count = knots.size();
    WideVector c(count, 0.0L);
    WideVector h(count - 1);
    WideVector slope(count - 1);
    for (std::size_t i = 0; i + 1 < count; ++i) {
        h[i] = static_cast<long double>(knots[i + 1].x) -
               static_cast<long double>(knots[i].x);
        if (!(h[i] > 0.0L) || !std::isfinite(h[i])) {
            throw_status(Status::NumericFailure, "non-positive canonical interval");
        }
        slope[i] = (static_cast<long double>(knots[i + 1].y) -
                    static_cast<long double>(knots[i].y)) /
                   h[i];
    }

    if (mode == BoundaryMode::Natural) {
        if (count <= 2) {
            return c;
        }
        const std::size_t interior = count - 2;
        WideVector lower(interior, 0.0L);
        WideVector diagonal(interior, 0.0L);
        WideVector upper(interior, 0.0L);
        WideVector rhs(interior, 0.0L);
        for (std::size_t r = 0; r < interior; ++r) {
            const std::size_t i = r + 1;
            lower[r] = (r == 0) ? 0.0L : h[i - 1];
            diagonal[r] = 2.0L * (h[i - 1] + h[i]);
            upper[r] = (r + 1 == interior) ? 0.0L : h[i];
            rhs[r] = 3.0L * (slope[i] - slope[i - 1]);
        }
        thomas_solve(lower, diagonal, upper, rhs);
        for (std::size_t r = 0; r < interior; ++r) {
            c[r + 1] = rhs[r];
        }
        return c;
    }

    const long double left = static_cast<long double>(left_derivative);
    const long double right = static_cast<long double>(right_derivative);
    WideVector lower(count, 0.0L);
    WideVector diagonal(count, 0.0L);
    WideVector upper(count, 0.0L);
    WideVector rhs(count, 0.0L);
    diagonal[0] = 2.0L * h[0];
    upper[0] = h[0];
    rhs[0] = 3.0L * (slope[0] - left);
    for (std::size_t i = 1; i + 1 < count; ++i) {
        lower[i] = h[i - 1];
        diagonal[i] = 2.0L * (h[i - 1] + h[i]);
        upper[i] = h[i];
        rhs[i] = 3.0L * (slope[i] - slope[i - 1]);
    }
    const std::size_t last = count - 1;
    lower[last] = h[last - 1];
    diagonal[last] = 2.0L * h[last - 1];
    rhs[last] = 3.0L * (right - slope[last - 1]);
    thomas_solve(lower, diagonal, upper, rhs);
    return rhs;
}

}  // namespace

Error::Error(Status status, const std::string& message)
    : std::runtime_error(message), status_(status) {}

const char* status_message(Status status) noexcept {
    switch (status) {
        case Status::Ok: return "ok";
        case Status::EmptyInput: return "empty input";
        case Status::TooFewPoints: return "too few distinct control points";
        case Status::InvalidArgument: return "invalid argument";
        case Status::NonFiniteInput: return "non-finite input";
        case Status::UnsortedControlPoints: return "control points are not nondecreasing";
        case Status::ConflictingDuplicate: return "duplicate x has a different y";
        case Status::NumericFailure: return "numeric construction failure";
        case Status::OutOfMemory: return "out of memory";
        case Status::BadSerialization: return "bad serialization";
        case Status::IdentityMismatch: return "spline identity mismatch";
        case Status::InvalidState: return "invalid spline state";
    }
    return "unknown status";
}

const char* version() noexcept {
    return "cubic-spline/1.0";
}

Spline Spline::build(const std::vector<Point>& points,
                     const BuildOptions& options) {
    try {
        if (points.empty()) {
            throw_status(Status::EmptyInput, "at least two control points are required");
        }
        if (points.size() < 2) {
            throw_status(Status::TooFewPoints, "at least two control points are required");
        }
        if (points.size() > kMaxControls) {
            throw_status(Status::InvalidArgument, "control point count exceeds uint32 range");
        }
        if (options.mode != BoundaryMode::Natural &&
            options.mode != BoundaryMode::Clamped) {
            throw_status(Status::InvalidArgument, "unknown boundary mode");
        }
        if (!std::isfinite(options.left_derivative) ||
            !std::isfinite(options.right_derivative)) {
            throw_status(Status::NonFiniteInput, "boundary derivatives must be finite");
        }

        auto impl = std::make_shared<Impl>();
        impl->mode = options.mode;
        impl->left_derivative = options.left_derivative;
        impl->right_derivative = options.right_derivative;
        impl->control_x.reserve(points.size());
        impl->control_y.reserve(points.size());
        impl->knots.reserve(points.size());
        impl->intervals.reserve(points.size() - 1);
        std::vector<std::uint32_t> canonical(points.size(), 0);

        for (std::size_t i = 0; i < points.size(); ++i) {
            const Point& point = points[i];
            if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
                throw_status(Status::NonFiniteInput,
                             "control point coordinates must be finite");
            }
            impl->control_x.push_back(point.x);
            impl->control_y.push_back(point.y);
            if (i == 0) {
                impl->knots.push_back(
                    detail::Knot{point.x, point.y, 0U, 0U});
                canonical[0] = 0U;
                continue;
            }
            const detail::Knot& previous = impl->knots.back();
            if (point.x < previous.x) {
                throw_status(Status::UnsortedControlPoints,
                             "control x values must be nondecreasing");
            }
            if (point.x == previous.x) {
                if (point.y != previous.y) {
                    throw_status(Status::ConflictingDuplicate,
                                 "duplicate control x values must have equal y");
                }
                const std::uint32_t knot_index =
                    static_cast<std::uint32_t>(impl->knots.size() - 1);
                detail::Knot& knot = impl->knots.back();
                const bool first_duplicate = knot.last_control == knot.first_control;
                knot.last_control = static_cast<std::uint32_t>(i);
                if (first_duplicate) {
                    ++impl->duplicate_groups;
                }
                canonical[i] = knot_index;
            } else {
                const std::uint32_t knot_index =
                    static_cast<std::uint32_t>(impl->knots.size());
                impl->knots.push_back(detail::Knot{
                    point.x, point.y, static_cast<std::uint32_t>(i),
                    static_cast<std::uint32_t>(i)});
                canonical[i] = knot_index;
            }
        }

        if (impl->knots.size() < 2) {
            throw_status(Status::TooFewPoints,
                         "at least two distinct x values are required");
        }

        impl->intervals.resize(points.size() - 1);
        impl->empty_intervals.reserve(impl->duplicate_groups);
        for (std::size_t i = 0; i + 1 < points.size(); ++i) {
            IntervalInfo& info = impl->intervals[i];
            info.index = static_cast<std::uint32_t>(i);
            info.left_node = static_cast<std::uint32_t>(i);
            info.right_node = static_cast<std::uint32_t>(i + 1);
            info.x0 = impl->control_x[i];
            info.x1 = impl->control_x[i + 1];
            if (info.x0 == info.x1) {
                info.state = IntervalState::Empty;
                info.segment_index = kNoIndex;
                impl->empty_intervals.push_back(static_cast<std::uint32_t>(i));
            } else {
                info.state = IntervalState::Active;
                info.segment_index = canonical[i];
            }
        }

        const std::size_t knot_count = impl->knots.size();
        WideVector curvature = second_derivatives(
            impl->knots, impl->mode, impl->left_derivative,
            impl->right_derivative);
        impl->segments.resize(knot_count - 1);
        for (std::size_t j = 0; j + 1 < knot_count; ++j) {
            const long double h =
                static_cast<long double>(impl->knots[j + 1].x) -
                static_cast<long double>(impl->knots[j].x);
            const long double slope =
                (static_cast<long double>(impl->knots[j + 1].y) -
                 static_cast<long double>(impl->knots[j].y)) / h;
            const long double b =
                slope - h * (2.0L * curvature[j] + curvature[j + 1]) / 3.0L;
            const long double d =
                (curvature[j + 1] - curvature[j]) / (3.0L * h);
            double high = 0.0;
            double low = 0.0;
            split_long_double(b, high, low);
            const bool b_finite = std::isfinite(high);
            split_long_double(curvature[j], high, low);
            const bool c_finite = std::isfinite(high);
            split_long_double(d, high, low);
            const bool d_finite = std::isfinite(high);
            if (!b_finite || !c_finite || !d_finite) {
                throw_status(Status::NumericFailure,
                             "spline coefficients exceed double range");
            }
            impl->segments[j].b = normalize_long_double(b);
            impl->segments[j].c = normalize_long_double(curvature[j]);
            impl->segments[j].d = normalize_long_double(d);
            impl->segments[j].logical_interval = impl->knots[j].last_control;
        }

        impl->identity = detail::compute_identity(
            impl->mode, impl->left_derivative, impl->right_derivative,
            impl->control_x, impl->control_y, impl->knots, impl->segments);
        return Spline(std::move(impl));
    } catch (const std::bad_alloc&) {
        throw Error(Status::OutOfMemory, "allocation failed while building spline");
    }
}

Identity Spline::identity() const noexcept {
    return impl_ ? impl_->identity : Identity{};
}

std::size_t Spline::control_count() const noexcept {
    return impl_ ? impl_->control_x.size() : 0U;
}

std::size_t Spline::knot_count() const noexcept {
    return impl_ ? impl_->knots.size() : 0U;
}

std::size_t Spline::segment_count() const noexcept {
    return impl_ ? impl_->segments.size() : 0U;
}

std::size_t Spline::interval_count() const noexcept {
    return impl_ ? impl_->intervals.size() : 0U;
}

std::size_t Spline::empty_interval_count() const noexcept {
    return impl_ ? impl_->empty_intervals.size() : 0U;
}

std::size_t Spline::duplicate_group_count() const noexcept {
    return impl_ ? impl_->duplicate_groups : 0U;
}

BoundaryMode Spline::boundary_mode() const noexcept {
    return impl_ ? impl_->mode : BoundaryMode::Natural;
}

double Spline::domain_start() const noexcept {
    return impl_ ? impl_->knots.front().x : std::numeric_limits<double>::quiet_NaN();
}

double Spline::domain_end() const noexcept {
    return impl_ ? impl_->knots.back().x : std::numeric_limits<double>::quiet_NaN();
}

IntervalInfo Spline::interval(std::size_t index) const {
    if (!impl_) {
        throw Error(Status::InvalidState, "cannot inspect an invalid spline");
    }
    if (index >= impl_->intervals.size()) {
        throw Error(Status::InvalidArgument, "interval index out of range");
    }
    return impl_->intervals[index];
}

std::vector<std::uint32_t> Spline::empty_intervals() const {
    return impl_ ? impl_->empty_intervals : std::vector<std::uint32_t>{};
}

QueryResult Spline::evaluate(double x) const noexcept {
    if (!impl_) {
        return outside_result();
    }
    return query_impl(*impl_, x);
}

void Spline::evaluate_many(const double* x, std::size_t count,
                           QueryResult* out) const noexcept {
    if (count == 0) {
        return;
    }
    if (x == nullptr || out == nullptr) {
        return;
    }
    if (!impl_) {
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = outside_result();
        }
        return;
    }
    const Impl& impl = *impl_;
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = query_impl(impl, x[i]);
    }
}

std::size_t Spline::storage_bytes() const noexcept {
    if (!impl_) {
        return 0U;
    }
    return sizeof(Impl) +
           impl_->control_x.capacity() * sizeof(double) +
           impl_->control_y.capacity() * sizeof(double) +
           impl_->knots.capacity() * sizeof(detail::Knot) +
           impl_->segments.capacity() * sizeof(detail::Segment) +
           impl_->intervals.capacity() * sizeof(IntervalInfo) +
           impl_->empty_intervals.capacity() * sizeof(std::uint32_t);
}

std::vector<std::uint8_t> Spline::serialize() const {
    if (!impl_) {
        throw Error(Status::InvalidState, "cannot serialize an invalid spline");
    }
    const std::size_t control_count = impl_->control_x.size();
    const std::size_t knot_count = impl_->knots.size();
    const std::size_t segment_count = impl_->segments.size();
    Bytes payload;
    payload.reserve(44U + 16U * control_count + 24U * knot_count +
                    52U * segment_count);
    append_u32(payload, kFormatVersion);
    append_u32(payload, kSerializedFlagAscending |
                            kSerializedFlagHasCoefficients);
    append_u32(payload, static_cast<std::uint32_t>(impl_->mode));
    append_u32(payload, static_cast<std::uint32_t>(control_count));
    append_u32(payload, static_cast<std::uint32_t>(knot_count));
    append_u32(payload, static_cast<std::uint32_t>(segment_count));
    append_u32(payload, 0U);
    append_double(payload, impl_->left_derivative);
    append_double(payload, impl_->right_derivative);
    for (std::size_t i = 0; i < control_count; ++i) {
        append_double(payload, impl_->control_x[i]);
        append_double(payload, impl_->control_y[i]);
    }
    for (const detail::Knot& knot : impl_->knots) {
        append_double(payload, knot.x);
        append_double(payload, knot.y);
        append_u32(payload, knot.first_control);
        append_u32(payload, knot.last_control);
    }
    for (const detail::Segment& segment : impl_->segments) {
        double high = 0.0;
        double low = 0.0;
        split_long_double(segment.b, high, low);
        append_double(payload, high);
        append_double(payload, low);
        split_long_double(segment.c, high, low);
        append_double(payload, high);
        append_double(payload, low);
        split_long_double(segment.d, high, low);
        append_double(payload, high);
        append_double(payload, low);
        append_u32(payload, segment.logical_interval);
    }

    Bytes output(kHeaderBytes, 0U);
    std::memcpy(output.data(), kMagic, sizeof(kMagic));
    const std::uint32_t flags =
        kSerializedFlagAscending | kSerializedFlagHasCoefficients;
    write_u32(output, 8, kFormatVersion);
    write_u32(output, 12, kHeaderBytes);
    write_u32(output, 16, kEndianMarker);
    write_u32(output, 20, flags);
    write_u32(output, 24, static_cast<std::uint32_t>(impl_->mode));
    write_u64(output, 32, control_count);
    write_u64(output, 40, knot_count);
    write_u64(output, 48, segment_count);
    write_u64(output, 56, payload.size());
    write_u64(output, 64, impl_->identity.hi);
    write_u64(output, 72, impl_->identity.lo);
    write_u64(output, 80, checksum(payload.data(), payload.size()));
    write_u64(output, 88, bits(impl_->left_derivative));
    write_u64(output, 96, bits(impl_->right_derivative));
    write_u32(output, 104, kEndianMarker);
    output.insert(output.end(), payload.begin(), payload.end());
    return output;
}

Spline Spline::deserialize(const std::vector<std::uint8_t>& data) {
    return deserialize(data.data(), data.size());
}

Spline Spline::deserialize(const std::uint8_t* data, std::size_t size) {
    try {
        auto bad = [](const char* message) {
            throw Error(Status::BadSerialization, message);
        };
        if (data == nullptr || size < kHeaderBytes) {
            bad("serialized spline is shorter than its header");
        }
        if (std::memcmp(data, kMagic, sizeof(kMagic)) != 0 ||
            load_u32(data + 8) != kFormatVersion ||
            load_u32(data + 12) != kHeaderBytes ||
            load_u32(data + 16) != kEndianMarker ||
            load_u32(data + 104) != kEndianMarker) {
            bad("serialized spline header is invalid");
        }
        if (load_u32(data + 28) != 0U) {
            bad("serialized spline header reserved field is nonzero");
        }
        for (std::size_t offset = 108; offset < kHeaderBytes; ++offset) {
            if (data[offset] != 0U) {
                bad("serialized spline header reserved bytes are nonzero");
            }
        }
        const std::uint32_t flags = load_u32(data + 20);
        const std::uint32_t required_flags =
            kSerializedFlagAscending | kSerializedFlagHasCoefficients;
        if (flags != required_flags) {
            throw Error(Status::IdentityMismatch,
                        "serialized spline flags are not canonical");
        }
        const std::uint64_t payload_bytes = load_u64(data + 56);
        if (payload_bytes != size - kHeaderBytes) {
            bad("serialized payload length does not match its header");
        }
        const std::uint8_t* payload = data + kHeaderBytes;
        if (checksum(payload, static_cast<std::size_t>(payload_bytes)) !=
            load_u64(data + 80)) {
            bad("serialized payload checksum mismatch");
        }

        Reader reader(payload, static_cast<std::size_t>(payload_bytes));
        if (reader.u32() != kFormatVersion || reader.u32() != flags) {
            bad("serialized payload version or flags mismatch");
        }
        const std::uint32_t mode_value = reader.u32();
        const std::uint64_t control_count = reader.u32();
        const std::uint64_t knot_count = reader.u32();
        const std::uint64_t segment_count = reader.u32();
        if (reader.u32() != 0U) {
            bad("serialized payload reserved field is nonzero");
        }
        if (mode_value > static_cast<std::uint32_t>(BoundaryMode::Clamped)) {
            bad("serialized boundary mode is invalid");
        }
        if (control_count < 2 || control_count > kMaxControls ||
            knot_count < 2 || knot_count > control_count ||
            segment_count != knot_count - 1 ||
            control_count != load_u64(data + 32) ||
            knot_count != load_u64(data + 40) ||
            segment_count != load_u64(data + 48) ||
            mode_value != load_u32(data + 24)) {
            bad("serialized counts are inconsistent");
        }
        const double left_derivative = reader.real();
        const double right_derivative = reader.real();
        if (!std::isfinite(left_derivative) ||
            !std::isfinite(right_derivative) ||
            bits(left_derivative) != load_u64(data + 88) ||
            bits(right_derivative) != load_u64(data + 96)) {
            bad("serialized boundary derivatives are inconsistent");
        }
        const std::uint64_t expected_remaining =
            16U * control_count + 24U * knot_count + 52U * segment_count;
        if (reader.remaining() != expected_remaining) {
            bad("serialized payload has the wrong array lengths");
        }

        auto impl = std::make_shared<Impl>();
        impl->mode = static_cast<BoundaryMode>(mode_value);
        impl->left_derivative = left_derivative;
        impl->right_derivative = right_derivative;
        impl->control_x.resize(static_cast<std::size_t>(control_count));
        impl->control_y.resize(static_cast<std::size_t>(control_count));
        impl->knots.resize(static_cast<std::size_t>(knot_count));
        impl->segments.resize(static_cast<std::size_t>(segment_count));
        for (std::size_t i = 0; i < impl->control_x.size(); ++i) {
            impl->control_x[i] = reader.real();
            impl->control_y[i] = reader.real();
        }
        for (detail::Knot& knot : impl->knots) {
            knot.x = reader.real();
            knot.y = reader.real();
            knot.first_control = reader.u32();
            knot.last_control = reader.u32();
        }
        for (detail::Segment& segment : impl->segments) {
            const double b_high = reader.real();
            const double b_low = reader.real();
            const double c_high = reader.real();
            const double c_low = reader.real();
            const double d_high = reader.real();
            const double d_low = reader.real();
            segment.logical_interval = reader.u32();
            segment.b = join_long_double(b_high, b_low);
            segment.c = join_long_double(c_high, c_low);
            segment.d = join_long_double(d_high, d_low);
            double split_high = 0.0;
            double split_low = 0.0;
            split_long_double(segment.b, split_high, split_low);
            const bool b_ok = bits(split_high) == bits(b_high) &&
                              bits(split_low) == bits(b_low);
            split_long_double(segment.c, split_high, split_low);
            const bool c_ok = bits(split_high) == bits(c_high) &&
                              bits(split_low) == bits(c_low);
            split_long_double(segment.d, split_high, split_low);
            const bool d_ok = bits(split_high) == bits(d_high) &&
                              bits(split_low) == bits(d_low);
            if (!b_ok || !c_ok || !d_ok) {
                throw Error(Status::IdentityMismatch,
                            "serialized coefficient expansion is not canonical");
            }
        }
        if (!reader.at_end()) {
            bad("serialized payload has trailing data");
        }

        auto canonical = std::vector<std::uint32_t>(
            static_cast<std::size_t>(control_count), 0U);
        std::vector<detail::Knot> expected_knots;
        expected_knots.reserve(static_cast<std::size_t>(control_count));
        for (std::size_t i = 0; i < impl->control_x.size(); ++i) {
            const double x = impl->control_x[i];
            const double y = impl->control_y[i];
            if (!std::isfinite(x) || !std::isfinite(y)) {
                bad("serialized control point is not finite");
            }
            if (i == 0) {
                expected_knots.push_back(detail::Knot{
                    x, y, 0U, 0U});
                canonical[0] = 0U;
                continue;
            }
            if (x < impl->control_x[i - 1]) {
                throw Error(Status::IdentityMismatch,
                            "serialized control order is not canonical ascending");
            }
            if (x == impl->control_x[i - 1]) {
                if (y != impl->control_y[i - 1]) {
                    throw Error(Status::IdentityMismatch,
                                "serialized duplicate controls disagree");
                }
                expected_knots.back().last_control =
                    static_cast<std::uint32_t>(i);
                canonical[i] =
                    static_cast<std::uint32_t>(expected_knots.size() - 1);
            } else {
                expected_knots.push_back(detail::Knot{
                    x, y, static_cast<std::uint32_t>(i),
                    static_cast<std::uint32_t>(i)});
                canonical[i] =
                    static_cast<std::uint32_t>(expected_knots.size() - 1);
            }
        }
        if (expected_knots.size() != impl->knots.size()) {
            throw Error(Status::IdentityMismatch,
                        "serialized knot identity disagrees with controls");
        }
        for (std::size_t j = 0; j < impl->knots.size(); ++j) {
            const detail::Knot& actual = impl->knots[j];
            const detail::Knot& expected = expected_knots[j];
            if (bits(actual.x) != bits(expected.x) ||
                bits(actual.y) != bits(expected.y) ||
                actual.first_control != expected.first_control ||
                actual.last_control != expected.last_control) {
                throw Error(Status::IdentityMismatch,
                            "serialized knot metadata has drifted");
            }
        }
        for (std::size_t j = 0; j < impl->segments.size(); ++j) {
            const detail::Segment& segment = impl->segments[j];
            double high = 0.0;
            double low = 0.0;
            split_long_double(segment.b, high, low);
            const bool b_finite = std::isfinite(high);
            split_long_double(segment.c, high, low);
            const bool c_finite = std::isfinite(high);
            split_long_double(segment.d, high, low);
            const bool d_finite = std::isfinite(high);
            if (!b_finite || !c_finite || !d_finite ||
                segment.logical_interval != impl->knots[j].last_control) {
                throw Error(Status::IdentityMismatch,
                            "serialized segment coefficients have drifted");
            }
        }

        impl->intervals.resize(static_cast<std::size_t>(control_count) - 1U);
        impl->empty_intervals.reserve(static_cast<std::size_t>(control_count));
        for (std::size_t i = 0; i + 1 < impl->control_x.size(); ++i) {
            IntervalInfo& info = impl->intervals[i];
            info.index = static_cast<std::uint32_t>(i);
            info.left_node = static_cast<std::uint32_t>(i);
            info.right_node = static_cast<std::uint32_t>(i + 1);
            info.x0 = impl->control_x[i];
            info.x1 = impl->control_x[i + 1];
            if (info.x0 == info.x1) {
                info.state = IntervalState::Empty;
                info.segment_index = kNoIndex;
                impl->empty_intervals.push_back(static_cast<std::uint32_t>(i));
            } else {
                info.state = IntervalState::Active;
                info.segment_index = canonical[i];
            }
        }
        for (const detail::Knot& knot : impl->knots) {
            if (knot.last_control != knot.first_control) {
                ++impl->duplicate_groups;
            }
        }
        impl->identity = detail::compute_identity(
            impl->mode, impl->left_derivative, impl->right_derivative,
            impl->control_x, impl->control_y, impl->knots, impl->segments);
        if (impl->identity.hi != load_u64(data + 64) ||
            impl->identity.lo != load_u64(data + 72)) {
            throw Error(Status::IdentityMismatch,
                        "restored spline identity does not match its fingerprint");
        }
        return Spline(std::move(impl));
    } catch (const std::bad_alloc&) {
        throw Error(Status::OutOfMemory,
                    "allocation failed while restoring spline");
    }
}

}  // namespace cspline
