#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace cspline {

enum class Status : int {
    Ok = 0,
    EmptyInput = 1,
    TooFewPoints = 2,
    InvalidArgument = 3,
    NonFiniteInput = 4,
    UnsortedControlPoints = 5,
    ConflictingDuplicate = 6,
    NumericFailure = 7,
    OutOfMemory = 8,
    BadSerialization = 9,
    IdentityMismatch = 10,
    InvalidState = 11,
};

enum class BoundaryMode : std::uint8_t {
    Natural = 0,
    Clamped = 1,
};

enum class IntervalState : std::uint8_t {
    Active = 0,
    Empty = 1,
    None = 255,
};

enum class QueryState : std::uint8_t {
    Inside = 0,
    LeftBoundary = 1,
    AtKnot = 2,
    RightBoundary = 3,
    Outside = 4,
};

struct Point {
    double x = 0.0;
    double y = 0.0;
};

struct BuildOptions {
    BoundaryMode mode = BoundaryMode::Natural;
    double left_derivative = 0.0;
    double right_derivative = 0.0;
};

struct QueryResult {
    double value = 0.0;
    double derivative = 0.0;
    std::uint32_t left_node = 0;
    std::uint32_t right_node = 0;
    std::uint32_t interval_index = 0;
    std::uint32_t segment_index = 0;
    IntervalState interval_state = IntervalState::None;
    QueryState state = QueryState::Outside;
};

struct IntervalInfo {
    std::uint32_t index = 0;
    std::uint32_t left_node = 0;
    std::uint32_t right_node = 0;
    std::uint32_t segment_index = 0;
    double x0 = 0.0;
    double x1 = 0.0;
    IntervalState state = IntervalState::Empty;
};

struct Identity {
    std::uint64_t hi = 0;
    std::uint64_t lo = 0;

    friend bool operator==(const Identity& lhs, const Identity& rhs) noexcept {
        return lhs.hi == rhs.hi && lhs.lo == rhs.lo;
    }
    friend bool operator!=(const Identity& lhs, const Identity& rhs) noexcept {
        return !(lhs == rhs);
    }
};

class Error : public std::runtime_error {
public:
    Error(Status status, const std::string& message);
    Status status() const noexcept { return status_; }

private:
    Status status_;
};

class Spline {
public:
    struct Impl;

    Spline() = default;

    static Spline build(const std::vector<Point>& points,
                        const BuildOptions& options = {});

    bool valid() const noexcept { return static_cast<bool>(impl_); }
    Identity identity() const noexcept;

    QueryResult evaluate(double x) const noexcept;
    void evaluate_many(const double* x, std::size_t count,
                       QueryResult* out) const noexcept;

    std::size_t control_count() const noexcept;
    std::size_t knot_count() const noexcept;
    std::size_t segment_count() const noexcept;
    std::size_t interval_count() const noexcept;
    std::size_t empty_interval_count() const noexcept;
    std::size_t duplicate_group_count() const noexcept;
    BoundaryMode boundary_mode() const noexcept;
    double domain_start() const noexcept;
    double domain_end() const noexcept;

    IntervalInfo interval(std::size_t index) const;
    std::vector<std::uint32_t> empty_intervals() const;

    std::size_t storage_bytes() const noexcept;

    std::vector<std::uint8_t> serialize() const;
    static Spline deserialize(const std::uint8_t* data, std::size_t size);
    static Spline deserialize(const std::vector<std::uint8_t>& data);

private:
    explicit Spline(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}

    std::shared_ptr<const Impl> impl_;
};

const char* status_message(Status status) noexcept;
const char* version() noexcept;

}  // namespace cspline
