#include "cubic_spline.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

bool close(double actual, double expected, double tolerance = 1e-12) {
    return std::abs(actual - expected) <= tolerance;
}

}  // namespace

int main() {
    const std::vector<cspline::Point> simple = {
        {0.0, 0.0}, {1.0, 1.0}, {2.0, 0.0}};
    const cspline::Spline spline = cspline::Spline::build(simple);
    check(spline.valid(), "natural spline builds");
    check(spline.control_count() == 3, "control count");
    check(spline.knot_count() == 3, "knot count");
    check(spline.segment_count() == 2, "segment count");
    check(close(spline.evaluate(0.0).value, 0.0), "left value");
    check(close(spline.evaluate(0.5).value, 0.6875), "interior value");
    check(close(spline.evaluate(1.0).value, 1.0), "knot value");
    check(close(spline.evaluate(0.0).derivative, 1.5), "left derivative");
    check(close(spline.evaluate(1.0).derivative, 0.0), "knot derivative");
    check(spline.evaluate(1.0).state == cspline::QueryState::AtKnot,
          "knot state");
    check(spline.evaluate(-1.0).state == cspline::QueryState::Outside,
          "outside state");

    const std::vector<cspline::Point> repeated = {
        {0.0, 0.0}, {0.0, 0.0}, {1.0, 2.0},
        {1.0, 2.0}, {1.0, 2.0}, {2.0, -1.0}};
    const cspline::Spline duplicates = cspline::Spline::build(repeated);
    check(duplicates.control_count() == 6, "duplicate controls retained");
    check(duplicates.knot_count() == 3, "duplicates collapse to knots");
    check(duplicates.interval_count() == 5, "logical intervals retained");
    check(duplicates.empty_interval_count() == 3, "empty intervals counted");
    check(duplicates.duplicate_group_count() == 2, "duplicate groups counted");
    const std::vector<std::uint32_t> empties = duplicates.empty_intervals();
    check(empties.size() == 3 && empties[0] == 0 && empties[1] == 2 &&
              empties[2] == 3,
          "empty interval indices");
    for (std::uint32_t index : empties) {
        const cspline::IntervalInfo info = duplicates.interval(index);
        check(info.state == cspline::IntervalState::Empty,
              "empty interval state");
        check(info.segment_index == std::numeric_limits<std::uint32_t>::max(),
              "empty interval has no segment");
    }
    const cspline::QueryResult at_duplicate = duplicates.evaluate(1.0);
    check(at_duplicate.state == cspline::QueryState::AtKnot,
          "duplicate knot state");
    check(at_duplicate.interval_state == cspline::IntervalState::Active,
          "query never borrows empty interval");
    check(at_duplicate.interval_index == 4, "right active interval ownership");

    const cspline::BuildOptions clamped{
        cspline::BoundaryMode::Clamped, 3.0, -2.0};
    const cspline::Spline clamped_spline =
        cspline::Spline::build(simple, clamped);
    check(close(clamped_spline.evaluate(0.0).derivative, 3.0),
          "clamped left derivative");
    check(close(clamped_spline.evaluate(2.0).derivative, -2.0),
          "clamped right derivative");

    bool rejected_conflict = false;
    try {
        cspline::Spline::build({{0.0, 0.0}, {1.0, 1.0}, {1.0, 2.0}});
    } catch (const cspline::Error& error) {
        rejected_conflict = error.status() == cspline::Status::ConflictingDuplicate;
    }
    check(rejected_conflict, "conflicting duplicate rejected");

    bool rejected_order = false;
    try {
        cspline::Spline::build({{1.0, 0.0}, {0.0, 1.0}});
    } catch (const cspline::Error& error) {
        rejected_order = error.status() == cspline::Status::UnsortedControlPoints;
    }
    check(rejected_order, "reversed controls rejected");

    const std::vector<std::uint8_t> serialized = duplicates.serialize();
    const cspline::Spline restored =
        cspline::Spline::deserialize(serialized.data(), serialized.size());
    check(restored.identity() == duplicates.identity(), "restore identity");
    check(restored.empty_intervals() == duplicates.empty_intervals(),
          "restore empty intervals");
    check(restored.evaluate(1.0).derivative ==
              duplicates.evaluate(1.0).derivative,
          "restore derivative bits");

    std::vector<std::uint8_t> damaged = serialized;
    damaged[128] ^= 0x40;
    bool rejected_corruption = false;
    try {
        cspline::Spline::deserialize(damaged.data(), damaged.size());
    } catch (const cspline::Error&) {
        rejected_corruption = true;
    }
    check(rejected_corruption, "corrupt payload rejected");

    const std::size_t before = duplicates.storage_bytes();
    std::vector<double> queries(10000);
    for (std::size_t i = 0; i < queries.size(); ++i) {
        queries[i] = 2.0 * static_cast<double>(i) /
                     static_cast<double>(queries.size());
    }
    std::vector<cspline::QueryResult> output(queries.size());
    duplicates.evaluate_many(queries.data(), queries.size(), output.data());
    check(duplicates.storage_bytes() == before,
          "query count does not change storage");

    if (failures != 0) {
        std::fprintf(stderr, "%d native checks failed\n", failures);
        return 1;
    }
    std::printf("native cubic spline checks passed\n");
    return 0;
}
