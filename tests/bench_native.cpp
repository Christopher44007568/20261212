#include "cubic_spline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kBatchQueries = 65536;
constexpr std::size_t kBatchVariants = 4;

std::uint64_t splitmix64(std::uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t value = state;
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}

double unit(std::uint64_t& state) {
    return static_cast<double>(splitmix64(state) >> 11U) *
           (1.0 / 9007199254740992.0);
}

std::uint64_t double_bits(double value) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

std::vector<cspline::Point> make_points(std::size_t count) {
    std::vector<cspline::Point> points;
    points.reserve(count);
    std::size_t base = 0;
    while (points.size() < count) {
        const double x = static_cast<double>(base) * 0.001;
        double y = 250.0 * std::sin(0.017 * static_cast<double>(base)) +
                   4.0 * std::cos(0.41 * static_cast<double>(base));
        if (base % 509U == 0U) {
            y += 5000.0;
        }
        if (base % 2731U == 0U) {
            y -= 12000.0;
        }
        points.push_back(cspline::Point{x, y});
        if (base % 97U == 0U && points.size() < count) {
            points.push_back(cspline::Point{x, y});
        }
        ++base;
    }
    return points;
}

void fill_batch(std::vector<double>& queries, std::size_t offset,
                std::size_t count, double start, double span,
                double dense_x, double dense_width, std::size_t knots,
                std::uint64_t& random_state) {
    const double knot_step = span / static_cast<double>(
        std::max<std::size_t>(1, knots - 1));
    for (std::size_t j = 0; j < count; ++j) {
        const std::size_t index = offset + j;
        const double u = unit(random_state);
        double x = 0.0;
        if ((index % 251U) == 0U) {
            x = (index & 1U) ? start : start + span;
        } else if ((index % 53U) == 0U) {
            const auto knot = static_cast<double>(
                splitmix64(random_state) % knots);
            x = start + knot * knot_step;
        } else if ((index % 7U) == 0U) {
            x = dense_x + (u - 0.5) * dense_width;
        } else {
            x = start + u * span;
        }
        queries[offset + j] = std::clamp(x, start, start + span);
    }
}

long resident_kib() {
    FILE* status = std::fopen("/proc/self/status", "r");
    if (status == nullptr) {
        return 0;
    }
    long value = 0;
    char line[256];
    while (std::fgets(line, sizeof(line), status) != nullptr) {
        if (std::sscanf(line, "VmHWM: %ld kB", &value) == 1) {
            break;
        }
    }
    std::fclose(status);
    return value;
}

}  // namespace

int main(int argc, char** argv) {
    std::size_t point_count = 4096;
    std::size_t query_count = 16000000;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--n") == 0 && i + 1 < argc) {
            point_count = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (std::strcmp(argv[i], "--queries") == 0 && i + 1 < argc) {
            query_count = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else {
            std::fprintf(stderr, "usage: %s [--n N] [--queries Q]\n", argv[0]);
            return 2;
        }
    }
    if (point_count < 16 || query_count == 0) {
        std::fprintf(stderr, "n must be >= 16 and queries must be > 0\n");
        return 2;
    }

    const std::vector<cspline::Point> points = make_points(point_count);
    cspline::Spline spline;
    try {
        spline = cspline::Spline::build(points);
    } catch (const cspline::Error& error) {
        std::fprintf(stderr, "build failed: %s\n", error.what());
        return 1;
    }

    const double start = spline.domain_start();
    const double span = spline.domain_end() - start;
    const double dense_x = start + span * 0.371;
    const double dense_width = span * 1e-5;
    const std::size_t batch = std::min(kBatchQueries, query_count);
    const std::size_t variants =
        std::min(kBatchVariants, (query_count + batch - 1) / batch);
    std::vector<double> query_storage(batch * variants);
    std::vector<cspline::QueryResult> out(batch);
    std::uint64_t random_state = 0xd1b54a32d192ed03ULL;
    for (std::size_t variant = 0; variant < variants; ++variant) {
        const std::size_t offset = variant * batch;
        const std::size_t count = std::min(batch, query_count - offset);
        fill_batch(query_storage, offset, count, start, span, dense_x,
                   dense_width, spline.knot_count(), random_state);
    }

    std::size_t warmup = std::min<std::size_t>(1000000, query_count);
    for (std::size_t offset = 0; offset < warmup;) {
        const std::size_t count = std::min(batch, warmup - offset);
        spline.evaluate_many(query_storage.data(), count, out.data());
        offset += count;
    }

    double elapsed = 0.0;
    std::uint64_t checksum = 0;
    std::uint64_t boundary_checks = 0;
    std::uint64_t dense_checks = 0;
    std::uint64_t ownership_checks = 0;
    std::size_t processed = 0;
    std::size_t cursor = 0;
    while (processed < query_count) {
        const std::size_t variant = cursor % variants;
        const std::size_t offset = variant * batch;
        const std::size_t count = std::min(batch, query_count - processed);
        const double* queries = query_storage.data() + offset;
        const auto begin = std::chrono::steady_clock::now();
        spline.evaluate_many(queries, count, out.data());
        const auto finish = std::chrono::steady_clock::now();
        elapsed += std::chrono::duration<double>(finish - begin).count();

        for (std::size_t i = 0; i < count; ++i) {
            const cspline::QueryResult& result = out[i];
            checksum ^= double_bits(result.value) + 0x9e3779b97f4a7c15ULL;
            checksum = (checksum << 7U) | (checksum >> 57U);
            checksum ^= double_bits(result.derivative);
            checksum ^= static_cast<std::uint64_t>(result.left_node) << 17U;
            if (result.state == cspline::QueryState::LeftBoundary ||
                result.state == cspline::QueryState::RightBoundary) {
                ++boundary_checks;
                const double expected =
                    result.state == cspline::QueryState::LeftBoundary
                        ? points.front().y
                        : points.back().y;
                if (std::abs(result.value - expected) > 1e-12 ||
                    !std::isfinite(result.derivative)) {
                    std::fprintf(stderr, "boundary audit failed\n");
                    return 1;
                }
            }
            if (queries[i] >= dense_x - dense_width &&
                queries[i] <= dense_x + dense_width) {
                ++dense_checks;
            }
            if (result.left_node == UINT32_MAX ||
                result.interval_state != cspline::IntervalState::Active) {
                std::fprintf(stderr, "ownership audit failed\n");
                return 1;
            }
            ++ownership_checks;
        }
        processed += count;
        ++cursor;
    }

    const double rate = static_cast<double>(query_count) / elapsed;
    const double bytes_per_control =
        static_cast<double>(spline.storage_bytes()) /
        static_cast<double>(spline.control_count());
    std::printf(
        "{\n"
        "  \"points\": %zu,\n"
        "  \"knots\": %zu,\n"
        "  \"segments\": %zu,\n"
        "  \"duplicate_groups\": %zu,\n"
        "  \"empty_intervals\": %zu,\n"
        "  \"queries\": %zu,\n"
        "  \"batch_queries\": %zu,\n"
        "  \"batch_variants\": %zu,\n"
        "  \"seconds\": %.9f,\n"
        "  \"queries_per_second\": %.3f,\n"
        "  \"storage_bytes\": %zu,\n"
        "  \"bytes_per_control\": %.3f,\n"
        "  \"peak_rss_kib\": %ld,\n"
        "  \"boundary_checks\": %llu,\n"
        "  \"dense_checks\": %llu,\n"
        "  \"ownership_checks\": %llu,\n"
        "  \"checksum\": %llu\n"
        "}\n",
        spline.control_count(), spline.knot_count(), spline.segment_count(),
        spline.duplicate_group_count(), spline.empty_interval_count(),
        query_count, batch, variants, elapsed, rate, spline.storage_bytes(),
        bytes_per_control, resident_kib(),
        static_cast<unsigned long long>(boundary_checks),
        static_cast<unsigned long long>(dense_checks),
        static_cast<unsigned long long>(ownership_checks),
        static_cast<unsigned long long>(checksum));
    return rate >= 10000000.0 ? 0 : 1;
}
