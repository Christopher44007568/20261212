#include "cidr_json.h"
#include "cidr_rules.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <sys/resource.h>
#include <string>
#include <vector>

using namespace cidr;
using cidr::json::Value;

namespace {

struct Options {
    size_t rule_count = 200000;
    size_t query_count = 20000000;
    uint64_t seed = 20261212;
    int repeats = 3;
    std::string mode = "mixed";
    std::string output;
    bool verify = false;
    double require_qps = 0.0;
};

struct ReferenceRule {
    std::string id;
    uint32_t network;
    int prefix_length;
    int64_t version;
    uint64_t sequence;
};

struct GeneratedWorkload {
    std::vector<RuleSpec> specs;
    std::vector<ReferenceRule> reference_rules;
    std::vector<uint32_t> queries;
    std::string rule_text;
};

uint32_t mask_for(int length) {
    return length == 0 ? 0 : UINT32_MAX << (32 - length);
}

int64_t version_for(size_t index) {
    return static_cast<int64_t>((index % 7) + 1);
}

std::string rule_id_for(size_t index) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "R%08zu", index);
    return buffer;
}

void append_rule_text(std::string& text, const std::string& id, uint32_t network,
                      int length, int64_t version) {
    char buffer[192];
    int written = std::snprintf(
        buffer, sizeof(buffer), "%s %u.%u.%u.%u/%d v%lld\n", id.c_str(),
        (network >> 24) & 0xffu, (network >> 16) & 0xffu,
        (network >> 8) & 0xffu, network & 0xffu, length,
        static_cast<long long>(version));
    if (written > 0) text.append(buffer, static_cast<size_t>(written));
}

GeneratedWorkload generate_workload(const Options& options, uint64_t seed_offset) {
    GeneratedWorkload workload;
    std::mt19937_64 rng(options.seed + seed_offset);
    workload.specs.reserve(options.rule_count);
    workload.reference_rules.reserve(options.rule_count);
    workload.rule_text.reserve(options.rule_count * 36);

    const uint32_t tail_address = (203u << 24) | (0u << 16) | (113u << 8) | 42u;

    for (size_t i = 0; i < options.rule_count; ++i) {
        int length;
        uint32_t address = static_cast<uint32_t>(rng());

        if (options.mode == "hosts") {
            length = 32;
        } else if (options.mode == "duplicates") {
            length = static_cast<int>(i % 33);
            address = 0x0a000000u;  // Nested 10/0..10/32 prefixes.
        } else if (options.mode == "tail") {
            if (i + 1 == options.rule_count) {
                length = 32;
                address = tail_address;
            } else {
                const int bucket = static_cast<int>(i % 10);
                if (bucket < 2) length = 0;
                else if (bucket < 4) length = 8;
                else if (bucket < 6) length = 16;
                else if (bucket < 8) length = 24;
                else length = 32;
            }
        } else {
            const int bucket = static_cast<int>(i % 10);
            if (bucket < 2) length = 0;
            else if (bucket < 4) length = 8;
            else if (bucket < 6) length = 16;
            else if (bucket < 8) length = 24;
            else length = 32;
        }

        const uint32_t network = address & mask_for(length);
        const std::string id = rule_id_for(i);
        const int64_t version = version_for(i);

        RuleSpec spec;
        spec.id = id;
        spec.prefix = [&] {
            char buffer[64];
            std::snprintf(buffer, sizeof(buffer), "%u.%u.%u.%u/%d",
                          (network >> 24) & 0xffu, (network >> 16) & 0xffu,
                          (network >> 8) & 0xffu, network & 0xffu, length);
            return std::string(buffer);
        }();
        spec.version = version;
        spec.id_is_numeric = false;
        spec.source_index = i;
        workload.specs.push_back(std::move(spec));

        workload.reference_rules.push_back(
            ReferenceRule{id, network, length, version, i + 1});
        append_rule_text(workload.rule_text, id, network, length, version);
    }

    workload.queries.resize(options.query_count);
    for (size_t i = 0; i < options.query_count; ++i) {
        workload.queries[i] = static_cast<uint32_t>(rng());
    }
    if (options.mode == "tail" && options.query_count > 0) {
        workload.queries[options.query_count / 2] = tail_address;
        workload.queries[options.query_count - 1] = tail_address;
    }
    return workload;
}

bool reference_better(const ReferenceRule& left, const ReferenceRule& right) {
    if (left.prefix_length != right.prefix_length) {
        return left.prefix_length > right.prefix_length;
    }
    if (left.version != right.version) return left.version > right.version;
    return left.sequence > right.sequence;
}

int reference_lookup(const std::vector<ReferenceRule>& rules, uint32_t address) {
    int best = -1;
    for (int i = 0; i < static_cast<int>(rules.size()); ++i) {
        const ReferenceRule& rule = rules[i];
        if ((address & mask_for(rule.prefix_length)) != rule.network) continue;
        if (best < 0 || reference_better(rules[i], rules[best])) best = i;
    }
    return best;
}

uint64_t run_timed_queries(const RuleSet& ruleset, const std::vector<uint32_t>& queries,
                           double& seconds) {
    uint64_t checksum = 0x9e3779b97f4a7c15ULL;
    FastMatch match;

    const auto start = std::chrono::steady_clock::now();
    for (uint32_t address : queries) {
        const bool hit = ruleset.lookup_fast(address, match);
        checksum = checksum * 1000003ULL + static_cast<uint64_t>(match.rule_index + 2);
        checksum ^= static_cast<uint64_t>(match.prefix_length) * 0x9e3779b97f4a7c15ULL;
        checksum += static_cast<uint64_t>(match.rule_version + 1009);
        if (hit && match.rule_id != nullptr) {
            checksum += static_cast<uint64_t>(match.rule_id->size()) * 131ULL;
        }
    }
    const auto finish = std::chrono::steady_clock::now();
    seconds = std::chrono::duration<double>(finish - start).count();
    return checksum;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

Value json_number(double value) {
    return Value::number(value);
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        std::string argument = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + argument);
            return argv[++i];
        };
        if (argument == "--rules" || argument == "-n") options.rule_count = std::stoull(next());
        else if (argument == "--queries" || argument == "-q") options.query_count = std::stoull(next());
        else if (argument == "--seed") options.seed = std::stoull(next());
        else if (argument == "--repeats") options.repeats = std::stoi(next());
        else if (argument == "--mode") options.mode = next();
        else if (argument == "--output" || argument == "-o") options.output = next();
        else if (argument == "--require-qps") options.require_qps = std::stod(next());
        else if (argument == "--verify") options.verify = true;
        else if (argument == "--help" || argument == "-h") {
            std::cout << "cidr-bench [--rules N] [--queries Q] [--seed S] [--repeats R]\n"
                         "          [--mode mixed|hosts|duplicates|tail] [--verify]\n"
                         "          [--require-qps X] [--output report.json]\n";
            return 0;
        } else {
            std::cerr << "unknown argument: " << argument << '\n';
            return 64;
        }
    }
    if (options.repeats < 1) options.repeats = 1;

    const GeneratedWorkload workload = generate_workload(options, 0);
    const auto build_start = std::chrono::steady_clock::now();
    RuleSet ruleset(workload.specs);
    const auto build_finish = std::chrono::steady_clock::now();
    const double build_seconds =
        std::chrono::duration<double>(build_finish - build_start).count();

    // A short warm-up follows the same query path as the measured run.
    double warmup_seconds = 0.0;
    std::vector<uint32_t> warmup_queries(
        workload.queries.begin(),
        workload.queries.begin() + std::min<size_t>(workload.queries.size(), 100000));
    uint64_t warmup_checksum = run_timed_queries(ruleset, warmup_queries, warmup_seconds);
    (void)warmup_checksum;

    std::vector<double> seconds;
    std::vector<double> qps;
    uint64_t checksum = 0;
    for (int repeat = 0; repeat < options.repeats; ++repeat) {
        double elapsed = 0.0;
        checksum = run_timed_queries(ruleset, workload.queries, elapsed);
        seconds.push_back(elapsed);
        qps.push_back(static_cast<double>(options.query_count) / elapsed);
    }

    const RuleSetStats stats = ruleset.stats();
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);

    int verification_checks = 0;
    bool verification_ok = true;
    std::string verification_error;
    if (options.verify) {
        Options verify_options = options;
        verify_options.rule_count = std::min<size_t>(options.rule_count, 4096);
        verify_options.query_count = std::min<size_t>(options.query_count, 20000);
        const GeneratedWorkload verify_workload = generate_workload(verify_options, 0x51a7);
        RuleSet verify_ruleset(verify_workload.specs);
        FastMatch fast;
        for (size_t i = 0; i < verify_workload.queries.size(); ++i) {
            const uint32_t address = verify_workload.queries[i];
            const int expected = reference_lookup(verify_workload.reference_rules, address);
            const bool actual_hit = verify_ruleset.lookup_fast(address, fast);
            const bool expected_hit = expected >= 0;
            ++verification_checks;
            if (actual_hit != expected_hit) {
                verification_ok = false;
                verification_error = "hit presence mismatch at query " + std::to_string(i);
                break;
            }
            if (!expected_hit) continue;
            const ReferenceRule& expected_rule = verify_workload.reference_rules[expected];
            if (fast.rule_id == nullptr || *fast.rule_id != expected_rule.id ||
                fast.prefix_length != expected_rule.prefix_length ||
                fast.rule_version != expected_rule.version) {
                verification_ok = false;
                verification_error = "winner identity/length/version mismatch at query " +
                                     std::to_string(i);
                break;
            }
        }
    }

    std::vector<double> sorted_qps = qps;
    std::sort(sorted_qps.begin(), sorted_qps.end());
    const double median_qps = median(qps);
    const double best_qps = sorted_qps.back();
    const double worst_qps = sorted_qps.front();
    const double index_ratio =
        static_cast<double>(stats.index_bytes) / static_cast<double>(workload.rule_text.size());

    Value report = Value::object_value();
    report.object.emplace_back("schema", Value::string("cidr-bench/v1"));
    report.object.emplace_back("mode", Value::string(options.mode));
    report.object.emplace_back("rules", Value::integer(static_cast<int64_t>(options.rule_count)));
    report.object.emplace_back("queries", Value::integer(static_cast<int64_t>(options.query_count)));
    report.object.emplace_back("seed", Value::integer(static_cast<int64_t>(options.seed)));
    report.object.emplace_back("repeats", Value::integer(options.repeats));
    report.object.emplace_back("build_seconds", json_number(build_seconds));
    report.object.emplace_back("warmup_seconds", json_number(warmup_seconds));
    report.object.emplace_back("seconds", Value::array_value());
    report.object.back().second.array.reserve(seconds.size());
    for (double value : seconds) report.object.back().second.array.push_back(json_number(value));
    report.object.emplace_back("qps", Value::array_value());
    report.object.back().second.array.reserve(qps.size());
    for (double value : qps) report.object.back().second.array.push_back(json_number(value));
    report.object.emplace_back("qps_median", json_number(median_qps));
    report.object.emplace_back("qps_best", json_number(best_qps));
    report.object.emplace_back("qps_worst", json_number(worst_qps));
    report.object.emplace_back("checksum", Value::integer(static_cast<int64_t>(checksum)));
    report.object.emplace_back("rule_text_bytes",
                               Value::integer(static_cast<int64_t>(workload.rule_text.size())));
    report.object.emplace_back("index_bytes",
                               Value::integer(static_cast<int64_t>(stats.index_bytes)));
    report.object.emplace_back("index_capacity_bytes",
                               Value::integer(static_cast<int64_t>(stats.index_capacity_bytes)));
    report.object.emplace_back("index_to_rule_text_ratio", json_number(index_ratio));
    report.object.emplace_back("peak_rss_kib", Value::integer(static_cast<int64_t>(usage.ru_maxrss)));
    report.object.emplace_back("verification_enabled", Value::boolean(options.verify));
    report.object.emplace_back("verification_checks", Value::integer(verification_checks));
    report.object.emplace_back("verification_ok", Value::boolean(verification_ok));
    if (!verification_error.empty()) {
        report.object.emplace_back("verification_error", Value::string(verification_error));
    }
    report.object.emplace_back("gate_qps", json_number(options.require_qps));
    report.object.emplace_back("gate_passed",
                               Value::boolean(options.require_qps <= 0.0 ||
                                              median_qps >= options.require_qps));

    const std::string json = report.dump();
    if (options.output.empty() || options.output == "-") {
        std::cout << json << '\n';
    } else {
        std::ofstream output(options.output, std::ios::binary | std::ios::trunc);
        if (!output) throw std::runtime_error("cannot write benchmark report: " + options.output);
        output << json << '\n';
        std::printf("wrote %s\n", options.output.c_str());
    }
    std::fprintf(stderr,
                 "mode=%s rules=%zu queries=%zu median_qps=%.0f best_qps=%.0f "
                 "index_ratio=%.3f verification=%s\n",
                 options.mode.c_str(), options.rule_count, options.query_count,
                 median_qps, best_qps, index_ratio,
                 verification_ok ? "ok" : "FAILED");
    if (!verification_ok) return 4;
    if (options.require_qps > 0.0 && median_qps < options.require_qps) return 3;
    return 0;
}
