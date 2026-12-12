// Direct benchmark for the same C++ identity reconciliation ABI used by
// paired_binary_audit.native.  Input generation and ctypes marshalling are
// excluded; timed work is identity hashing, side/value verification,
// duplicate masks, shard-independent tallying, and anomaly selection.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "../paired_binary_audit/native/pb_core.h"

namespace {

double now_seconds() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

std::string format_identity(std::size_t index) {
    std::ostringstream out;
    out << "user-" << std::setw(9) << std::setfill('0') << index;
    return out.str();
}

}  // namespace

int main(int argc, char** argv) {
    std::size_t pair_count = 1'000'000;
    int runs = 3;
    int warmup = 1;
    double gate = 1'000'000.0;
    std::string output_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_value = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << arg << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--pairs") pair_count = static_cast<std::size_t>(std::stoull(next_value()));
        else if (arg == "--runs") runs = std::stoi(next_value());
        else if (arg == "--warmup") warmup = std::stoi(next_value());
        else if (arg == "--gate-pairs-per-second") gate = std::stod(next_value());
        else if (arg == "--output") output_path = next_value();
        else {
            std::cerr << "unknown argument: " << arg << "\n";
            return 2;
        }
    }

    std::vector<std::string> identities;
    identities.reserve(pair_count);
    for (std::size_t i = 0; i < pair_count; ++i) identities.push_back(format_identity(i));

    std::mt19937_64 rng(50064);
    std::uniform_int_distribution<int> binary(0, 1);
    std::vector<PbRecordC> records;
    records.reserve(pair_count * 2);
    for (std::size_t i = 0; i < pair_count; ++i) {
        records.push_back({identities[i].c_str(), 0, binary(rng)});
        records.push_back({identities[i].c_str(), 1, binary(rng)});
    }
    std::shuffle(records.begin(), records.end(), rng);

    auto run_once = [&]() -> std::pair<double, long long> {
        PbTallyC tally{};
        double started = now_seconds();
        int rc = pb_tally_records(records.data(), records.size(), &tally);
        double elapsed = now_seconds() - started;
        if (rc != 0) {
            std::cerr << "pb_tally_records failed: " << rc << "\n";
            std::exit(1);
        }
        long long checksum = tally.valid_pairs + tally.concordant_pairs +
                             tally.a0_b1_increase + tally.a1_b0_decrease +
                             tally.identity_count;
        pb_free_tally(&tally);
        return {elapsed, checksum};
    };

    for (int i = 0; i < warmup; ++i) run_once();

    std::vector<double> durations;
    std::vector<long long> checksums;
    durations.reserve(runs);
    checksums.reserve(runs);
    for (int i = 0; i < runs; ++i) {
        auto [elapsed, checksum] = run_once();
        durations.push_back(elapsed);
        checksums.push_back(checksum);
    }
    std::sort(durations.begin(), durations.end());
    double median_seconds = durations[durations.size() / 2];
    double median_rate = static_cast<double>(pair_count) / median_seconds;
    bool passed = median_rate >= gate;

    std::ostringstream json;
    json << "{\n"
         << "  \"schema\": \"paired-binary-cpp-kernel-benchmark/1\",\n"
         << "  \"pair_count\": " << pair_count << ",\n"
         << "  \"event_count\": " << records.size() << ",\n"
         << "  \"runs\": " << runs << ",\n"
         << "  \"warmup\": " << warmup << ",\n"
         << "  \"durations_seconds\": [";
    for (std::size_t i = 0; i < durations.size(); ++i) {
        if (i) json << ", ";
        json << std::setprecision(17) << durations[i];
    }
    json << "],\n"
         << "  \"median_seconds\": " << std::setprecision(17) << median_seconds << ",\n"
         << "  \"median_pairs_per_second\": " << std::setprecision(17) << median_rate << ",\n"
         << "  \"gate_pairs_per_second\": " << std::setprecision(17) << gate << ",\n"
         << "  \"passed\": " << (passed ? "true" : "false") << ",\n"
         << "  \"checksum\": " << checksums.front() << ",\n"
         << "  \"measurement_scope\": \"C++ identity hash map, side masks, duplicate checks, and tally only\"\n"
         << "}\n";

    if (!output_path.empty()) {
        std::ofstream out(output_path);
        if (!out) {
            std::cerr << "cannot write " << output_path << "\n";
            return 1;
        }
        out << json.str();
    }
    std::cout << json.str();
    std::cout << "cpp kernel median: " << std::fixed << std::setprecision(0)
              << median_rate << " pairs/s; gate " << gate << ": "
              << (passed ? "PASS" : "FAIL") << "\n";
    return passed ? 0 : 1;
}
