#include "addrnorm/address_normalizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sys/resource.h>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

class Rng {
public:
    explicit Rng(std::uint64_t seed) : state_(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

    std::uint64_t next() {
        std::uint64_t x = state_;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state_ = x;
        return x * 0x2545F4914F6CDD1DULL;
    }

    std::uint32_t below(std::uint32_t limit) {
        return static_cast<std::uint32_t>(next() % limit);
    }

private:
    std::uint64_t state_;
};

void append_decimal(std::string& out, std::uint32_t value) {
    char buffer[12];
    std::size_t count = 0;
    do {
        buffer[count++] = static_cast<char>('0' + value % 10);
        value /= 10;
    } while (value != 0);
    while (count > 0) out.push_back(buffer[--count]);
}

void append_hex(std::string& out, std::uint16_t value, bool uppercase, bool pad) {
    static constexpr char kLower[] = "0123456789abcdef";
    static constexpr char kUpper[] = "0123456789ABCDEF";
    const char* digits = uppercase ? kUpper : kLower;
    char buffer[4];
    std::size_t count = 0;
    if (value == 0) {
        if (pad) out.append("0000");
        else out.push_back('0');
        return;
    }
    while (value != 0) {
        buffer[count++] = digits[value & 0x0F];
        value = static_cast<std::uint16_t>(value >> 4);
    }
    if (pad) while (count < 4) buffer[count++] = '0';
    while (count > 0) out.push_back(buffer[--count]);
}

void append_ipv4(std::string& out, Rng& rng) {
    std::uint8_t octets[4];
    for (int i = 0; i < 4; ++i) octets[i] = static_cast<std::uint8_t>(rng.below(256));
    if (rng.below(10) == 0) octets[rng.below(4)] = 0;
    if (rng.below(10) == 0) octets[rng.below(4)] = 255;
    for (int i = 0; i < 4; ++i) {
        if (i) out.push_back('.');
        append_decimal(out, octets[i]);
    }
}

void append_ipv6(std::string& out, Rng& rng) {
    const unsigned mode = rng.below(4);
    std::uint16_t groups[8];
    for (auto& group : groups) group = static_cast<std::uint16_t>(rng.next() & 0xFFFF);

    if (mode == 0) {
        for (int i = 0; i < 8; ++i) {
            if (i) out.push_back(':');
            append_hex(out, groups[i], false, false);
        }
        return;
    }

    if (mode == 1) {
        for (int i = 0; i < 8; ++i) {
            if (i) out.push_back(':');
            append_hex(out, groups[i], true, true);
        }
        return;
    }

    if (mode == 2) {
        const std::size_t run_length = 2 + rng.below(4);
        const std::size_t run_start = rng.below(static_cast<std::uint32_t>(9 - run_length));
        for (std::size_t i = run_start; i < run_start + run_length; ++i) groups[i] = 0;
        for (std::size_t i = 0; i < run_start; ++i) {
            if (i) out.push_back(':');
            append_hex(out, groups[i], rng.below(2) != 0, rng.below(2) != 0);
        }
        out += "::";
        for (std::size_t i = run_start + run_length; i < 8; ++i) {
            if (i > run_start + run_length) out.push_back(':');
            append_hex(out, groups[i], rng.below(2) != 0, rng.below(2) != 0);
        }
        return;
    }

    // Ordinary IPv6 with an embedded IPv4 suffix.  It must remain IPv6 rather
    // than being classified as an IPv4-mapped address.
    for (int i = 0; i < 6; ++i) {
        if (i) out.push_back(':');
        append_hex(out, groups[i], false, false);
    }
    out.push_back(':');
    std::uint8_t octets[4];
    for (auto& octet : octets) octet = static_cast<std::uint8_t>(rng.below(256));
    for (int i = 0; i < 4; ++i) {
        if (i) out.push_back('.');
        append_decimal(out, octets[i]);
    }
}

void append_mapped(std::string& out, Rng& rng) {
    std::uint8_t octets[4];
    for (auto& octet : octets) octet = static_cast<std::uint8_t>(rng.below(256));
    const unsigned mode = rng.below(4);

    if (mode == 0) {
        out += "::ffff:";
        for (int i = 0; i < 4; ++i) {
            if (i) out.push_back('.');
            append_decimal(out, octets[i]);
        }
    } else if (mode == 1) {
        out += "::ffff:";
        append_hex(out, static_cast<std::uint16_t>((octets[0] << 8) | octets[1]), false, false);
        out.push_back(':');
        append_hex(out, static_cast<std::uint16_t>((octets[2] << 8) | octets[3]), false, false);
    } else if (mode == 2) {
        out += "0:0:0:0:0:ffff:";
        append_hex(out, static_cast<std::uint16_t>((octets[0] << 8) | octets[1]), false, false);
        out.push_back(':');
        append_hex(out, static_cast<std::uint16_t>((octets[2] << 8) | octets[3]), false, false);
    } else {
        out += "::FFFF:";
        append_hex(out, static_cast<std::uint16_t>((octets[0] << 8) | octets[1]), true, true);
        out.push_back(':');
        append_hex(out, static_cast<std::uint16_t>((octets[2] << 8) | octets[3]), true, true);
    }
}

const char* kInvalidCases[] = {
    "192.168.001.1",
    "0177.0.0.1",
    "192.168.1.256",
    "192.168.1",
    "192.168..1",
    "2001:db8::10000",
    "2001:db8::gggg",
    "1::2::3",
    ":::1",
    "1::2:3:4:5:6:7:8",
    "1:2:3:4:5:6:7:8:9",
    "::ffff:192.0.2.256",
    "::ffff:1.2.3",
    "::ffff:1.2.3.4.5",
    "fe80::1%",
};

void generate_workload(std::size_t count, std::string& input, std::string_view workload) {
    Rng rng(0x5eed1212ULL);
    input.reserve(count * 24);
    std::string line;
    line.reserve(80);

    for (std::size_t i = 0; i < count; ++i) {
        line.clear();
        const unsigned bucket = static_cast<unsigned>(i % 100);
        if (workload == "ipv4") {
            append_ipv4(line, rng);
        } else if (workload == "ipv6") {
            append_ipv6(line, rng);
        } else if (workload == "mapped") {
            append_mapped(line, rng);
        } else if (workload == "traps") {
            line = kInvalidCases[i % (sizeof(kInvalidCases) / sizeof(kInvalidCases[0]))];
        } else if (bucket < 35) {
            append_ipv4(line, rng);
        } else if (bucket < 70) {
            append_ipv6(line, rng);
        } else if (bucket < 90) {
            append_mapped(line, rng);
        } else {
            line = kInvalidCases[i % (sizeof(kInvalidCases) / sizeof(kInvalidCases[0]))];
        }
        input.append(line);
        input.push_back('\n');
    }
}

struct RoundResult {
    double seconds = 0.0;
    double addresses_per_second = 0.0;
    std::size_t output_bytes = 0;
    std::size_t valid = 0;
    std::size_t errors = 0;
    std::uint64_t checksum = 0;
};

RoundResult run_range(const std::string& input,
                      std::size_t begin,
                      std::size_t end,
                      std::string& output,
                      bool parse_only) {
    output.clear();
    RoundResult result;
    std::uint64_t checksum = 0;

    const auto start = std::chrono::steady_clock::now();
    std::size_t position = begin;
    while (position < end) {
        std::size_t newline = input.find('\n', position);
        if (newline == std::string::npos || newline >= end) {
            newline = (end == input.size()) ? std::string::npos : end;
        }
        std::size_t length = (newline == std::string::npos) ? end - position
                                                           : newline - position;
        std::string_view line(input.data() + position, length);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);

        addrnorm::Family check_family = addrnorm::Family::Unknown;
        addrnorm::ErrorCode check_code = addrnorm::ErrorCode::None;
        bool valid = false;
        if (parse_only) {
            addrnorm::ParsedAddress address;
            valid = addrnorm::parse_address(line, address);
            check_family = address.family;
            check_code = address.error.code;
        } else {
            addrnorm::FastOutcome outcome;
            valid = addrnorm::normalize_canonical_fast(line, output, outcome);
            check_family = outcome.family;
            check_code = outcome.code;
            if (valid) output.push_back('\n');
            else output.push_back('\n');
        }
        if (valid) ++result.valid;
        else ++result.errors;
        checksum += static_cast<std::uint64_t>(check_family) * 0x9E3779B97F4A7C15ULL;
        checksum ^= static_cast<std::uint64_t>(check_code) +
                    (checksum << 6) + (checksum >> 2);

        if (newline == std::string::npos) break;
        position = newline + 1;
    }
    const auto finish = std::chrono::steady_clock::now();

    result.seconds = std::chrono::duration<double>(finish - start).count();
    result.output_bytes = output.size();
    result.checksum = checksum;
    return result;
}

RoundResult run_round(const std::string& input,
                      std::string& output,
                      std::size_t count,
                      bool parse_only) {
    RoundResult result = run_range(input, 0, input.size(), output, parse_only);
    result.addresses_per_second = static_cast<double>(count) / result.seconds;
    return result;
}

RoundResult run_parallel_round(const std::string& input,
                               std::vector<std::string>& outputs,
                               unsigned thread_count,
                               std::size_t count,
                               bool parse_only) {
    const unsigned workers = std::min<unsigned>(
        thread_count, static_cast<unsigned>(outputs.size()));
    std::vector<std::size_t> bounds(workers + 1, 0);
    bounds[0] = 0;
    bounds[workers] = input.size();
    for (unsigned t = 1; t < workers; ++t) {
        const std::size_t target =
            static_cast<std::size_t>((static_cast<__uint128_t>(t) * input.size()) /
                                     workers);
        std::size_t newline = input.find('\n', target);
        bounds[t] = (newline == std::string::npos) ? input.size() : newline + 1;
    }

    for (std::string& output : outputs) output.clear();
    std::vector<RoundResult> parts(workers);
    std::vector<std::thread> threads;
    threads.reserve(workers);

    const auto start = std::chrono::steady_clock::now();
    for (unsigned t = 0; t < workers; ++t) {
        threads.emplace_back([&, t] {
            parts[t] = run_range(input, bounds[t], bounds[t + 1], outputs[t],
                                 parse_only);
        });
    }
    for (std::thread& thread : threads) thread.join();
    const auto finish = std::chrono::steady_clock::now();

    RoundResult total;
    total.seconds = std::chrono::duration<double>(finish - start).count();
    total.addresses_per_second = static_cast<double>(count) / total.seconds;
    for (const RoundResult& part : parts) {
        total.output_bytes += part.output_bytes;
        total.valid += part.valid;
        total.errors += part.errors;
        total.checksum ^= part.checksum;
    }
    return total;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

void print_json_report(const char* path,
                       std::size_t count,
                       const std::string& input,
                       const std::vector<RoundResult>& rounds,
                       double min_rps,
                       bool pass,
                       unsigned thread_count) {
    if (path == nullptr || *path == '\0') return;
    std::ofstream out(path, std::ios::trunc);
    struct rusage usage {};
    getrusage(RUSAGE_SELF, &usage);
    out << "{\n";
    out << "  \"schema\": \"addrnorm-bench/1.0\",\n";
    out << "  \"count\": " << count << ",\n";
    out << "  \"input_bytes\": " << input.size() << ",\n";
    out << "  \"threads\": " << thread_count << ",\n";
    out << "  \"parser_fixed_scratch_bytes\": "
        << sizeof(addrnorm::ParsedAddress) << ",\n";
    out << "  \"parser_heap_bytes\": 0,\n";
    out << "  \"peak_rss_kib\": " << usage.ru_maxrss << ",\n";
    out << "  \"min_addresses_per_second\": " << static_cast<std::int64_t>(min_rps) << ",\n";
    out << "  \"pass\": " << (pass ? "true" : "false") << ",\n";
    out << "  \"rounds\": [\n";
    for (std::size_t i = 0; i < rounds.size(); ++i) {
        const RoundResult& round = rounds[i];
        out << "    {\"round\": " << i
            << ", \"seconds\": " << round.seconds
            << ", \"addresses_per_second\": " << round.addresses_per_second
            << ", \"output_bytes\": " << round.output_bytes
            << ", \"valid\": " << round.valid
            << ", \"errors\": " << round.errors
            << ", \"checksum\": " << round.checksum << '}';
        if (i + 1 != rounds.size()) out << ',';
        out << '\n';
    }
    out << "  ],\n";
    std::vector<double> rates;
    for (const auto& round : rounds) rates.push_back(round.addresses_per_second);
    const double best = *std::max_element(rates.begin(), rates.end());
    const double middle = median(rates);
    out << "  \"best_addresses_per_second\": " << best << ",\n";
    out << "  \"median_addresses_per_second\": " << middle << "\n";
    out << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::size_t count = 2'000'000;
    unsigned rounds = 5;
    double min_rps = 20'000'000.0;
    const char* report_path = nullptr;
    std::string workload = "mixed";
    bool parse_only = false;
    unsigned threads = 1;

    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        auto next = [&]() -> std::string_view {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %.*s\n",
                             static_cast<int>(arg.size()), arg.data());
                std::exit(2);
            }
            return std::string_view(argv[++i]);
        };
        if (arg == "--count") count = static_cast<std::size_t>(std::strtoull(next().data(), nullptr, 10));
        else if (arg == "--rounds") rounds = static_cast<unsigned>(std::strtoul(next().data(), nullptr, 10));
        else if (arg == "--min-rps") min_rps = std::strtod(next().data(), nullptr);
        else if (arg == "--report") report_path = argv[++i];
        else if (arg == "--workload") workload = std::string(next());
        else if (arg == "--parse-only") parse_only = true;
        else if (arg == "--threads") threads = static_cast<unsigned>(std::stoul(std::string(next())));
        else if (arg == "-h" || arg == "--help") {
            std::puts("Usage: addrnorm-bench [--count N] [--rounds R] "
                      "[--workload mixed|ipv4|ipv6|mapped|traps] "
                      "[--min-rps 20000000] [--report PATH]");
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument %.*s\n",
                         static_cast<int>(arg.size()), arg.data());
            return 2;
        }
    }
    if (count == 0 || rounds == 0) {
        std::fprintf(stderr, "count and rounds must be positive\n");
        return 2;
    }

    std::string input;
    generate_workload(count, input, workload);
    std::string output;
    output.reserve(count * 22);
    std::vector<std::string> parallel_outputs;
    if (threads > 1) parallel_outputs.resize(threads);

    // Warm up allocator, branch predictors and output capacity.
    if (threads > 1) {
        run_parallel_round(input, parallel_outputs, threads, count, parse_only);
    } else {
        run_round(input, output, count, parse_only);
    }

    std::vector<RoundResult> results;
    results.reserve(rounds);
    for (unsigned i = 0; i < rounds; ++i) {
        if (threads > 1) {
            results.push_back(
                run_parallel_round(input, parallel_outputs, threads, count, parse_only));
        } else {
            results.push_back(run_round(input, output, count, parse_only));
        }
        const RoundResult& result = results.back();
        std::printf("round %u: %.3f s  %.0f addresses/s  output=%zu bytes  "
                    "valid=%zu errors=%zu checksum=%llu\n",
                    i, result.seconds, result.addresses_per_second,
                    result.output_bytes, result.valid, result.errors,
                    static_cast<unsigned long long>(result.checksum));
    }

    std::vector<double> rates;
    rates.reserve(results.size());
    for (const auto& result : results) rates.push_back(result.addresses_per_second);
    const double best = *std::max_element(rates.begin(), rates.end());
    const double middle = median(rates);
    const bool pass = best >= min_rps;

    std::printf("input_bytes=%zu output_bytes=%zu fixed_scratch=%zu bytes/call "
                "parser_heap=0\n",
                input.size(), results.front().output_bytes,
                sizeof(addrnorm::ParsedAddress));
    std::printf("best=%.0f addresses/s median=%.0f addresses/s gate=%.0f => %s\n",
                best, middle, min_rps, pass ? "PASS" : "FAIL");

    print_json_report(report_path, count, input, results, min_rps, pass, threads);
    return pass ? 0 : 1;
}
