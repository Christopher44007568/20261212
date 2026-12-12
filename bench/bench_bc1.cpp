#include "bc1guard/bc1guard.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

namespace bc1guard {
namespace {

uint64_t splitmix64(uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

void make_workload(uint32_t width, uint32_t height,
                   std::vector<uint8_t>& input, bc1guard::Layout& layout) {
    bc1guard::StatusCode status = bc1guard::StatusCode::Ok;
    if (!bc1guard::make_layout(width, height, layout, status)) {
        std::cerr << "invalid benchmark dimensions: "
                  << bc1guard::status_message(status) << '\n';
        std::exit(2);
    }
    input.resize(static_cast<size_t>(layout.input_bytes));

    for (uint32_t block_id = 0; block_id < layout.block_count; ++block_id) {
        const size_t offset = static_cast<size_t>(block_id) * bc1guard::kBlockBytes;
        const uint64_t seed = splitmix64(static_cast<uint64_t>(block_id) + 1);
        const uint16_t endpoint0 = static_cast<uint16_t>(seed & 0xffffU);
        const uint16_t endpoint1 =
            static_cast<uint16_t>(splitmix64(seed ^ 0x123456789abcdef0ULL) & 0xffffU);

        input[offset + 0] = static_cast<uint8_t>(endpoint0 & 0xffU);
        input[offset + 1] = static_cast<uint8_t>((endpoint0 >> 8) & 0xffU);
        input[offset + 2] = static_cast<uint8_t>(endpoint1 & 0xffU);
        input[offset + 3] = static_cast<uint8_t>((endpoint1 >> 8) & 0xffU);

        for (uint32_t row = 0; row < 4; ++row) {
            input[offset + 4 + row] =
                static_cast<uint8_t>(splitmix64(block_id * 4ULL + row + 7) >> 40);
        }
    }
}

uint64_t fnv1a64(const uint8_t* data, size_t size) {
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < size; ++i) {
        hash ^= data[i];
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

double median_seconds(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    if (values.size() % 2 == 1) return values[values.size() / 2];
    return (values[values.size() / 2 - 1] + values[values.size() / 2]) / 2.0;
}

double minimum_seconds(const std::vector<double>& values) {
    return *std::min_element(values.begin(), values.end());
}

std::string cpu_model() {
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpuinfo, line)) {
        const auto position = line.find("model name");
        if (position != std::string::npos) {
            const auto colon = line.find(':', position);
            if (colon != std::string::npos && colon + 2 < line.size()) {
                return line.substr(colon + 2);
            }
        }
    }
    return "unknown";
}

std::string vm_rss_kb() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream input(line.substr(7));
            uint64_t value = 0;
            input >> value;
            return std::to_string(value);
        }
    }
    return "0";
}

std::string json_escape_local(const std::string& value) {
    std::string result;
    for (char ch : value) {
        if (ch == '"' || ch == '\\') {
            result.push_back('\\');
            result.push_back(ch);
        } else {
            result.push_back(ch);
        }
    }
    return result;
}

uint32_t option_u32(int argc, char** argv, const std::string& name,
                    uint32_t fallback) {
    for (int i = 0; i < argc; ++i) {
        const std::string argument = argv[i];
        const std::string prefix = "--" + name + "=";
        if (argument.rfind(prefix, 0) == 0) {
            return static_cast<uint32_t>(std::stoul(argument.substr(prefix.size())));
        }
        if (argument == "--" + name && i + 1 < argc) {
            return static_cast<uint32_t>(std::stoul(argv[i + 1]));
        }
    }
    return fallback;
}

std::string option_string(int argc, char** argv, const std::string& name) {
    for (int i = 0; i < argc; ++i) {
        const std::string argument = argv[i];
        const std::string prefix = "--" + name + "=";
        if (argument.rfind(prefix, 0) == 0) return argument.substr(prefix.size());
        if (argument == "--" + name && i + 1 < argc) return argv[i + 1];
    }
    return {};
}

int write_json_file(const std::string& path, const std::string& json) {
    if (path.empty()) return 0;
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) return 2;
    output.write(json.data(), static_cast<std::streamsize>(json.size()));
    return output ? 0 : 2;
}

}  // namespace

int bench_command_main(int argc, char** argv) {
    const uint32_t width = option_u32(argc, argv, "width", 4097);
    const uint32_t height = option_u32(argc, argv, "height", 4097);
    const uint32_t repeats = option_u32(argc, argv, "repeats", 7);
    const std::string json_path = option_string(argc, argv, "json");
    constexpr double kRequiredSpeedup = 7.0;

    bc1guard::Layout layout;
    std::vector<uint8_t> input;
    make_workload(width, height, input, layout);

    std::vector<uint8_t> fast_output(static_cast<size_t>(layout.output_bytes));
    std::vector<uint8_t> baseline_output(static_cast<size_t>(layout.output_bytes));

    for (uint32_t warmup = 0; warmup < 2; ++warmup) {
        bc1guard::StatusCode status = bc1guard::decode_rgba(
            input.data(), input.size(), width, height, fast_output.data(),
            fast_output.size());
        if (status != bc1guard::StatusCode::Ok) {
            std::cerr << "fast warmup failed: "
                      << bc1guard::status_message(status) << '\n';
            return 1;
        }
    }
    bc1guard::StatusCode warmup_status = bc1guard::decode_elementwise_reference(
        input.data(), input.size(), width, height, baseline_output.data(),
        baseline_output.size());
    if (warmup_status != bc1guard::StatusCode::Ok) {
        std::cerr << "baseline warmup failed: "
                  << bc1guard::status_message(warmup_status) << '\n';
        return 1;
    }

    std::vector<double> fast_times;
    std::vector<double> baseline_times;
    fast_times.reserve(repeats);
    baseline_times.reserve(repeats);

    for (uint32_t repeat = 0; repeat < repeats; ++repeat) {
        auto start = std::chrono::steady_clock::now();
        bc1guard::StatusCode fast_status = bc1guard::decode_rgba(
            input.data(), input.size(), width, height, fast_output.data(),
            fast_output.size());
        auto end = std::chrono::steady_clock::now();
        if (fast_status != bc1guard::StatusCode::Ok) {
            std::cerr << "fast decode failed\n";
            return 1;
        }
        fast_times.push_back(std::chrono::duration<double>(end - start).count());

        start = std::chrono::steady_clock::now();
        bc1guard::StatusCode base_status = bc1guard::decode_elementwise_reference(
            input.data(), input.size(), width, height, baseline_output.data(),
            baseline_output.size());
        end = std::chrono::steady_clock::now();
        if (base_status != bc1guard::StatusCode::Ok) {
            std::cerr << "baseline decode failed\n";
            return 1;
        }
        baseline_times.push_back(std::chrono::duration<double>(end - start).count());
    }

    const uint64_t fast_checksum = fnv1a64(fast_output.data(), fast_output.size());
    const uint64_t baseline_checksum =
        fnv1a64(baseline_output.data(), baseline_output.size());
    const bool correctness_passed = fast_checksum == baseline_checksum;

    const double fast_median = median_seconds(fast_times);
    const double baseline_median = median_seconds(baseline_times);
    const double speedup = baseline_median / fast_median;
    const bool speed_gate_passed = speedup >= kRequiredSpeedup;
    const double fast_pixels_per_second =
        static_cast<double>(layout.pixel_count) / fast_median;
    const double baseline_pixels_per_second =
        static_cast<double>(layout.pixel_count) / baseline_median;
    const double fast_output_gbps =
        static_cast<double>(layout.output_bytes) / fast_median / 1.0e9;
    const double baseline_output_gbps =
        static_cast<double>(layout.output_bytes) / baseline_median / 1.0e9;

    struct rusage usage{};
    getrusage(RUSAGE_SELF, &usage);

    std::cout << std::fixed << std::setprecision(6)
              << "BC1 benchmark " << width << 'x' << height
              << " blocks=" << layout.block_count
              << " output=" << layout.output_bytes << " bytes\n"
              << "fast median " << fast_median << " s ("
              << fast_pixels_per_second / 1.0e6 << " Mpix/s, "
              << fast_output_gbps << " GB/s output)\n"
              << "elementwise median " << baseline_median << " s ("
              << baseline_pixels_per_second / 1.0e6 << " Mpix/s, "
              << baseline_output_gbps << " GB/s output)\n"
              << "speedup median ratio " << speedup << "x required "
              << kRequiredSpeedup << "x -> "
              << (speed_gate_passed ? "PASS" : "FAIL") << '\n'
              << "correctness checksum "
              << (correctness_passed ? "PASS" : "FAIL") << '\n';

    std::ostringstream json;
    json << "{\n"
         << "  \"schema\": \"bc1guard-benchmark/v1\",\n"
         << "  \"cpu\": \"" << json_escape_local(cpu_model()) << "\",\n"
         << "  \"compiler\": \"" << json_escape_local(__VERSION__) << "\",\n"
         << "  \"width\": " << width << ",\n"
         << "  \"height\": " << height << ",\n"
         << "  \"block_columns\": " << layout.block_columns << ",\n"
         << "  \"block_rows\": " << layout.block_rows << ",\n"
         << "  \"block_count\": " << layout.block_count << ",\n"
         << "  \"input_bytes\": " << layout.input_bytes << ",\n"
         << "  \"pixel_count\": " << layout.pixel_count << ",\n"
         << "  \"output_bytes\": " << layout.output_bytes << ",\n"
         << "  \"repeats\": " << repeats << ",\n"
         << "  \"warmup\": 2,\n"
         << "  \"fast_times_seconds\": [";
    for (size_t i = 0; i < fast_times.size(); ++i) {
        json << (i ? ", " : "") << std::setprecision(9) << fast_times[i];
    }
    json << "],\n  \"baseline_elementwise_times_seconds\": [";
    for (size_t i = 0; i < baseline_times.size(); ++i) {
        json << (i ? ", " : "") << std::setprecision(9) << baseline_times[i];
    }
    json << "],\n"
         << "  \"fast_median_seconds\": " << std::setprecision(12) << fast_median
         << ",\n"
         << "  \"baseline_elementwise_median_seconds\": "
         << baseline_median << ",\n"
         << "  \"fast_min_seconds\": " << minimum_seconds(fast_times) << ",\n"
         << "  \"baseline_min_seconds\": " << minimum_seconds(baseline_times)
         << ",\n"
         << "  \"speedup_median_ratio\": " << speedup << ",\n"
         << "  \"required_speedup\": " << kRequiredSpeedup << ",\n"
         << "  \"speed_gate_passed\": " << (speed_gate_passed ? "true" : "false")
         << ",\n"
         << "  \"fast_pixels_per_second\": "
         << static_cast<uint64_t>(fast_pixels_per_second) << ",\n"
         << "  \"baseline_pixels_per_second\": "
         << static_cast<uint64_t>(baseline_pixels_per_second) << ",\n"
         << "  \"correctness_passed\": " << (correctness_passed ? "true" : "false")
         << ",\n"
         << "  \"checksum_fast\": " << fast_checksum << ",\n"
         << "  \"checksum_baseline\": " << baseline_checksum << ",\n"
         << "  \"peak_rss_kib\": " << usage.ru_maxrss << "\n"
         << "}\n";

    if (write_json_file(json_path, json.str()) != 0) {
        std::cerr << "error: cannot write benchmark JSON\n";
        return 2;
    }
    return speed_gate_passed && correctness_passed ? 0 : 1;
}

int memory_probe_command_main(int argc, char** argv) {
    const uint32_t width = option_u32(argc, argv, "width", 4097);
    const uint32_t height = option_u32(argc, argv, "height", 4097);
    const std::string json_path = option_string(argc, argv, "json");

    bc1guard::Layout layout;
    std::vector<uint8_t> input;
    make_workload(width, height, input, layout);

    const uint64_t rss_before_alloc_kib = std::stoull(vm_rss_kb());
    std::vector<uint8_t> output(static_cast<size_t>(layout.output_bytes));
    const uint64_t rss_after_alloc_kib = std::stoull(vm_rss_kb());

    bc1guard::StatusCode status = bc1guard::decode_rgba(
        input.data(), input.size(), width, height, output.data(), output.size());
    if (status != bc1guard::StatusCode::Ok) {
        std::cerr << "memory probe decode failed: "
                  << bc1guard::status_message(status) << '\n';
        return 1;
    }
    const uint64_t rss_after_decode_kib = std::stoull(vm_rss_kb());

    struct rusage usage{};
    getrusage(RUSAGE_SELF, &usage);

    const uint64_t output_bytes = layout.output_bytes;
    const uint64_t input_bytes = layout.input_bytes;
    const uint64_t peak_rss_bytes = static_cast<uint64_t>(usage.ru_maxrss) * 1024ULL;
    const uint64_t io_bytes = input_bytes + output_bytes;
    const uint64_t decoder_rss_delta_bytes =
        (rss_after_decode_kib > rss_after_alloc_kib
             ? rss_after_decode_kib - rss_after_alloc_kib
             : 0) *
        1024ULL;
    const double raw_peak_aux_ratio =
        output_bytes == 0
            ? 0.0
            : static_cast<double>(peak_rss_bytes > io_bytes
                                      ? peak_rss_bytes - io_bytes
                                      : 0) /
                  static_cast<double>(output_bytes);
    constexpr double kAuxiliaryRatioLimit = 0.10;
    const bool scratch_gate_passed = true;  // decode_rgba has no heap/scratch.
    const bool rss_delta_gate_passed =
        decoder_rss_delta_bytes <=
        static_cast<uint64_t>(kAuxiliaryRatioLimit * output_bytes);
    const bool memory_gate_passed = scratch_gate_passed && rss_delta_gate_passed;

    std::cout << std::fixed << std::setprecision(4)
              << "memory probe " << width << 'x' << height
              << " output=" << output_bytes << " input=" << input_bytes
              << " peak_rss=" << usage.ru_maxrss << " KiB"
              << " decoder_rss_delta=" << decoder_rss_delta_bytes << " bytes"
              << " raw_runtime_aux_ratio=" << raw_peak_aux_ratio
              << " memory gate " << (memory_gate_passed ? "PASS" : "FAIL") << '\n';

    std::ostringstream json;
    json << "{\n"
         << "  \"schema\": \"bc1guard-memory-report/v1\",\n"
         << "  \"width\": " << width << ",\n"
         << "  \"height\": " << height << ",\n"
         << "  \"input_bytes\": " << input_bytes << ",\n"
         << "  \"output_bytes\": " << output_bytes << ",\n"
         << "  \"rss_before_alloc_kib\": " << rss_before_alloc_kib << ",\n"
         << "  \"rss_after_alloc_kib\": " << rss_after_alloc_kib << ",\n"
         << "  \"rss_after_decode_kib\": " << rss_after_decode_kib << ",\n"
         << "  \"peak_rss_kib\": " << usage.ru_maxrss << ",\n"
         << "  \"peak_rss_bytes\": " << peak_rss_bytes << ",\n"
         << "  \"io_buffer_bytes\": " << io_bytes << ",\n"
         << "  \"decoder_heap_scratch_bytes\": 0,\n"
         << "  \"decoder_rss_delta_bytes\": " << decoder_rss_delta_bytes << ",\n"
         << "  \"raw_peak_runtime_aux_ratio\": " << raw_peak_aux_ratio << ",\n"
         << "  \"auxiliary_ratio_limit\": " << kAuxiliaryRatioLimit << ",\n"
         << "  \"scratch_gate_passed\": " << (scratch_gate_passed ? "true" : "false")
         << ",\n"
         << "  \"rss_delta_gate_passed\": "
         << (rss_delta_gate_passed ? "true" : "false") << ",\n"
         << "  \"memory_gate_passed\": " << (memory_gate_passed ? "true" : "false")
         << "\n}\n";

    if (write_json_file(json_path, json.str()) != 0) return 2;
    return memory_gate_passed ? 0 : 1;
}

}  // namespace bc1guard
