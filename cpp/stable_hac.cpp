#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Edge {
    std::uint32_t left;
    std::uint32_t right;
    double height;
};

struct EdgeKey {
    bool present;
    Edge edge;
    std::uint32_t low;
    std::uint32_t high;
};

struct Stats {
    std::uint64_t pair_evaluations = 0;
    std::uint64_t unique_pairs = 0;
    std::uint64_t edge_records = 0;
    std::uint64_t selected_edges = 0;
    std::uint64_t output_edges = 0;
    std::uint64_t cycle_edges = 0;
    std::uint64_t rounds = 0;
    std::uint64_t peak_state_bytes = 0;
    std::uint64_t fold_count = 0;
    std::uint64_t fold_sum1 = 0;
    std::uint64_t fold_sum2 = 0;
    std::uint64_t fold_xor1 = 0;
    std::uint64_t fold_xor2 = 0;
    double elapsed_seconds = 0.0;
};

std::uint64_t mix64(std::uint64_t value) {
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}

std::uint64_t rotl64(std::uint64_t value, unsigned int amount) {
    return (value << amount) | (value >> (64 - amount));
}

void fold_edge(
    Stats& stats,
    std::uint32_t left,
    std::uint32_t right,
    double height) {
    if (height == 0.0) {
        height = 0.0;
    }
    const std::uint32_t low = std::min(left, right);
    const std::uint32_t high = std::max(left, right);
    std::uint64_t bits = 0;
    std::memcpy(&bits, &height, sizeof(bits));
    const std::uint64_t token1 = mix64(
        static_cast<std::uint64_t>(low) * 0x9E3779B97F4A7C15ULL ^
        static_cast<std::uint64_t>(high) * 0xC2B2AE3D27D4EB4FULL ^
        bits);
    const std::uint64_t token2 = mix64(
        bits ^
        (static_cast<std::uint64_t>(low) << 32) ^
        static_cast<std::uint64_t>(high) ^
        ((static_cast<std::uint64_t>(low) + high) << 16));
    const std::uint64_t token3 = mix64(
        token1 ^ rotl64(token2, 17) ^ 0xD6E8FEB86659FD93ULL);
    const std::uint64_t token4 = mix64(
        token2 ^ rotl64(token1, 41) ^ 0xA5A3564E27F8862FULL);
    ++stats.fold_count;
    stats.fold_sum1 += token1;
    stats.fold_sum2 += token2;
    stats.fold_xor1 ^= token3;
    stats.fold_xor2 ^= token4;
}

bool edge_less(const Edge& first, const Edge& second) {
    if (first.height != second.height) {
        return first.height < second.height;
    }
    const std::uint32_t first_low = std::min(first.left, first.right);
    const std::uint32_t second_low = std::min(second.left, second.right);
    if (first_low != second_low) {
        return first_low < second_low;
    }
    return std::max(first.left, first.right) < std::max(second.left, second.right);
}

class DisjointSet {
  public:
    explicit DisjointSet(std::uint32_t count)
        : parent_(count), size_(count, 1) {
        for (std::uint32_t index = 0; index < count; ++index) {
            parent_[index] = index;
        }
    }

    std::uint32_t find(std::uint32_t value) {
        std::uint32_t root = value;
        while (parent_[root] != root) {
            root = parent_[root];
        }
        while (parent_[value] != value) {
            const std::uint32_t next = parent_[value];
            parent_[value] = root;
            value = next;
        }
        return root;
    }

    bool unite(std::uint32_t first, std::uint32_t second) {
        std::uint32_t first_root = find(first);
        std::uint32_t second_root = find(second);
        if (first_root == second_root) {
            return false;
        }
        if (size_[first_root] < size_[second_root]) {
            std::swap(first_root, second_root);
        }
        parent_[second_root] = first_root;
        size_[first_root] += size_[second_root];
        return true;
    }

  private:
    std::vector<std::uint32_t> parent_;
    std::vector<std::uint32_t> size_;
};

void consider(EdgeKey& best, std::uint32_t left, std::uint32_t right, double height) {
    if (height == 0.0) {
        height = 0.0;
    }
    std::uint32_t low = std::min(left, right);
    std::uint32_t high = std::max(left, right);
    if (best.present) {
        if (height > best.edge.height ||
            (height == best.edge.height &&
             (low > best.low || (low == best.low && high >= best.high)))) {
            return;
        }
    }
    best.present = true;
    best.edge = Edge{left, right, height};
    best.low = low;
    best.high = high;
}

void finish_selected(
    std::uint32_t node_count,
    std::vector<Edge>& selected,
    std::vector<Edge>& output,
    Stats& stats) {
    std::sort(selected.begin(), selected.end(), edge_less);
    DisjointSet final_set(node_count);
    output.clear();
    output.reserve(node_count > 0 ? node_count - 1 : 0);
    for (const Edge& edge : selected) {
        if (final_set.unite(edge.left, edge.right)) {
            output.push_back(edge);
        } else {
            ++stats.cycle_edges;
        }
    }
    stats.output_edges = output.size();
}

std::vector<Edge> boruvka_dense(
    const std::vector<double>& matrix,
    std::uint32_t node_count,
    Stats& stats,
    std::vector<std::uint32_t>& root_sizes) {
    DisjointSet components(node_count);
    std::vector<EdgeKey> best(node_count);
    std::vector<Edge> selected;
    selected.reserve(node_count > 0 ? node_count - 1 : 0);
    std::uint32_t component_count = node_count;
    std::vector<Edge> round_edges;
    round_edges.reserve(node_count);
    std::uint64_t unique_pairs =
        static_cast<std::uint64_t>(node_count) * (node_count - 1) / 2;
    stats.unique_pairs = unique_pairs;
    while (component_count > 1) {
        const bool fold_round = stats.rounds == 0;
        std::fill(best.begin(), best.end(), EdgeKey{false, Edge{0, 0, 0.0}, 0, 0});
        for (std::uint32_t left = 0; left < node_count; ++left) {
            const std::uint32_t left_root = components.find(left);
            const double* row = matrix.data() + static_cast<std::size_t>(left) * node_count;
            for (std::uint32_t right = left + 1; right < node_count; ++right) {
                const std::uint32_t right_root = components.find(right);
                if (left_root == right_root) {
                    continue;
                }
                const double height = row[right];
                if (!std::isfinite(height)) {
                    throw std::runtime_error("distance matrix contains NaN or infinity");
                }
                const double lower =
                    matrix[static_cast<std::size_t>(right) * node_count + left];
                if (height != lower) {
                    throw std::runtime_error("distance matrix is asymmetric");
                }
                ++stats.pair_evaluations;
                if (fold_round) {
                    fold_edge(stats, left, right, height);
                }
                consider(best[left_root], left, right, height);
                consider(best[right_root], left, right, height);
            }
        }
        round_edges.clear();
        for (std::uint32_t index = 0; index < node_count; ++index) {
            if (best[index].present) {
                round_edges.push_back(best[index].edge);
            }
        }
        if (round_edges.empty()) {
            break;
        }
        std::sort(round_edges.begin(), round_edges.end(), edge_less);
        bool merged = false;
        for (const Edge& edge : round_edges) {
            if (components.unite(edge.left, edge.right)) {
                selected.push_back(edge);
                --component_count;
                merged = true;
            }
        }
        ++stats.rounds;
        if (!merged) {
            break;
        }
    }
    stats.selected_edges = selected.size();
    root_sizes.clear();
    root_sizes.resize(node_count, 0);
    for (std::uint32_t index = 0; index < node_count; ++index) {
        ++root_sizes[components.find(index)];
    }
    return selected;
}

}  // namespace

namespace {

std::vector<Edge> boruvka_edges_file(
    const std::string& path,
    std::uint32_t node_count,
    Stats& stats,
    std::vector<std::uint32_t>& root_sizes) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("cannot open edge file: " + path);
    }
    const std::streamoff byte_count = input.tellg();
    if (byte_count < 0 || static_cast<std::uint64_t>(byte_count) % sizeof(Edge) != 0) {
        throw std::runtime_error("edge file size is not a multiple of 16 bytes");
    }
    const std::uint64_t record_count =
        static_cast<std::uint64_t>(byte_count) / sizeof(Edge);
    stats.edge_records = record_count;
    constexpr std::size_t kChunkRecords = 1u << 16;
    std::vector<Edge> chunk(kChunkRecords);
    DisjointSet components(node_count);
    std::vector<EdgeKey> best(node_count);
    std::vector<Edge> selected;
    selected.reserve(node_count > 0 ? node_count - 1 : 0);
    std::vector<Edge> round_edges;
    round_edges.reserve(node_count);
    std::uint32_t component_count = node_count;

    while (component_count > 1) {
        std::fill(best.begin(), best.end(), EdgeKey{false, Edge{0, 0, 0.0}, 0, 0});
        input.clear();
        input.seekg(0, std::ios::beg);
        std::uint64_t consumed = 0;
        while (consumed < record_count) {
            const std::uint64_t remaining = record_count - consumed;
            const std::size_t wanted =
                static_cast<std::size_t>(std::min<std::uint64_t>(remaining, kChunkRecords));
            input.read(reinterpret_cast<char*>(chunk.data()),
                       static_cast<std::streamsize>(wanted * sizeof(Edge)));
            if (static_cast<std::size_t>(input.gcount()) != wanted * sizeof(Edge)) {
                throw std::runtime_error("short read from edge file");
            }
            for (std::size_t offset = 0; offset < wanted; ++offset) {
                const Edge edge = chunk[offset];
                if (edge.left >= node_count || edge.right >= node_count) {
                    throw std::runtime_error("edge endpoint is out of range");
                }
                if (!std::isfinite(edge.height)) {
                    throw std::runtime_error("edge distance is NaN or infinity");
                }
                if (edge.left == edge.right) {
                    continue;
                }
                const std::uint32_t left_root = components.find(edge.left);
                const std::uint32_t right_root = components.find(edge.right);
                if (left_root == right_root) {
                    continue;
                }
                ++stats.pair_evaluations;
                consider(best[left_root], edge.left, edge.right, edge.height);
                consider(best[right_root], edge.left, edge.right, edge.height);
            }
            consumed += wanted;
        }
        round_edges.clear();
        for (std::uint32_t index = 0; index < node_count; ++index) {
            if (best[index].present) {
                round_edges.push_back(best[index].edge);
            }
        }
        if (round_edges.empty()) {
            break;
        }
        std::sort(round_edges.begin(), round_edges.end(), edge_less);
        bool merged = false;
        for (const Edge& edge : round_edges) {
            if (components.unite(edge.left, edge.right)) {
                selected.push_back(edge);
                --component_count;
                merged = true;
            }
        }
        ++stats.rounds;
        if (!merged) {
            break;
        }
    }
    stats.selected_edges = selected.size();
    root_sizes.assign(node_count, 0);
    for (std::uint32_t index = 0; index < node_count; ++index) {
        ++root_sizes[components.find(index)];
    }
    return selected;
}

double synthetic_height(std::uint32_t left, std::uint32_t right, bool ties) {
    std::uint64_t value = static_cast<std::uint64_t>(left) * 0x9e3779b97f4a7c15ULL;
    value ^= static_cast<std::uint64_t>(right) * 0xc2b2ae3d27d4eb4fULL;
    value ^= value >> 29;
    value *= 0x165667b19e3779f9ULL;
    value ^= value >> 32;
    if (ties) {
        return static_cast<double>(value % 19u) / 19.0;
    }
    return static_cast<double>(value % 1000000007ULL) / 1000000007.0;
}

std::vector<Edge> boruvka_synthetic(
    std::uint32_t node_count,
    bool ties,
    Stats& stats,
    std::vector<std::uint32_t>& root_sizes) {
    DisjointSet components(node_count);
    std::vector<EdgeKey> best(node_count);
    std::vector<Edge> selected;
    selected.reserve(node_count > 0 ? node_count - 1 : 0);
    std::vector<Edge> round_edges;
    round_edges.reserve(node_count);
    std::uint32_t component_count = node_count;
    stats.unique_pairs =
        static_cast<std::uint64_t>(node_count) * (node_count - 1) / 2;
    while (component_count > 1) {
        std::fill(best.begin(), best.end(), EdgeKey{false, Edge{0, 0, 0.0}, 0, 0});
        for (std::uint32_t left = 0; left < node_count; ++left) {
            const std::uint32_t left_root = components.find(left);
            for (std::uint32_t right = left + 1; right < node_count; ++right) {
                const std::uint32_t right_root = components.find(right);
                if (left_root == right_root) {
                    continue;
                }
                const double height = synthetic_height(left, right, ties);
                ++stats.pair_evaluations;
                consider(best[left_root], left, right, height);
                consider(best[right_root], left, right, height);
            }
        }
        round_edges.clear();
        for (std::uint32_t index = 0; index < node_count; ++index) {
            if (best[index].present) {
                round_edges.push_back(best[index].edge);
            }
        }
        if (round_edges.empty()) {
            break;
        }
        std::sort(round_edges.begin(), round_edges.end(), edge_less);
        bool merged = false;
        for (const Edge& edge : round_edges) {
            if (components.unite(edge.left, edge.right)) {
                selected.push_back(edge);
                --component_count;
                merged = true;
            }
        }
        ++stats.rounds;
        if (!merged) {
            break;
        }
    }
    stats.selected_edges = selected.size();
    root_sizes.assign(node_count, 0);
    for (std::uint32_t index = 0; index < node_count; ++index) {
        ++root_sizes[components.find(index)];
    }
    return selected;
}

void write_edges(const std::string& path, const std::vector<Edge>& edges) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("cannot create output file: " + path);
    }
    if (!edges.empty()) {
        output.write(reinterpret_cast<const char*>(edges.data()),
                     static_cast<std::streamsize>(edges.size() * sizeof(Edge)));
    }
    if (!output) {
        throw std::runtime_error("failed to write output edges");
    }
}

void print_stats(
    const Stats& stats,
    std::uint32_t node_count,
    std::size_t root_count,
    std::uint64_t state_bytes,
    std::uint64_t matrix_bytes,
    const char* mode) {
    const double unique_rate =
        stats.elapsed_seconds > 0.0
            ? static_cast<double>(stats.unique_pairs) / stats.elapsed_seconds
            : 0.0;
    const double evaluation_rate =
        stats.elapsed_seconds > 0.0
            ? static_cast<double>(stats.pair_evaluations) / stats.elapsed_seconds
            : 0.0;
    const double storage_ratio =
        matrix_bytes > 0 ? static_cast<double>(state_bytes) / matrix_bytes : 0.0;
    const bool unique_pairs_known = std::strcmp(mode, "edges") != 0;
    std::cout << "{"
              << "\"mode\":\"" << mode << "\","
              << "\"nodes\":" << node_count << ","
              << "\"roots\":" << root_count << ","
              << "\"pair_evaluations\":" << stats.pair_evaluations << ","
              << "\"unique_distance_pairs\":" << stats.unique_pairs << ","
              << "\"edge_records\":" << stats.edge_records << ","
              << "\"selected_edges\":" << stats.selected_edges << ","
              << "\"output_edges\":" << stats.output_edges << ","
              << "\"cycle_edges\":" << stats.cycle_edges << ","
              << "\"rounds\":" << stats.rounds << ","
              << "\"elapsed_seconds\":" << stats.elapsed_seconds << ","
              << "\"unique_pairs_per_second\":" << unique_rate << ","
              << "\"evaluated_pairs_per_second\":" << evaluation_rate << ","
              << "\"state_bytes\":" << state_bytes << ","
              << "\"matrix_bytes\":" << matrix_bytes << ","
              << "\"storage_ratio\":" << storage_ratio << ","
              << "\"edge_fold\":{"
              << "\"count\":" << stats.fold_count << ","
              << "\"sum1\":" << stats.fold_sum1 << ","
              << "\"sum2\":" << stats.fold_sum2 << ","
              << "\"xor1\":" << stats.fold_xor1 << ","
              << "\"xor2\":" << stats.fold_xor2
              << "},"
              << "\"unique_pairs_known\":" << (unique_pairs_known ? "true" : "false") << ","
              << "\"tail_edges_flushed\":true"
              << "}\n";
}

std::vector<double> read_matrix(
    const std::string& path,
    std::uint32_t node_count) {
    const std::uint64_t expected =
        static_cast<std::uint64_t>(node_count) * node_count;
    std::vector<double> matrix(static_cast<std::size_t>(expected));
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("cannot open matrix file: " + path);
    }
    const std::streamoff size = input.tellg();
    if (size < 0 || static_cast<std::uint64_t>(size) != expected * sizeof(double)) {
        throw std::runtime_error("matrix file size does not match n*n*8");
    }
    input.seekg(0, std::ios::beg);
    input.read(reinterpret_cast<char*>(matrix.data()),
               static_cast<std::streamsize>(expected * sizeof(double)));
    if (!input) {
        throw std::runtime_error("short read from matrix file");
    }
    return matrix;
}

int usage() {
    std::cerr
        << "usage:\n"
        << "  stable_hac_native dense-build --n N --matrix FILE --out FILE\n"
        << "  stable_hac_native edges-build --n N --edges FILE --out FILE\n"
        << "  stable_hac_native bench --n N [--ties] [--repeat R]\n";
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            return usage();
        }
        const std::string command = argv[1];
        std::uint32_t node_count = 0;
        std::string matrix_path;
        std::string edges_path;
        std::string output_path;
        bool ties = false;
        int repeat = 1;
        for (int index = 2; index < argc; ++index) {
            const std::string option = argv[index];
            auto require_value = [&](const char* name) -> std::string {
                if (index + 1 >= argc) {
                    throw std::runtime_error(std::string("missing value for ") + name);
                }
                return argv[++index];
            };
            if (option == "--n") {
                node_count = static_cast<std::uint32_t>(std::stoul(require_value("--n")));
            } else if (option == "--matrix") {
                matrix_path = require_value("--matrix");
            } else if (option == "--edges") {
                edges_path = require_value("--edges");
            } else if (option == "--out") {
                output_path = require_value("--out");
            } else if (option == "--ties") {
                ties = true;
            } else if (option == "--repeat") {
                repeat = std::stoi(require_value("--repeat"));
            } else {
                throw std::runtime_error("unknown option: " + option);
            }
        }
        if (node_count == 0 && command != "bench") {
            throw std::runtime_error("--n must be positive");
        }
        Stats stats;
        std::vector<std::uint32_t> root_sizes;
        std::vector<Edge> selected;
        std::vector<Edge> output;
        const std::uint64_t matrix_bytes =
            static_cast<std::uint64_t>(node_count) * node_count * sizeof(double);
        if (command == "dense-build") {
            if (matrix_path.empty() || output_path.empty()) {
                return usage();
            }
            const std::vector<double> matrix = read_matrix(matrix_path, node_count);
            const auto start = std::chrono::steady_clock::now();
            selected = boruvka_dense(matrix, node_count, stats, root_sizes);
            finish_selected(node_count, selected, output, stats);
            const auto stop = std::chrono::steady_clock::now();
            stats.elapsed_seconds =
                std::chrono::duration<double>(stop - start).count();
            write_edges(output_path, output);
            const std::size_t roots = static_cast<std::size_t>(
                std::count_if(root_sizes.begin(), root_sizes.end(),
                              [](std::uint32_t value) { return value > 0; }));
            const std::uint64_t state_bytes =
                static_cast<std::uint64_t>(node_count) *
                (sizeof(EdgeKey) + 3 * sizeof(std::uint32_t) + sizeof(Edge));
            print_stats(stats, node_count, roots, state_bytes, matrix_bytes, "dense");
            return 0;
        }
        if (command == "edges-build") {
            if (edges_path.empty() || output_path.empty()) {
                return usage();
            }
            const auto start = std::chrono::steady_clock::now();
            selected = boruvka_edges_file(edges_path, node_count, stats, root_sizes);
            finish_selected(node_count, selected, output, stats);
            const auto stop = std::chrono::steady_clock::now();
            stats.elapsed_seconds =
                std::chrono::duration<double>(stop - start).count();
            write_edges(output_path, output);
            const std::size_t roots = static_cast<std::size_t>(
                std::count_if(root_sizes.begin(), root_sizes.end(),
                              [](std::uint32_t value) { return value > 0; }));
            const std::uint64_t state_bytes =
                static_cast<std::uint64_t>(node_count) *
                    (sizeof(EdgeKey) + 3 * sizeof(std::uint32_t) + sizeof(Edge)) +
                (1u << 16) * sizeof(Edge);
            print_stats(stats, node_count, roots, state_bytes, matrix_bytes, "edges");
            return 0;
        }
        if (command == "bench") {
            if (node_count < 2) {
                throw std::runtime_error("--n must be at least 2");
            }
            double best_elapsed = std::numeric_limits<double>::infinity();
            Stats best_stats;
            std::vector<std::uint32_t> best_roots;
            for (int iteration = 0; iteration < repeat; ++iteration) {
                Stats current;
                std::vector<std::uint32_t> roots;
                std::vector<Edge> candidate;
                const auto start = std::chrono::steady_clock::now();
                candidate = boruvka_synthetic(node_count, ties, current, roots);
                std::vector<Edge> canonical;
                finish_selected(node_count, candidate, canonical, current);
                const auto stop = std::chrono::steady_clock::now();
                current.elapsed_seconds =
                    std::chrono::duration<double>(stop - start).count();
                if (current.elapsed_seconds < best_elapsed) {
                    best_elapsed = current.elapsed_seconds;
                    best_stats = current;
                    best_roots = roots;
                }
            }
            const std::size_t roots = static_cast<std::size_t>(
                std::count_if(best_roots.begin(), best_roots.end(),
                              [](std::uint32_t value) { return value > 0; }));
            const std::uint64_t state_bytes =
                static_cast<std::uint64_t>(node_count) *
                (sizeof(EdgeKey) + 3 * sizeof(std::uint32_t) + sizeof(Edge));
            print_stats(best_stats, node_count, roots, state_bytes, matrix_bytes,
                        ties ? "bench-ties" : "bench");
            return 0;
        }
        return usage();
    } catch (const std::exception& error) {
        std::cerr << "{\"status\":\"error\",\"error\":\"" << error.what() << "\"}\n";
        return 1;
    }
}

