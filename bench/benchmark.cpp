#include "graph_agg.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

long peak_rss_bytes() {
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (line.rfind("VmHWM:", 0) == 0) {
      return std::atol(line.c_str() + 6) * 1024;
    }
  }
  return -1;
}

template <typename T>
size_t byte_count(const std::vector<T>& values) {
  return values.size() * sizeof(T);
}

double compare_values(const std::vector<double>& got,
                      const std::vector<double>& want,
                      const char* name) {
  if (got.size() != want.size()) {
    std::printf("GATE FAIL: %s size mismatch\n", name);
    return std::numeric_limits<double>::infinity();
  }
  double worst = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double diff = std::fabs(got[i] - want[i]);
    const double relative =
        diff / std::max(1.0, std::fabs(want[i]));
    worst = std::max(worst, relative);
  }
  return worst;
}

gagg::Graph make_graph(size_t edges, uint32_t nodes, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> value(-4.0, 4.0);
  gagg::Graph graph;
  graph.num_nodes = nodes;
  graph.node_attr.resize(nodes);
  for (double& attr : graph.node_attr) attr = value(rng);

  graph.edge_id.resize(edges);
  graph.src.resize(edges);
  graph.dst.resize(edges);
  graph.edge_attr.resize(edges);
  std::iota(graph.edge_id.begin(), graph.edge_id.end(), uint32_t{0});
  std::shuffle(graph.edge_id.begin(), graph.edge_id.end(), rng);

  for (size_t slot = 0; slot < edges; ++slot) {
    graph.src[slot] = static_cast<uint32_t>(rng() % nodes);
    graph.dst[slot] = static_cast<uint32_t>(rng() % nodes);
    graph.edge_attr[slot] = value(rng);
  }

  const size_t hub_edges =
      edges < 1000000 ? edges / 2 : static_cast<size_t>(1000000);
  for (size_t slot = edges - hub_edges; slot < edges; ++slot) {
    graph.dst[slot] = 0;
  }
  const size_t special = std::min<size_t>(edges, 4096);
  for (size_t slot = 0; slot < special; slot += 4) {
    graph.src[slot] = static_cast<uint32_t>(slot % nodes);
    graph.dst[slot] = graph.src[slot];
  }
  for (size_t slot = 1; slot + 1 < special; slot += 4) {
    graph.src[slot] = 0;
    graph.dst[slot] = 1 % nodes;
    graph.src[slot + 1] = 0;
    graph.dst[slot + 1] = 1 % nodes;
    graph.edge_attr[slot + 1] = graph.edge_attr[slot];
  }
  return graph;
}

std::vector<gagg::Shard> make_shards(size_t edges, std::mt19937_64& rng) {
  std::vector<size_t> sizes = {
      0, 1, edges / 7, 3, edges / 3, 0, edges / 5, 17, edges / 11, 2};
  std::vector<gagg::Shard> shards;
  size_t position = 0;
  for (size_t requested : sizes) {
    const size_t remaining = edges - position;
    const size_t take =
        requested < remaining ? requested : remaining;
    shards.push_back({position, position + take});
    position += take;
  }
  if (position < edges) {
    shards.push_back({position, edges});
  } else if (shards.empty()) {
    shards.push_back({0, 0});
  }
  std::shuffle(shards.begin(), shards.end(), rng);
  return shards;
}

}  // namespace

int main(int argc, char** argv) {
  const size_t edges =
      argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 20000000;
  const uint64_t nodes64 =
      argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1000000;
  if (nodes64 == 0 || nodes64 > std::numeric_limits<uint32_t>::max()) {
    std::fputs("nodes must be in [1, 2^32-1]\n", stderr);
    return 2;
  }
  if (edges > std::numeric_limits<uint32_t>::max()) {
    std::fputs("edge count exceeds uint32 edge-id capacity\n", stderr);
    return 2;
  }
  const uint32_t nodes = static_cast<uint32_t>(nodes64);

  std::mt19937_64 rng(4175);
  gagg::Graph graph = make_graph(edges, nodes, rng);
  const std::vector<gagg::Shard> shards = make_shards(edges, rng);
  std::vector<double> grad(nodes);
  std::uniform_real_distribution<double> value(-4.0, 4.0);
  for (double& item : grad) item = value(rng);

  const size_t attr_bytes =
      byte_count(graph.node_attr) + byte_count(graph.edge_attr);
  const size_t input_bytes =
      attr_bytes + byte_count(graph.edge_id) + byte_count(graph.src) +
      byte_count(graph.dst) + byte_count(grad);

  const auto start = std::chrono::steady_clock::now();
  const gagg::Result result = gagg::aggregate(graph, shards, grad);
  const auto stop = std::chrono::steady_clock::now();
  const double seconds =
      std::chrono::duration<double>(stop - start).count();
  const double throughput = static_cast<double>(edges) / seconds;
  const long peak = peak_rss_bytes();

  const size_t output_bytes =
      byte_count(result.edge_contrib) + byte_count(result.node_state) +
      byte_count(result.in_deg) + byte_count(result.out_deg) +
      byte_count(result.grad_node) + byte_count(result.grad_edge);
  const long transient =
      peak > 0 ? peak - static_cast<long>(input_bytes + output_bytes) : -1;

  const gagg::Result want = gagg::ref::aggregate_exact(graph, grad);
  const double error_contrib =
      compare_values(result.edge_contrib, want.edge_contrib, "edge_contrib");
  const double error_state =
      compare_values(result.node_state, want.node_state, "node_state");
  const double error_grad_node =
      compare_values(result.grad_node, want.grad_node, "grad_node");
  const double error_grad_edge =
      compare_values(result.grad_edge, want.grad_edge, "grad_edge");
  const bool degrees_equal =
      result.in_deg == want.in_deg && result.out_deg == want.out_deg;

  const double mib = 1024.0 * 1024.0;
  std::printf("edges                    : %zu\n", edges);
  std::printf("nodes                    : %u\n", nodes);
  std::printf("shards                   : %zu (unequal, includes empty)\n",
              shards.size());
  std::printf("time (fwd+bwd+identity)  : %.6f s\n", seconds);
  std::printf("throughput               : %.1f M edges/s\n",
              throughput / 1e6);
  std::printf("node+edge attribute bytes: %.1f MiB\n", attr_bytes / mib);
  std::printf("all input bytes          : %.1f MiB\n", input_bytes / mib);
  std::printf("required output bytes    : %.1f MiB\n", output_bytes / mib);
  std::printf("peak RSS                 : %.1f MiB\n", peak / mib);
  if (transient >= 0) {
    std::printf("transient working bytes  : %.1f MiB\n", transient / mib);
    std::printf("transient / attr         : %.3f (gate <= 1.5)\n",
                static_cast<double>(transient) / attr_bytes);
    std::printf("peak / (input+output)    : %.3f\n",
                static_cast<double>(peak) / (input_bytes + output_bytes));
  } else {
    std::puts("peak RSS unavailable on this platform");
  }
  std::printf("max rel err contrib      : %.3g\n", error_contrib);
  std::printf("max rel err state        : %.3g\n", error_state);
  std::printf("max rel err grad_node    : %.3g\n", error_grad_node);
  std::printf("max rel err grad_edge    : %.3g\n", error_grad_edge);

  int failures = 0;
  const bool measurable = edges >= 100000;
  if (measurable && !(throughput >= 3e6)) {
    std::puts("GATE FAIL: throughput < 3M edges/s");
    ++failures;
  }
  if (measurable && transient >= 0 &&
      static_cast<double>(transient) > 1.5 * static_cast<double>(attr_bytes)) {
    std::puts("GATE FAIL: transient working memory > 1.5x attributes");
    ++failures;
  }
  if (!measurable) {
    std::puts("PERFORMANCE GATES SKIPPED: edge count below 100k");
  }
  const double max_error =
      std::max({error_contrib, error_state, error_grad_node, error_grad_edge});
  if (!(max_error <= 1e-6)) {
    std::puts("GATE FAIL: sharded result differs from exact reference > 1e-6");
    ++failures;
  }
  if (!degrees_equal) {
    std::puts("GATE FAIL: degree statistics differ from exact reference");
    ++failures;
  }
  if (failures == 0) std::puts("ALL BENCHMARK GATES PASSED");
  return failures == 0 ? 0 : 1;
}
