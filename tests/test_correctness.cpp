#include "graph_agg.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
  if (!condition) {
    std::printf("FAIL: %s\n", message.c_str());
    ++failures;
  }
}

double compare_values(const std::vector<double>& got,
                      const std::vector<double>& want,
                      const std::string& name) {
  check(got.size() == want.size(), name + ": size mismatch");
  double worst = 0.0;
  size_t bad = 0;
  for (size_t i = 0; i < got.size() && i < want.size(); ++i) {
    const double diff = std::fabs(got[i] - want[i]);
    worst = std::max(worst, diff);
    if (!(diff <= 1e-6 * std::max(1.0, std::fabs(want[i])))) ++bad;
  }
  check(bad == 0, name + ": " + std::to_string(bad) +
                      " entries exceed tolerance (max raw diff " +
                      std::to_string(worst) + ")");
  return worst;
}

void compare_degrees(const std::vector<uint32_t>& got,
                     const std::vector<uint32_t>& want,
                     const std::string& name) {
  check(got == want, name + ": degree mismatch");
}

void compare_all(const gagg::Result& got, const gagg::Result& want,
                 const std::string& tag) {
  compare_values(got.edge_contrib, want.edge_contrib, tag + ".edge_contrib");
  compare_values(got.node_state, want.node_state, tag + ".node_state");
  compare_degrees(got.in_deg, want.in_deg, tag + ".in_deg");
  compare_degrees(got.out_deg, want.out_deg, tag + ".out_deg");
  compare_values(got.grad_node, want.grad_node, tag + ".grad_node");
  compare_values(got.grad_edge, want.grad_edge, tag + ".grad_edge");
}

struct Rng {
  std::mt19937_64 engine;
  explicit Rng(uint64_t seed) : engine(seed) {}

  uint32_t node(uint32_t low, uint32_t high) {
    return low + static_cast<uint32_t>(engine() % (high - low));
  }

  double value() {
    return std::uniform_real_distribution<double>(-4.0, 4.0)(engine);
  }
};

gagg::Graph make_hostile_graph(uint32_t nodes, Rng& rng) {
  gagg::Graph raw;
  raw.num_nodes = nodes;
  raw.node_attr.resize(nodes);
  for (double& value : raw.node_attr) value = rng.value();

  const uint32_t first_live_node = 16;
  auto add = [&](uint32_t src, uint32_t dst, double attr) {
    raw.src.push_back(src);
    raw.dst.push_back(dst);
    raw.edge_attr.push_back(attr);
  };

  for (int i = 0; i < 150000; ++i) {
    add(rng.node(first_live_node, nodes), rng.node(first_live_node, nodes),
        rng.value());
  }
  for (int i = 0; i < 5000; ++i) {
    const uint32_t node = rng.node(first_live_node, nodes);
    add(node, node, rng.value());
  }
  for (int i = 0; i < 2000; ++i) {
    const uint32_t src = rng.node(first_live_node, nodes);
    const uint32_t dst = rng.node(first_live_node, nodes);
    const int copies = 3 + static_cast<int>(rng.engine() % 8);
    for (int j = 0; j < copies; ++j) add(src, dst, rng.value());
  }
  for (int i = 0; i < 1000; ++i) {
    const uint32_t src = rng.node(first_live_node, nodes);
    const uint32_t dst = rng.node(first_live_node, nodes);
    const double attr = rng.value();
    add(src, dst, attr);
    add(src, dst, attr);
  }
  const uint32_t hub = first_live_node;
  for (int i = 0; i < 50000; ++i) {
    add(rng.node(first_live_node, nodes), hub, rng.value());
  }
  for (int i = 0; i < 200; ++i) add(hub, hub, rng.value());

  // Decouple storage slot from durable edge identity.
  const size_t edges = raw.src.size();
  std::vector<size_t> order(edges);
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), rng.engine);
  std::vector<uint32_t> ids(edges);
  std::iota(ids.begin(), ids.end(), 0);
  std::shuffle(ids.begin(), ids.end(), rng.engine);

  gagg::Graph shuffled;
  shuffled.num_nodes = nodes;
  shuffled.node_attr = raw.node_attr;
  shuffled.edge_id = ids;
  shuffled.src.resize(edges);
  shuffled.dst.resize(edges);
  shuffled.edge_attr.resize(edges);
  for (size_t slot = 0; slot < edges; ++slot) {
    shuffled.src[slot] = raw.src[order[slot]];
    shuffled.dst[slot] = raw.dst[order[slot]];
    shuffled.edge_attr[slot] = raw.edge_attr[order[slot]];
  }
  return shuffled;
}

std::vector<gagg::Shard> make_unequal_shards(size_t edges, Rng& rng) {
  const size_t sizes[] = {0, 1, 7, 0, 33333, 1, 0, 65536, 13, 0, 4096};
  std::vector<gagg::Shard> shards;
  size_t position = 0;
  for (size_t requested : sizes) {
    const size_t take = std::min(requested, edges - position);
    shards.push_back({position, position + take});
    position += take;
  }
  while (edges - position > 1) {
    const size_t take =
        std::min<size_t>(edges - position - 1,
                         1 + (position * 2654435761u) % 30000);
    shards.push_back({position, position + take});
    position += take;
  }
  shards.push_back({position, edges});
  std::shuffle(shards.begin(), shards.end(), rng.engine);
  return shards;
}

void test_mixed_stress_with_node_reordering() {
  Rng rng(20261212);
  gagg::Graph graph = make_hostile_graph(4096, rng);
  const size_t edges = graph.num_edges();

  std::vector<uint32_t> permutation(graph.num_nodes);
  std::iota(permutation.begin(), permutation.end(), 0);
  std::shuffle(permutation.begin(), permutation.end(), rng.engine);

  gagg::Graph permuted;
  permuted.num_nodes = graph.num_nodes;
  permuted.edge_id = graph.edge_id;
  permuted.edge_attr = graph.edge_attr;
  permuted.src.resize(edges);
  permuted.dst.resize(edges);
  permuted.node_attr.resize(graph.num_nodes);
  for (size_t slot = 0; slot < edges; ++slot) {
    permuted.src[slot] = permutation[graph.src[slot]];
    permuted.dst[slot] = permutation[graph.dst[slot]];
  }
  for (uint64_t node = 0; node < graph.num_nodes; ++node) {
    permuted.node_attr[permutation[node]] = graph.node_attr[node];
  }

  std::vector<double> grad(graph.num_nodes);
  for (double& value : grad) value = rng.value();
  std::vector<double> permuted_grad(graph.num_nodes);
  for (uint64_t node = 0; node < graph.num_nodes; ++node) {
    permuted_grad[permutation[node]] = grad[node];
  }

  const std::vector<gagg::Shard> shards =
      make_unequal_shards(edges, rng);
  const gagg::Result got = gagg::aggregate(permuted, shards, permuted_grad);
  const gagg::Result want =
      gagg::ref::aggregate_exact(permuted, permuted_grad);
  compare_all(got, want, "mixed_stress.permuted");

  const gagg::Result original = gagg::ref::aggregate_exact(graph, grad);
  double worst = 0.0;
  size_t bad = 0;
  for (uint64_t node = 0; node < graph.num_nodes; ++node) {
    const double diff =
        std::fabs(got.node_state[permutation[node]] - original.node_state[node]);
    worst = std::max(worst, diff);
    if (diff > 1e-6 * std::max(1.0, std::fabs(original.node_state[node]))) {
      ++bad;
    }
  }
  check(bad == 0, "mixed_stress.node_reordering: " + std::to_string(bad) +
                      " nodes exceed tolerance");
  size_t degree_mismatches = 0;
  for (uint64_t node = 0; node < graph.num_nodes; ++node) {
    if (got.in_deg[permutation[node]] != original.in_deg[node] ||
        got.out_deg[permutation[node]] != original.out_deg[node]) {
      ++degree_mismatches;
    }
  }
  check(degree_mismatches == 0,
        "mixed_stress.node_reordering: degrees changed");
  std::printf("mixed_stress: E=%zu ok (worst reorder diff %.3g)\n", edges,
              worst);
}

void test_empty_shards_do_not_change_denominators() {
  gagg::Graph graph;
  graph.num_nodes = 6;
  graph.node_attr.assign(6, 1.0);
  graph.edge_id = {3, 0, 4, 1, 2};
  graph.src = {0, 0, 1, 2, 1};
  graph.dst = {2, 2, 2, 2, 3};
  graph.edge_attr = {1.0, 2.0, 3.0, 4.0, 5.0};
  const std::vector<double> grad(6, 1.0);

  const std::vector<gagg::Shard> shards = {
      {0, 0}, {2, 2}, {0, 2}, {4, 4}, {2, 4}, {5, 5}, {4, 5}};
  const gagg::Result with_empty = gagg::aggregate(graph, shards, grad);
  const gagg::Result want = gagg::ref::aggregate_exact(graph, grad);
  compare_all(with_empty, want, "empty_shards");
  check(with_empty.in_deg[2] == 4 && with_empty.out_deg[1] == 2,
        "empty_shards: degree denominator or multiplicity changed");
}

void test_parallel_self_loop_and_duplicate_records() {
  gagg::Graph graph;
  graph.num_nodes = 4;
  graph.node_attr = {2.0, 3.0, 7.0, 11.0};
  graph.edge_id = {0, 1, 2, 3};
  graph.src = {0, 0, 1, 1};
  graph.dst = {1, 1, 1, 0};
  graph.edge_attr = {2.0, 2.0, 3.0, 4.0};
  const std::vector<double> grad = {5.0, 7.0, 13.0, 17.0};

  const std::vector<gagg::Shard> shards = {
      {0, 0}, {0, 1}, {1, 1}, {1, 2}, {2, 2}, {2, 3}, {3, 4}, {4, 4}};
  const gagg::Result got = gagg::aggregate(graph, shards, grad);
  const gagg::Result want = gagg::ref::aggregate_exact(graph, grad);
  compare_all(got, want, "parallel_self_loop_duplicate");

  check(got.edge_contrib[0] == 4.0 && got.edge_contrib[1] == 4.0,
        "parallel edges: contributions must stay on distinct ids");
  check(got.edge_contrib[2] == 9.0 && got.edge_contrib[3] == 12.0,
        "self-loop or reverse edge contribution is wrong");
  check(got.in_deg[1] == 3 && got.out_deg[1] == 2,
        "parallel/self-loop degree counts are wrong");
  check(got.node_state[2] == 0.0 && got.node_state[3] == 0.0 &&
            got.grad_node[2] == 0.0 && got.grad_node[3] == 0.0,
        "isolated nodes must remain exactly zero");
}

void test_empty_graph() {
  gagg::Graph graph;
  graph.num_nodes = 10;
  graph.node_attr.assign(10, 1.5);
  const std::vector<double> grad(10, 1.0);
  const gagg::Result result = gagg::aggregate(graph, {{0, 0}, {0, 0}}, grad);
  for (uint64_t node = 0; node < graph.num_nodes; ++node) {
    check(result.node_state[node] == 0.0 &&
              !std::isnan(result.node_state[node]),
          "empty_graph: node_state must be exact zero");
    check(result.in_deg[node] == 0 && result.out_deg[node] == 0,
          "empty_graph: degree must be zero");
    check(result.grad_node[node] == 0.0, "empty_graph: grad_node must be zero");
  }
  check(result.edge_contrib.empty() && result.grad_edge.empty(),
        "empty_graph: edge outputs must be empty");
}

void test_no_stale_writeback() {
  Rng rng(99);
  gagg::Graph graph = make_hostile_graph(256, rng);
  const std::vector<double> node_attr_before = graph.node_attr;
  const std::vector<double> edge_attr_before = graph.edge_attr;
  const std::vector<double> grad(graph.num_nodes, 1.0);
  const std::vector<gagg::Shard> shards =
      make_unequal_shards(graph.num_edges(), rng);

  const gagg::Result first = gagg::aggregate(graph, shards, grad);
  check(graph.node_attr == node_attr_before,
        "stale_writeback: node_attr was mutated");
  check(graph.edge_attr == edge_attr_before,
        "stale_writeback: edge_attr was mutated");

  for (double& value : graph.node_attr) value *= 2.0;
  const gagg::Result second = gagg::aggregate(graph, shards, grad);
  const gagg::Result want = gagg::ref::aggregate_exact(graph, grad);
  compare_all(second, want, "stale_writeback.second_pass");
  for (size_t id = 0; id < graph.num_edges(); ++id) {
    check(std::fabs(second.edge_contrib[id] - 2.0 * first.edge_contrib[id]) <=
              1e-6 * std::max(1.0, std::fabs(second.edge_contrib[id])),
          "stale_writeback: second pass reused old messages");
  }
}

void test_deterministic_and_shard_order_stable() {
  Rng rng(5);
  gagg::Graph graph = make_hostile_graph(256, rng);
  std::vector<double> grad(graph.num_nodes);
  for (double& value : grad) value = rng.value();
  const std::vector<gagg::Shard> shards =
      make_unequal_shards(graph.num_edges(), rng);

  const gagg::Result first = gagg::aggregate(graph, shards, grad);
  const gagg::Result second = gagg::aggregate(graph, shards, grad);
  check(first.node_state == second.node_state &&
            first.edge_contrib == second.edge_contrib &&
            first.grad_node == second.grad_node &&
            first.grad_edge == second.grad_edge,
        "determinism: repeated run is not bitwise identical");

  std::vector<gagg::Shard> reversed = shards;
  std::reverse(reversed.begin(), reversed.end());
  const gagg::Result third = gagg::aggregate(graph, reversed, grad);
  const gagg::Result want = gagg::ref::aggregate_exact(graph, grad);
  compare_all(third, want, "shard_order");
}

void test_invalid_partitions_and_identities_are_rejected() {
  gagg::Graph graph;
  graph.num_nodes = 4;
  graph.node_attr.assign(4, 1.0);
  graph.edge_id = {0, 1, 2};
  graph.src = {0, 1, 2};
  graph.dst = {1, 2, 3};
  graph.edge_attr = {1.0, 1.0, 1.0};
  const std::vector<double> grad(4, 1.0);

  auto rejected = [&](const gagg::Graph& candidate,
                      const std::vector<gagg::Shard>& shards) {
    try {
      (void)gagg::aggregate(candidate, shards, grad);
    } catch (const std::exception&) {
      return true;
    }
    return false;
  };

  check(rejected(graph, {{0, 2}}), "invalid: dropped tail was accepted");
  check(rejected(graph, {{0, 2}, {1, 3}}), "invalid: overlap was accepted");
  check(rejected(graph, {{1, 3}}), "invalid: leading gap was accepted");
  check(rejected(graph, {{0, 2}, {3, 3}}), "invalid: internal gap was accepted");
  check(rejected(graph, {}), "invalid: missing shards were accepted");
  check(rejected(graph, {{0, 3}, {4, 4}}),
        "invalid: empty shard outside [0, E] was accepted");
  check(rejected(graph, {{2, 1}, {0, 3}}),
        "invalid: reversed empty range was accepted");
  check(!rejected(graph, {{0, 0}, {0, 3}, {3, 3}}),
        "valid: empty boundary shards were rejected");

  gagg::Graph duplicate = graph;
  duplicate.edge_id = {0, 0, 2};
  check(rejected(duplicate, {{0, 3}}),
        "invalid: duplicate edge id was merged or accepted");

  gagg::Graph out_of_range = graph;
  out_of_range.edge_id = {0, 1, 7};
  check(rejected(out_of_range, {{0, 3}}),
        "invalid: out-of-range edge id was accepted");

  gagg::Graph bad_endpoint = graph;
  bad_endpoint.dst[2] = 4;
  check(rejected(bad_endpoint, {{0, 3}}),
        "invalid: out-of-range endpoint was accepted");

  gagg::Graph short_column = graph;
  short_column.edge_attr.pop_back();
  check(rejected(short_column, {{0, 3}}),
        "invalid: mismatched columns were accepted");
}

}  // namespace

int main() {
  std::puts("[1/7] mixed stress + node reordering");
  test_mixed_stress_with_node_reordering();
  std::puts("[2/7] empty shards + degree denominators");
  test_empty_shards_do_not_change_denominators();
  std::puts("[3/7] parallel/self-loop/duplicate identities");
  test_parallel_self_loop_and_duplicate_records();
  std::puts("[4/7] empty graph and isolated nodes");
  test_empty_graph();
  std::puts("[5/7] stale write-back");
  test_no_stale_writeback();
  std::puts("[6/7] determinism + shard order");
  test_deterministic_and_shard_order_stable();
  std::puts("[7/7] invalid partitions and identities");
  test_invalid_partitions_and_identities_are_rejected();

  if (failures == 0) {
    std::puts("ALL CORRECTNESS TESTS PASSED");
    return 0;
  }
  std::printf("%d CHECK(S) FAILED\n", failures);
  return 1;
}
