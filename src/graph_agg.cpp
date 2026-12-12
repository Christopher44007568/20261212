#include "graph_agg.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace gagg {

namespace {

[[noreturn]] void fail(const std::string& message) {
  throw std::runtime_error("gagg: " + message);
}

void validate_columns(const Graph& graph) {
  const size_t edges = graph.num_edges();
  if (graph.src.size() != edges || graph.dst.size() != edges ||
      graph.edge_attr.size() != edges) {
    fail("edge record arrays have mismatched lengths");
  }
  if (graph.node_attr.size() != graph.num_nodes) {
    fail("node_attr length != num_nodes");
  }
}

// Empty shards carry no records. They are skipped only after their range is
// checked, so an empty shard can never alter coverage or a degree count.
void validate_shards(const std::vector<Shard>& shards, size_t edges) {
  std::vector<Shard> ordered(shards);
  std::sort(ordered.begin(), ordered.end(), [](const Shard& a, const Shard& b) {
    if (a.begin != b.begin) return a.begin < b.begin;
    return a.end < b.end;
  });

  size_t covered = 0;
  for (const Shard& shard : ordered) {
    if (shard.end < shard.begin) fail("shard has end < begin");
    if (shard.begin > edges || shard.end > edges) {
      fail("shard lies outside [0, E)");
    }
    if (shard.begin == shard.end) continue;
    if (shard.begin != covered) {
      fail("shards do not tile [0, E) exactly once (gap/overlap at " +
           std::to_string(covered) + ")");
    }
    covered = shard.end;
  }
  if (covered != edges) {
    fail("shards drop the edge tail: covered " + std::to_string(covered) +
         " of " + std::to_string(edges) + " records");
  }
}

void check_edge_identity_and_degrees(const Graph& graph,
                                     const std::vector<Shard>& shards,
                                     Result& result) {
  const size_t edges = graph.num_edges();
  uint32_t largest_id = 0;
  for (uint32_t id : graph.edge_id) largest_id = std::max(largest_id, id);
  if (edges != 0 && static_cast<uint64_t>(largest_id) + 1 > edges) {
    fail("edge ids must be a permutation of [0, E)");
  }

  std::vector<uint64_t> seen((edges + 63) / 64, 0);
  for (const Shard& shard : shards) {
    for (size_t slot = shard.begin; slot < shard.end; ++slot) {
      const uint32_t id = graph.edge_id[slot];
      const uint32_t src = graph.src[slot];
      const uint32_t dst = graph.dst[slot];
      if (src >= graph.num_nodes || dst >= graph.num_nodes) {
        fail("edge endpoint out of range");
      }

      uint64_t& word = seen[id >> 6];
      const uint64_t bit = uint64_t{1} << (id & 63);
      if ((word & bit) != 0) fail("duplicate edge id " + std::to_string(id));
      word |= bit;

      if (result.in_deg[dst] == std::numeric_limits<uint32_t>::max() ||
          result.out_deg[src] == std::numeric_limits<uint32_t>::max()) {
        fail("degree overflow");
      }
      ++result.in_deg[dst];
      ++result.out_deg[src];
    }
  }
}

}  // namespace

Result aggregate(const Graph& graph, const std::vector<Shard>& shards,
                 const std::vector<double>& grad_state) {
  validate_columns(graph);
  const size_t edges = graph.num_edges();
  const uint64_t nodes = graph.num_nodes;
  if (grad_state.size() != nodes) fail("grad_state length != num_nodes");
  validate_shards(shards, edges);

  Result result;
  result.edge_contrib.assign(edges, 0.0);
  result.node_state.assign(nodes, 0.0);
  result.in_deg.assign(nodes, 0);
  result.out_deg.assign(nodes, 0);
  result.grad_node.assign(nodes, 0.0);
  result.grad_edge.assign(edges, 0.0);

  // Global pre-pass. It makes degree denominators independent of worker
  // partitioning and audits edge identity before any output is trusted.
  check_edge_identity_and_degrees(graph, shards, result);

  // Forward messages are written to fresh output arrays, never back into
  // node_attr or edge_attr.
  for (const Shard& shard : shards) {
    for (size_t slot = shard.begin; slot < shard.end; ++slot) {
      const uint32_t id = graph.edge_id[slot];
      const uint32_t src = graph.src[slot];
      const uint32_t dst = graph.dst[slot];
      const double message = graph.node_attr[src] * graph.edge_attr[slot];
      result.edge_contrib[id] = message;
      result.node_state[dst] += message;
    }
  }
  for (uint64_t node = 0; node < nodes; ++node) {
    if (result.in_deg[node] != 0) {
      result.node_state[node] /= static_cast<double>(result.in_deg[node]);
    }
  }

  // Reverse scatter. Each record contributes once, including self-loops and
  // parallel records with distinct ids.
  for (const Shard& shard : shards) {
    for (size_t slot = shard.begin; slot < shard.end; ++slot) {
      const uint32_t id = graph.edge_id[slot];
      const uint32_t src = graph.src[slot];
      const uint32_t dst = graph.dst[slot];
      const double scaled =
          grad_state[dst] / static_cast<double>(result.in_deg[dst]);
      result.grad_edge[id] = scaled * graph.node_attr[src];
      result.grad_node[src] += scaled * graph.edge_attr[slot];
    }
  }
  return result;
}

namespace ref {

Result aggregate_exact(const Graph& graph,
                       const std::vector<double>& grad_state) {
  validate_columns(graph);
  if (grad_state.size() != graph.num_nodes) fail("grad_state length != num_nodes");

  const size_t edges = graph.num_edges();
  const uint64_t nodes = graph.num_nodes;
  Result result;
  result.edge_contrib.assign(edges, 0.0);
  result.node_state.assign(nodes, 0.0);
  result.in_deg.assign(nodes, 0);
  result.out_deg.assign(nodes, 0);
  result.grad_node.assign(nodes, 0.0);
  result.grad_edge.assign(edges, 0.0);

  std::vector<long double> state_sum(nodes, 0.0L);
  std::vector<long double> grad_sum(nodes, 0.0L);
  for (size_t slot = 0; slot < edges; ++slot) {
    const uint32_t src = graph.src[slot];
    const uint32_t dst = graph.dst[slot];
    if (src >= nodes || dst >= nodes) fail("edge endpoint out of range");
    ++result.in_deg[dst];
    ++result.out_deg[src];
  }
  for (size_t slot = 0; slot < edges; ++slot) {
    const uint32_t src = graph.src[slot];
    const uint32_t dst = graph.dst[slot];
    const uint32_t id = graph.edge_id[slot];
    if (id >= edges) fail("edge id outside [0, E)");
    const long double message =
        static_cast<long double>(graph.node_attr[src]) * graph.edge_attr[slot];
    result.edge_contrib[id] = static_cast<double>(message);
    state_sum[dst] += message;
  }
  for (uint64_t node = 0; node < nodes; ++node) {
    if (result.in_deg[node] != 0) {
      result.node_state[node] = static_cast<double>(
          state_sum[node] / static_cast<long double>(result.in_deg[node]));
    }
  }
  for (size_t slot = 0; slot < edges; ++slot) {
    const uint32_t src = graph.src[slot];
    const uint32_t dst = graph.dst[slot];
    const uint32_t id = graph.edge_id[slot];
    const long double scaled =
        static_cast<long double>(grad_state[dst]) / result.in_deg[dst];
    result.grad_edge[id] = static_cast<double>(scaled * graph.node_attr[src]);
    grad_sum[src] += scaled * graph.edge_attr[slot];
  }
  for (uint64_t node = 0; node < nodes; ++node) {
    result.grad_node[node] = static_cast<double>(grad_sum[node]);
  }
  return result;
}

}  // namespace ref
}  // namespace gagg
