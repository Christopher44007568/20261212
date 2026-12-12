#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace gagg {

// Columnar graph storage. The slot index is a storage location; edge_id is
// the durable identity used by every per-edge output. Parallel edges,
// self-loops, and byte-identical records remain distinct identities.
struct Graph {
  uint64_t num_nodes = 0;
  std::vector<uint32_t> edge_id;
  std::vector<uint32_t> src;
  std::vector<uint32_t> dst;
  std::vector<double> edge_attr;
  std::vector<double> node_attr;

  size_t num_edges() const { return edge_id.size(); }
};

// Half-open range [begin, end) over edge record slots. Shards may be empty
// and have arbitrary sizes, but together they must tile [0, E) exactly.
struct Shard {
  size_t begin = 0;
  size_t end = 0;
};

struct Result {
  std::vector<double> edge_contrib;
  std::vector<double> node_state;
  std::vector<uint32_t> in_deg;
  std::vector<uint32_t> out_deg;
  std::vector<double> grad_node;
  std::vector<double> grad_edge;
};

// Forward:
//   message(e)       = node_attr[src[e]] * edge_attr[e]
//   edge_contrib[id] = message(e)
//   node_state[v]    = sum_{e:dst[e]=v} message(e) / in_deg[v]
//
// Backward (degrees are constants):
//   grad_edge[id] = grad_state[dst[e]] * node_attr[src[e]] / in_deg[dst[e]]
//   grad_node[u] += grad_state[dst[e]] * edge_attr[e] / in_deg[dst[e]]
//
// Isolated nodes have state and gradient zero. Degrees are global counts
// over edge records, including every self-loop and parallel edge. Edge ids
// must be a permutation of [0, E); uniqueness is audited during the measured
// aggregation pass.
Result aggregate(const Graph& graph, const std::vector<Shard>& shards,
                 const std::vector<double>& grad_state);

namespace ref {
// Exact single-machine reference. It uses long-double accumulation and slot
// order, and is intentionally independent of sharding.
Result aggregate_exact(const Graph& graph,
                       const std::vector<double>& grad_state);
}  // namespace ref

}  // namespace gagg
