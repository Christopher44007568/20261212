# Sharded Graph Message Aggregation

C++17 implementation of exact forward/backward message aggregation when the
edge table is split into unequal worker shards. Shards may be empty; edge
identity is the durable `edge_id`, not `(src, dst)`.

## API

`include/graph_agg.h` defines columnar `Graph`, `Shard`, and `Result`.
`gagg::aggregate(graph, shards, grad_state)` returns:

- `edge_contrib[id]`: message contribution for every edge identity
- `node_state[v]`: mean inbound message, exactly zero for isolated nodes
- `in_deg[v]`, `out_deg[v]`: global record counts
- `grad_node[u]`: reverse gradient for each node attribute
- `grad_edge[id]`: reverse gradient for each edge attribute

For edge record `e`:

```text
message(e)        = node_attr[src[e]] * edge_attr[e]
edge_contrib[id]  = message(e)
node_state[v]     = sum(message(e) for dst[e] == v) / in_deg[v]

grad_edge[id]     = grad_state[dst[e]] * node_attr[src[e]] / in_deg[dst[e]]
grad_node[src[e]] += grad_state[dst[e]] * edge_attr[e] / in_deg[dst[e]]
```

`gagg::ref::aggregate_exact` is the single-machine reference. It ignores
shards, processes slots in storage order, and accumulates in `long double`.

## Edge Cases

- Edge ids must be a permutation of `[0, E)`. Uniqueness and endpoint bounds
  are audited in the timed aggregation pass.
- Self-loops, parallel edges, and byte-identical records keep separate ids
  and each contributes once to messages, degrees, and gradients.
- Non-empty shards must tile `[0, E)` exactly once. Empty shards are legal;
  gaps, overlaps, reversed ranges, and dropped tail records are rejected.
- Degrees are counted globally before messages, so an empty shard cannot
  change a normalization denominator.
- `node_attr` and `edge_attr` are never modified. Every run writes fresh
  outputs and therefore cannot observe stale messages.
- Node labels need not be contiguous in storage order; a permutation of node
  labels produces the same graph results up to the labeling.

## Build and Validate

```bash
make test
make bench
```

`make test` covers isolated nodes, empty/middle edge shards, duplicate edge
records, self-loops, parallel edges, a 50k-degree hub, node permutation,
invalid partitions, determinism, and stale-writeback rejection.

`make bench` defaults to 20,000,000 edges and 1,000,000 nodes. Optional
arguments set edge and node counts:

```bash
./build/benchmark 5000000 250000
```

The gate is at least 3,000,000 edges/s for forward + backward + identity
audit, transient working memory at most 1.5x `node_attr + edge_attr` bytes,
and all result arrays within `1e-6` of the exact reference.

The implementation stores one identity-audit bit per edge (`E/8` bytes) and
`O(N)` accumulators. Required output arrays are the dominant memory. No
per-shard graph copies are made.

## Layout

- `include/graph_agg.h`: public data structures and API
- `src/graph_agg.cpp`: sharded implementation and exact reference
- `tests/test_correctness.cpp`: hostile-input correctness suite
- `bench/benchmark.cpp`: throughput, memory, and accuracy gates
