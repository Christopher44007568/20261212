# stable-hac — 确定性单链接层次聚类

从空仓库交付的精确层次聚类实现。距离对可以来自多个 worker、任意分片顺序、
重复记录或恢复快照，最终只产生一套稳定编号。核心输出包括：

- 每个簇的稳定成员集合与由成员集合派生的稳定 `cluster_id`；
- 规范合并顺序、平局组身份 `tie_id`、组内序号 `tie_rank`；
- IEEE-754 精确层次高度 `height_bits`、`height_repr` 和数值 `height`；
- 每个高度的阈值划分 `levels`，以及任意阈值切分 `cut()`；
- 分片、重复对、自环对、平局复核、尾边刷新和输入指纹统计。

默认算法是精确单链接（single linkage）。每条无向距离边按

```text
(height, 较小叶身份, 较大叶身份)
```

形成全序后执行规范 Kruskal。节点输入顺序、分片到达顺序、同一距离值的重复出现
都不会改变合并树。浮点高度先规范 `-0.0 -> 0.0`，再以 64 位位模式识别精确平局。

## 快速开始

```bash
./run_tests.sh
./benchmark.py --strict
```

无第三方运行时依赖，需要 Python 3.10+。原生性能路径需要 `g++`（C++17）。
如环境提供 pip，也可执行 `python3 -m pip install -e .` 安装包和 `stable-hac`
命令；不安装时可直接在仓库根目录使用 `python3 -m stable_hac`。

```python
from stable_hac import cluster, reference_hierarchy

pairs = [
    ("a", "b", 1.0),
    ("b", "c", 1.0),
    ("a", "c", 3.0),
    ("c", "d", 2.0),
]
hierarchy = cluster(["a", "b", "c", "d"], pairs=pairs)

for merge in hierarchy.merges:
    print(
        merge.step,
        merge.height,
        merge.members,
        merge.cluster_id,
        merge.tie_id,
        merge.tie_rank,
    )

assert hierarchy.run_fingerprint == reference_hierarchy(
    ["a", "b", "c", "d"], pairs=pairs
).run_fingerprint
```

`merges` 是规范二合并序列。`members` 按叶身份规范排序，`cluster_id` 是成员身份
列表的 SHA-256 前缀。相同成员集合在重跑或分片重排后得到相同编号；`run_fingerprint`
覆盖输入、合并边、子簇编号、高度位模式和根集合。

## 输入形式

`cluster()` 接受一种距离来源：

```python
cluster(nodes, pairs=[(left, right, distance), ...])
cluster(nodes, matrix=dense_square_matrix)
cluster(nodes, condensed=upper_triangle_vector)  # n 可由 nodes 长度推出
cluster(nodes, shards=[shard_1, shard_2, ...], shard_ids=["a", "b"])
```

`pairs` 也可以是 `{(left, right): distance}` 映射，或带
`left/a`、`right/b`、`distance/height/d` 字段的映射序列。端点可以是叶 ID，
也可以是无歧义的位置索引。

初始簇输入支持空簇和单点簇：

```python
hierarchy = cluster(
    clusters=[
        {"id": "empty", "members": []},
        {"id": "one", "members": [10]},
        {"id": "two", "members": [20, 21]},
    ],
    pairs=[("one", "two", 1.5)],
)

assert hierarchy.stats["ignored_empty_clusters"] == ["empty"]
assert hierarchy.stats["initial_clusters"][1] == {
    "id": "two",
    "members": [20, 21],
}
```

空簇不进入距离图，但会在 `ignored_empty_clusters` 与
`ignored_empty_cluster_count` 中留下身份。非空簇是活动叶，单点簇不需要自距离。
`initial_clusters` 保留活动叶的原始成员载荷；层次合并的 `members` 使用活动叶 ID。

## 确定性与平局契约

- 叶身份先编码为类型敏感、规范化的键。字符串、整数、浮点、布尔和 JSON 值不会
  因 Python 的 `True == 1` 等语义发生身份合并。
- 每个无向对只保留一条记录。完全相同的重复记录计入 `duplicate_pair_records`，
  不会重复计边。
- 同一无向对出现不同距离时默认抛出 `ConflictingDistanceError`。可用
  `conflict_tolerance` 接受相对误差内的重复报告；此时总是保留较小的规范高度，
  因而结果仍与到达顺序无关。
- 自环对（同一叶到自身）计入 `self_pair_records` 并被忽略，不参与平局或高度。
- 高度完全相同的合并进入同一 `TieGroup`。`tie_id` 由高度位模式和该组边的稳定
  身份共同派生，`tie_rank` 从 1 开始。
- 构建结束后重新检查每个平局组的高度位模式，
  `tie_recheck_count` / `tie_recheck_failures` 记录复核成本和结果。
- 缺失边形成断开森林。所有尾簇都进入 `roots`，不会被静默丢弃；`status` 为
  `disconnected`。完整稠密图通常得到一个根，`status` 为 `ok`。

`0.0`、`-0.0` 视为同一高度。`NaN`、`+Inf`、`-Inf` 和不可解释的距离均被拒绝，
不会被当作零或极大值。

## 分片与恢复

`HierarchyBuilder` 只按无向对去重，不依赖分片顺序：

```python
from stable_hac import HierarchyBuilder

builder = HierarchyBuilder(["a", "b", "c", "d"])
builder.feed_shard([("a", "b", 1.0)], shard_id="source-a")

snapshot = builder.snapshot()
restored = HierarchyBuilder.from_snapshot(snapshot, expected_nodes=["a", "b", "c", "d"])
restored.feed_shard([("c", "d", 1.0)], shard_id="source-b")

hierarchy = restored.finish()
```

同一 `shard_id` 的完全相同记录重放是幂等的；相同 ID 携带不同数据会被拒绝。
快照包含叶集合、唯一边表、分片指纹、计数器和 SHA-256 校验和。恢复时可传
`expected_nodes` 校验叶集合。快照损坏或叶集合不符会抛出 `SnapshotError`。

`snapshot()` 是为中断恢复显式保存的边状态；正常稠密计算不需要它。不要把
恢复快照大小和下面的在线工作集大小混为一谈。

## 原生稠密路径

`cpp/stable_hac.cpp` 实现精确的有界状态稠密路径：

1. 每轮 Borůvka 对每个当前簇选择
   `(height, 较小叶索引, 较大叶索引)` 最小的出边；
2. 只保留 `O(n)` 的并查集、每簇最佳边和本轮候选边；
3. 对选中边再执行一次规范 Kruskal，得到与全量规范边序完全相同的合并序列；
4. 输出每条合并边的两个叶端点和精确高度，编号与成员由同一成员集合规则重建。

```bash
make
./build/stable_hac_native dense-build \
  --n 4096 --matrix matrix.bin --out merges.bin
```

`matrix.bin` 是行主序 `double[n*n]`。`merges.bin` 是连续的
`uint32 left, uint32 right, double height` 记录，顺序就是规范合并顺序。

Python 中也可显式使用同一路径：

```python
from stable_hac import cluster_dense, cluster_dense_native

fast = cluster_dense_native(matrix, nodes)
reference = cluster_dense(matrix, nodes, backend="python")

assert [m.members for m in fast.merges] == [m.members for m in reference.merges]
assert [m.cluster_id for m in fast.merges] == [m.cluster_id for m in reference.merges]
assert [m.height for m in fast.merges] == [m.height for m in reference.merges]
assert fast.run_fingerprint == reference.run_fingerprint
```

原生包装重建的成员、合并顺序、`cluster_id`、`tie_id`、`tie_rank`、高度和
`run_fingerprint` 与 Python 规范路径一致。原生路径不保留完整边表，而是在第一轮
把所有距离对折叠为可交换的 256 位边指纹；叶身份摘要与边指纹共同形成
`input_fingerprint`。`hierarchy.backend_stats` 保留完整唯一距离对、实际比较对和
轮数统计，不进入规范报告，因此 `to_dict()` 仍与 Python 路径逐字段相同。

`cluster_dense(..., backend="auto")` 是默认行为：至少 256 个叶且没有 Python-only
选项时自动使用原生路径，否则使用纯 Python 规范路径。需要强制慢参考时传
`backend="python"`；需要强制原生时传 `backend="native"`。

稀疏或显式边分片可使用：

```bash
./build/stable_hac_native edges-build \
  --n 1000000 --edges edges.bin --out merges.bin
```

边文件同样是连续的 16 字节记录。原生边路径每轮顺序重读文件，只保留
`O(n)` 状态，不保存完整距离矩阵。

## 性能与存储验收

```bash
./benchmark.py --nodes 4096 --repeat 5 --strict
```

基准同时跑普通距离和 19 档大量平局负载。每轮计时包含：

- 每对距离的高度有效性检查、规范端点比较和平局键比较；
- 每簇最小出边复核；
- 选中边的规范排序与最终 Kruskal；
- 合并数和根数完整性检查。

本次环境实测（Ubuntu 26.04，Python 3.14.4，g++ 15.2，单进程）：

| 指标 | 结果 | 门槛 |
| --- | ---: | ---: |
| 普通负载唯一距离对吞吐中位数 | 约 64,893,200 对/秒 | ≥ 2,000,000 |
| 普通负载实际比较对吞吐中位数 | 约 342,676,000 对/秒 | ≥ 2,000,000 |
| 大量平局负载唯一距离对吞吐中位数 | 约 142,032,000 对/秒 | ≥ 2,000,000 |
| 最大在线状态 / 完整 `n²` 矩阵字节数 | 0.00183105（0.183%） | < 0.35 |
| 尾边全部刷新 | true | true |
| 稠密图合并数 / 根数 | `n-1` / `1` | 完整 |

完整报告见 [artifacts/benchmark-report.json](artifacts/benchmark-report.json)。
整体验收入口为 `./run_acceptance.sh`，报告写入
[artifacts/acceptance-report.json](artifacts/acceptance-report.json)。

这里的存储比只统计原生计算自身的并查集、每簇最佳边和当前候选边，不把用户提供
的矩阵输入、显式恢复快照或边输入文件重复计入。正常稠密计算不会创建与完整矩阵
同规模的临时距离结构。

速度统计不使用到达顺序捷径：

- 每个无向对只比较一次唯一距离身份；重复边不增加 `unique_distance_pairs`；
- 每轮平局都用完整 `(height, lower, upper)` 键复核，不允许“先到先赢”；
- 最终必须输出 `n-1` 条稠密合并，否则基准失败；
- `tail_edges_flushed` 必须为 true，尾边和尾簇缺失会使基准失败；
- 平局复核和有限候选边交换都包含在计时范围内，不放入未计时预计算。

## 输出示例

```json
{
  "schema_version": "stable-hac/1.0",
  "status": "ok",
  "linkage": "single",
  "merges": [
    {
      "step": 0,
      "height": 1.0,
      "height_bits": "000000000000f03f",
      "height_repr": "0x1.0000000000000p+0",
      "cluster_id": "c_7fa102393304904ecf6d",
      "left_id": "c_8827ddf869622b2aa515",
      "right_id": "c_db81cd454fa9e652dc4c",
      "members": ["a", "b"],
      "tie_id": "t_5251d2acf7aea4d9ba15",
      "tie_rank": 1,
      "tie_size": 1,
      "edge": {
        "id": "e_7fa102393304904ecf6dc2b5",
        "height_bits": "000000000000f03f"
      }
    }
  ],
  "tie_groups": [],
  "roots": ["c_a21b482d7f86a9e95f75"],
  "run_fingerprint": "...",
  "stats": {}
}
```

完整字段由 `hierarchy.to_dict()` 生成，包含 `leaves`、`levels`、
`tie_groups`、全部合并记录和统计。`height_bits` 用于跨进程精确比较；
`height_repr` 是 Python `float.hex()` 表示；普通 `height` 便于消费。

## 命令行

```bash
# JSON
python3 -m stable_hac hierarchy.json --pretty

# JSONL 分片，每行可带 shard_id
python3 -m stable_hac shards.jsonl --format jsonl --output report.json

# 额外输出某个高度阈值下的稳定簇
python3 -m stable_hac hierarchy.json --cut 1.5
```

JSON 输入可包含 `nodes`、`pairs`、`matrix`、`condensed`、`n` 或 `shards`。
JSONL 的每一行可以是 `[left, right, distance]`、边记录、shard 信封，或包含
`nodes` 的节点行。错误以 JSON 写入 stderr，退出码为 2。

## 目录

```text
stable_hac/                 公共 Python 包
  model.py                  不可变结果模型、稳定 ID 和高度位模式
  core.py                   摄取、去重、规范 Kruskal、分片和快照
  reference.py              独立的整批慢参考
  native.py                 原生稠密路径的 Python 桥
  cli.py / __main__.py      JSON/JSONL 命令行
hierarchical_clustering/    兼容导入包名
cpp/stable_hac.cpp          O(n) 状态 Borůvka + 规范 Kruskal 原生路径
tests/                      边界、平局、分片、恢复、CLI、差分和原生差分测试
benchmark.py                2M 对/秒与 35% 存储门槛
acceptance.py               一键正确性 + 性能验收
run_tests.sh                构建并运行全部测试
run_acceptance.sh           刷新验收报告
```
