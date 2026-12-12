# 验证结果（uid5-0008）

本次交付为零第三方依赖的 Python + C11 Tensor Train 分片重构组件。复现命令：

```bash
bash run_tests.sh
bash run_acceptance.sh
python3 benchmark.py --runs 5
```

## 最新结果

- `python3 -m unittest discover -s tests -v`：15/15 通过。
- `bash run_acceptance.sh`：12/12 检查通过，退出码 0。
- Decimal 60–90 位集中式参考：随机非整除分片场景最大输出误差 `6.66e-16`，最大逐核梯度误差 `5.33e-15`，均低于 `1e-6`。
- 边界覆盖：零长度维度、单元素维度、空分片/尾块、rank-one 低秩、`1e9` 幅值（输出尺度约 `1.4e27`）、乱序多节点拼接、缺口/重叠拒绝、单 NaN 隔离。
- 性能基准：`100×100×100`、rank `(1,6,6,1)`、1,000,000 元素；最终验收内 3 次中位端到端吞吐约 `9.85e6` 元素/秒，最佳约 `1.01e7` 元素/秒；多次复跑区间约 `9.4e6–1.01e7`。
- 空间：输出为 8,000,000 个 float64（8,000,000 字节），C 核统计的临时 bond/坐标工作区为 232 字节，比例 `2.9e-5`，低于 30% 限制。
- 分片装配与完整稠密核心结果逐元素相同（`max_abs_diff = 0`）。
- 25 组随机维度、秩、切分方式和 mapping 输入的模糊对比全部通过。

机器可读报告：

- `artifacts/acceptance-report.json`
- `artifacts/benchmark-report.json`
- `artifacts/test-report.txt`

## 失败语义

- 区间缺口、重叠、越界或核心身份重复：抛出 `ShardOrderError` / `CoreIdentityError`。
- 默认 `nan_policy="isolate"`：坏核心保留计数和身份，非有限系数隔离，其他核心与梯度保持有限。
- `nan_policy="propagate"`：保留 IEEE NaN/Inf 传播，用于与原始集中式浮点解对照。
- 设置 `TT_RECON_NO_NATIVE=1` 或缺少 C 编译器时，自动使用纯 Python 参考算法；正确性测试覆盖该回退路径。
