# 稀疏主成分白化

零第三方依赖的 C++17 稀疏 PCA / 白化组件。它从可合并充分统计量拟合主方向，
流式输出白化坐标、秩截断重建、标准化解释度、尾部方差和反向梯度，并为方向与
重建生成对整体变号不敏感的身份指纹。

## 交付内容

- `include/spca/spca.hpp`：摘要、配置、方向、模型和白化 API。
- `src/spca.cpp`：Welford 合并统计、确定性特征求解、稀疏截断重拟合、身份、梯度。
- `src/main.cpp`：多分片 CSV/TSV/空白分隔输入的流式 CLI，输出 JSON。
- `tests/test_spca.cpp`：长双精度统计参考、分片、尺度、重复、常量、尾部与梯度测试。
- `tests/test_cli.sh`：端到端 JSON、分片换序、梯度形状与常量列测试。
- `bench/bench_spca.cpp`：特征值吞吐与内部工作集基准。

## 输出契约

一次拟合输出：

- `direction_id`：模型级方向身份；每个分量另有 `direction_id`。
- `reconstruction_id`：重建算子 `sum(lambda_c * v_c v_c^T)` 的身份。
- `loadings`：标准化特征空间中的分量，支持外严格为零。
- `direction`：原始特征单位下的得分方向 `v_j / sigma_j`。
- `whitened`：`W = D^(-1/2) V^T S^(-1) (X - mean)`，每个保留分量方差为 1。
- `reconstructed`：`mean + S V D^(1/2) W` 的秩截断重建。
- `eigenvalues` / `explained_variance`：各分量的标准化方差 `lambda_c`。
- `explained_ratio`：`lambda_c / total_variance`。
- `total_variance`：所有可用特征在标准化空间中的总方差；每个非常量列贡献 1。
- `original_total_variance`：原始单位列方差之和，仅作诊断。
- `tail_variance`：`total_variance - retained_variance`，包含所有未保留列。
- `feature_variance`：每一列的原始单位方差，尾列不会被截掉。
- `support`：每个分量的非零列索引。
- `whiten_gradient`：固定模型下 `dL/dX`，上游梯度为 `dL/dW`。
- `reconstruction_gradient`：固定模型下经 `W=whiten(X)` 的 `dL/dX`。

所有 JSON 数值使用足以无损往返 `double` 的精度。缺失、`NaN` 或无穷值行记为
`rejected_rows`，不进入统计或结果矩阵。

## 算法定义

1. 以可合并 Welford 统计量逐列计算均值、平方偏差和协方差。两节点合并使用
   `delta = mean_B - mean_A`、`C = C_A + C_B + delta delta^T n_A n_B / n`。
2. 若列最大最小差或方差低于相对常量阈值，该列标记为 inactive；空列、全零列、
   常量偏移列不会产生方向。
3. 对至少两行且非常量的列构造相关矩阵。对角线取精确 1，非对角线限制在
   `[-1, 1]`，避免舍入造成的非物理越界。
4. 前 384 个可用特征使用循环 Jacobi 长双精度求解；更大问题使用固定种子的
   确定性幂迭代。不会使用时间、线程调度或输入分片顺序作为随机种子。
5. 当 `max_nonzero_fraction < 1` 时，先取稠密主方向绝对值最大的
   `ceil(fraction * active)` 列，再只在支持上精确重求主方向；支持外严格置零。
   这定义为“截断重拟合”稀疏 PCA。多个分量按 Rayleigh 商和 `lambda v v^T`
   依次 deflate。
6. 每个分量按“最大绝对载荷为正、并列时取最小列号”规范化。整体乘 `-1`
   不改变方向身份或重建身份。

## 精度与不变量

- 测试将分片合并统计量与对整个矩阵的 `long double` 求和比较，严重尺度差异下
  相对误差低于 `2e-7`。
- 分片模型与集中式模型的方向、特征值、白化结果差异低于 `1e-8`。
- 重复样本按真实权重进入统计，不做哈希去重；全体相同的重复样本得到零方向。
- 单位突变通过逐列标准化吸收；尺度为 `1e9`、`1e-9` 或带大常量偏移时，
  标准化方向身份与重建身份保持一致。
- 身份指纹以 `1e-6` 为量化粒度，低于精度目标的抖动不会制造新身份。
- 重建身份使用对分量变号和重排均不变的算子，不通过缓存旧方向规避谱变化。
- 常量列若试图伪造支持，会同时改变 `direction_id`、`support` 和精度测试。

## 内存与吞吐

`Summary` 只保留上三角协方差、均值、平方偏差、最小值和最大值：

- 统计状态为 `cols * (cols + 1) / 2` 个 `double` 加 `O(cols)`。
- 当 `rows >= cols` 时，统计状态不超过输入矩阵的一半。
- 模型只保留 `O(cols * rank)` 的方向和分量信息。
- CLI 逐行读取并在第二轮按行输出，不保存输入矩阵或输出矩阵。
- 基准报告的 peak 是库内部统计量与模型状态；调用者提供的输入和输出缓冲不计入。

实测环境为 Ubuntu 26.04 / Intel Core Ultra 7 265K，`-O3` 单线程：

```text
rows,cols,rank,seconds,mcells_per_s,input_mib,internal_state_mib,internal_state_over_input
250000,8,2,0.024,84.872,15.259,0.002,0.000
62500,32,3,0.026,77.658,15.259,0.009,0.001
25000,64,4,0.056,28.337,12.207,0.025,0.002
10000,160,4,0.723,2.213,12.207,0.120,0.010
```

最慢档仍高于 `1.5M` 特征值/秒，内部状态最高约为输入的 `1%`，低于 `1.2x`
上限。签名核验、常量检查、尾部方差和精确边界判断都计入上述计时，没有通过删除
尾部统计、复用旧方向或跳过身份计算换取吞吐。

## 构建与验证

```bash
make all
make test
make bench
# 或
./scripts/verify.sh
```

`make test` 运行 C++ 精度/行为测试和 CLI 端到端测试。需要 C++17 编译器；不需要
BLAS、Eigen、NumPy 或网络访问。

## CLI

```bash
./build/spca -k 2 -s 0.25 \
  --gradient gradients-w.csv \
  --reconstruction-gradient gradients-x.csv \
  -o result.json shard-01.csv shard-02.csv
```

输入支持 CSV、TSV 和空白分隔。首个非数值行作为表头跳过；所有分片列数必须一致。
空字段视为缺失值，包含缺失值的整行会被拒绝，避免伪造均值或协方差。

`--gradient` 每行给出白化输出维度的上游梯度；`--reconstruction-gradient` 每行
给出输入维度的重建上游梯度。未提供时默认全 1，相当于对输出求和。

## C++ API

```cpp
#include "spca/spca.hpp"

spca::Config config;
config.components = 2;
config.max_nonzero_fraction = 0.25;

spca::Summary left = spca::Summary::from_rows(x_left, rows_left, cols);
spca::Summary right = spca::Summary::from_rows(x_right, rows_right, cols);
left.merge_inplace(right);

spca::Model model = spca::fit(left, config);
std::vector<double> whitened(rows * model.rank());
spca::whiten(model, x, rows, cols, whitened.data(), model.rank());

std::vector<double> grad_x(rows * cols);
spca::backward_whiten(model, grad_w, rows, model.rank(), grad_x.data(), cols);
```

`spca::fit(const double*, rows, cols, stride, config)` 是一次性便捷入口。
`Model::flip_sign(component, -1)` 用于显式测试符号不变量；重建结果和两个身份
均保持不变，重新白化后的坐标整体变号。

