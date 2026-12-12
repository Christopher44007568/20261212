# 20261212

Repository initialized for 20261212.

# 多传感器在线融合组件

一个零外部依赖、可独立编译运行的 C++17 顺序融合组件。它在传感器时钟回拨、
乱序、重复、缺失与成员重新连线等条件下，仍按确定顺序产出逐次后验，并保证同一
观测版本对融合状态最多贡献一次。

## 交付内容

- `include/fusion/types.hpp`：观测、后验、拒绝原因与提交结果的数据契约。
- `include/fusion/kalman.hpp`：通用卡尔曼核，Joseph 形式协方差更新与小矩阵求逆。
- `include/fusion/dynamics.hpp`：二维常速度运动模型（状态 `[x, vx, y, vy]`）。
- `include/fusion/reorder_buffer.hpp`：每个成员的定界乱序缓冲与缺失版本老化。
- `include/fusion/engine.hpp`：融合引擎，负责世代、去重、时钟回拨、事务提交与输出。
- `src/demo.cpp`：可执行演示，打印后验位置、不确定度、创新残差与观测版本。
- `tests/`：行为测试与 `long double` 高精度一致性测试。
- `bench/`：在线吞吐基准。

## 逐次输出契约

引擎通过 sink 回调，对每个真正应用的观测产出一个 `Posterior`：

- `position`：融合后验位置。
- `position_sigma`：位置边际标准差（不确定度）。
- `innovation`：本次观测的创新残差。
- `version` / `generation` / `sensor_id` / `global_seq`：观测版本与全局顺序。

## 正确性机制

- **乱序**：每个成员维护窗口内定界缓冲，按版本升序排水；跨成员按最低版本归并。
- **缺失**：水位线推进时将缺失版本作为间隙老化，不阻塞后续有效观测。
- **重复**：成员维护已提交版本水位线，窗口内与已提交的重复版本一律拒绝。
- **时钟回拨**：成员本地时间戳必须单调非降，回拨在提交前被拦截。
- **重新连线**：重新加入的成员获得新 `generation`，旧世代观测全部判为
  `StaleGeneration`，本地缓冲与先验水位线重置，绝不接回旧先验。
- **事务边界**：严格模式下空批次零变更提交；任何重复版本或回拨时间戳都会让整批
  在越过断点前回滚，不推进卡尔曼状态、全局序号或成员水位线。
- **单次贡献**：去重水位线与缓冲双重保证，一个观测版本最多产生一个后验。

版本核对计入常规处理成本，但吞吐没有通过合并观测、删除残差或复用旧先验来换取。

## 精度

`tests/test_accuracy.cpp` 使用同一条包含乱序、重复、缺失和重连的事件流，分别驱动
`double` 在线引擎与 `long double` 高精度引擎，逐后验比较位置与不确定度。当前最大
位置偏差约 `2e-14`，远低于 `1e-7` 的要求，且两侧版本顺序完全一致。

## 吞吐

`bench/bench_throughput.cpp` 在 1/4/16 个活跃传感器下各压测 200 万条观测。实测最差
稳态速率约 360 万到 410 万条观测每秒，超过 80 万条每秒的目标。工作集为每成员一个
定界缓冲加上随状态维度平方增长的协方差矩阵，随活跃传感器数线性增长。

## 构建与运行

环境的 `/tmp` 可能被占满，下面把编译器临时目录指向工作区内：

```bash
export TMPDIR="$PWD/build/tmp"
make all       # 构建 demo、bench 与测试
make test      # 运行全部行为与精度测试
make bench     # 运行吞吐基准
./build/demo   # 查看逐次后验与拒绝/回滚演示
```

## 最小用法

```cpp
#include "fusion/engine.hpp"

fusion::EngineConfig config;
fusion::FusionEngine engine(config);
engine.add_member(0);
engine.set_sink([](const fusion::Posterior& p) {
    // p.position / p.position_sigma / p.innovation / p.version
});
fusion::CommitResult result = engine.submit(batch);
```
