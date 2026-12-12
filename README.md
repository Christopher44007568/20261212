# 有序类别一致性

本项目提供两评分者、有序类别的流式加权一致性计算。输入为 TSV 记录，字段依次为物品、评分者、类别和票据。类别字段为空表示缺失评分。同一物品与评分者只有首条有效评分进入混淆矩阵，后续提交只增加重复计数。

## 构建与验证

```bash
make
make test
make bench
```

`make test` 使用 Python `Fraction` 整表参考实现逐字段比对 CLI 输出。`make bench` 处理 100 万条记录，其中包含 96 万重复提交和 100 万张独立票据，并把报告写入 `artifacts/native-benchmark-report.json`。

## 使用

```bash
build/ordinal-agreement --weight quadratic ratings.tsv
build/ordinal-agreement --weight linear < ratings.tsv
```

输出 JSON 包含权重身份、观察一致量、期望一致量、观察距离、期望距离、最终系数、类别边际、混淆矩阵、有效评分者映射、缺失评分数、重复提交数、独立票据数和有效配对物品数。

权重身份支持 `linear` 与 `quadratic`。单类别或期望距离为零时系数不可定义，输出会给出 `indeterminate_single_category_or_extreme_margin` 状态和 `null` 系数。

流式状态只在真实完整类别对上增长。缺失评分和重复评分不会创建边际，重复评分不会二次计权。票据必须唯一归属于一个物品-评分者，跨物品或跨评分者复用票据会失败。
