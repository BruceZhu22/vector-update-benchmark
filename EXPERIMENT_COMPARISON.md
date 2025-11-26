# CleANN vs Wolverine: 相同实验配置对比

## 实验目标
在 SIFT1M 数据集上对比 CleANN 和 Wolverine 的动态更新性能。

## 统一配置 ✅

两个算法现在使用**完全相同**的实验参数：

| 参数 | 值 | 说明 |
|------|-----|------|
| 初始索引大小 | 1,000,000 | 完整 SIFT1M 数据集 |
| 每轮删除 | 50,000 | 删除最旧的 50k 向量 |
| 每轮插入 | 50,000 | 插入新的 50k 向量 |
| 循环次数 | 10 | 总共 500k 更新操作 |
| 数据集 | SIFT1M | 1M 个 128 维向量 |
| 距离度量 | L2 | 欧氏距离 |

## 运行方法

### Wolverine
```bash
cd /workspace/vector-update-benchmark/algorithms/wolverine
./test.sh
```

**配置文件**: `test.sh`
```bash
M=16
ef=200
candLimit=32
thr=48
circul_sum=10        # 10 次循环
delete_rate=0.05     # 5% = 50k/1M
```

### CleANN
```bash
cd /workspace/vector-update-benchmark/algorithms/CleANN/concurrent_experiments
./sift1m_50k_rolling_update.sh
```

**配置文件**: `custom_1m_50k_experiment.py`
```python
initial_size = 1000000  # 1M
update_size = 50000     # 50k
n_updates = 10          # 10 cycles
query_k = 50
```

## 关键差异

虽然更新模式相同，但算法实现和查询参数略有不同：

| 特性 | Wolverine | CleANN |
|------|-----------|---------|
| 查询 K 值 | 10 | 50 |
| 数据格式 | fbin | HDF5 |
| 实现语言 | C++ | Python + C++ |
| Ground Truth | 预计算 | 按需计算/缓存 |
| 删除策略 | WolverineProMax | 原生删除 + 整理 |

## 数据需求

### 共同要求
- **总向量数**: 1,500,000（1M 初始 + 500k 更新）
- **向量维度**: 128
- **查询数量**: 10,000

### Wolverine 文件
```
/workspace/vector-update-benchmark/datasets/sift/
├── sift_base.fbin              (1M 向量)
├── sift_query.fbin             (10k 查询)
└── sift_groundtruth_k100.bin   (ground truth)
```

### CleANN 文件
```
/workspace/vector-update-benchmark/datasets/sift/
└── sift-128-euclidean.hdf5
    ├── train  (1M 向量)
    └── test   (10k 查询)
```

## 性能指标

两个实验都会测量：

1. **Recall**: 查询准确率
2. **Query Throughput**: 查询吞吐量 (QPS)
3. **Update Throughput**: 更新吞吐量 (UPS)
   - 删除吞吐量
   - 插入吞吐量
4. **内存使用**: 索引大小和内存占用

## 实验流程

### 阶段 1: 初始化
- 使用 1M 向量构建初始索引
- 执行初始查询测试（baseline）

### 阶段 2: 滚动更新（10 次循环）
每次循环：
1. **删除**: 移除最旧的 50k 向量
2. **插入**: 添加新的 50k 向量
3. **查询**: 测试更新后的查询性能
4. **记录**: 保存性能指标

### 阶段 3: 结果分析
- 比较每轮的 recall 变化
- 分析更新操作的吞吐量
- 评估算法的稳定性

## 预期输出

### Wolverine
```
./result/TESThnsw_sift_1M_WolverineProMax_M16_ef200_thr48_Drate0.05_candLimit32.csv
```

格式：
```csv
recall,search_OPS,delete_OPS,insert_OPS
0.95,12345.67,23456.78,34567.89
...
```

### CleANN
```
sift_1m_cleann_l2_50k_rolling_10iters_result_data.json
```

格式：
```json
{
  "recall": [...],
  "query_latency": [...],
  "update_latency": [...],
  "throughput": [...]
}
```

## 注意事项

1. **首次运行**: CleANN 首次运行需要计算 ground truth，可能需要较长时间（会缓存以供后续使用）

2. **内存需求**: 
   - Wolverine: ~2-3 GB
   - CleANN: ~3-4 GB（包括 Python 开销）

3. **线程配置**:
   - Wolverine: 48 线程（可在 test.sh 中调整 `thr`）
   - CleANN: 48 线程（在 utils.py 中配置）

4. **Ground Truth**:
   - Wolverine: 使用预先转换的 K=100 ground truth
   - CleANN: 使用 K=50 ground truth（自动计算）

## 开始实验

确保数据文件准备好后，按以下顺序运行：

```bash
# 1. Wolverine
cd /workspace/vector-update-benchmark/algorithms/wolverine
./test.sh

# 2. CleANN
cd /workspace/vector-update-benchmark/algorithms/CleANN/concurrent_experiments
./sift1m_50k_rolling_update.sh

# 3. 比较结果
# Wolverine: ./result/TEST*.csv
# CleANN: ./*_result_data.json
```
