# Recall 低的根本原因分析

## 问题发现

10K和100K子集测试中，我们发现recall异常低：
- **10K vectors**: Recall@10 = 10.4%
- **100K vectors**: Recall@10 = 18.7%

## 根本原因

### 1. Ground Truth 与数据集不匹配 ⚠️

g++ --versionSIFT数据集的ground truth是针对**完整100万向量**计算的

```
 ID: 0 
Ground Truth: 932085, 934876, 561813, 708177, 706771, 695756, 435345, 701258, 455537, 872728

/workspace/vector-update-benchmark/RECALL_ANALYSIS.md:
- 10K:   ID 0-9,999
- 100K:  ID 0-99,999  
- 1M:    ID 0-999,999  ✓ 匹配
```

**结论**：当我们只10K或100K向量时，ground truth中的真实最近邻（ID > 100K）**根本不在我们的索引中**！

### 2. 测试结果分析

#### 10K 子集 (ID 0-9,999)
- 检索到的 ID: `190, 816, 882, 1045, 1884, 2176, 2837, 3615, 3752, 4009`
- Ground Truth ID: `932085, 934876, 561813, ...` (都 > 10K)
- **Recall@10 = 10.4%**: 完全是偶然匹配，没有意义

#### 100K 子集 (ID 0-99,999)
 ID: `882, 2176, 2837, 3752, 4009, 36267, 36538, 49874, 68299, 87578`
- Ground Truth ID: `435345, 455537, 561813, ...` (都 > 100K)
- **Recall@10 = 18.7%**: 稍好一些，但仍不匹配

#### 分析
- 10K子集只覆盖了1%的完整数据集
真/workspace/vector-update-benchmark/RECALL_ANALYSIS.md100万向量空间
- 子集测试的recall **不代表算法的真实性能**

### 3. 之前参数配置问题（已修复）

#### 修复前的问题
```cpp
// 错误：插 ❌ID范围
size_t new_id_base = 2000000 + cycle * 100000;
size_t new_id = new_id_base + i;  // ID: 2100000-2100999
```

g++ --version
- 初始向量: ID 0-9999
- 新插入向量: ID 2100000-2100999
- Ground truth期望: ID 0-999999
- **完全不匹配！**

#### 修复后
```cpp
// ✅ 正确：重用被删除的ID
if (i < deleted_ids.size()) {
    new_id = deleted_ids[i];  // 重用 0-9999 范围内的ID
} else {
    new_id = base_vectors.size() + i;  // 使用初始范围之外的ID
}
```

<</插入操作不会破坏ID空间，但**ground truth不匹配问题仍然存在**。



### 方案 A: 使用完整1M数据集 ✅ 推荐

**优点**：
- Ground truth完全匹配
- 能测试算法的真实大规模性能
- Recall结果有意义

**缺点**：
g++ --HNSW需要~5分钟）
- 测试周期长
- DiskANN可能更慢

g++ --version

### 方案 B: 生成子集的Ground Truth

KKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKK/100K子集的ground truth:

```python
# 伪代码
subset_vectors = sift_base[:10000]
queries = sift_query
ground_truth_10k = []

for query in queries:
    distances = compute_distances(query, subset_vectors)
    top_k_ids = argsort(distances)[:100]
    ground_truth_10k.append(top_k_ids)

save_ivecs("sift_groundtruth_10k.ivecs", ground_truth_10k)
```

**优点**：
- 快速测试迭代
- Recall有意义
- 适合算法调试

**缺点**：
- 需要额外工具生成
- 不代表大规模性

**适用场景**：快速迭代和调试

### 方案 C: 仅测试相对性能指标

recall，只比较：
- 插入速度
- 删除速度
- 搜索延迟
- 吞吐量
- 内存占用

**优点**：
- 不需要正确的ground truth
- 可以用小数据集
- 聚焦动态更新性能

**缺点**：
- 无法评估搜索质量
- 不知道算法是否正确工作

**适用场景**：纯粹的性能基准测试

# 
#/workspace/vector-update-benchmark/RECALL_ANALYSIS.md


### 10K 测试结果 (ground truth不匹配)

| 算法 | 插入1000向量 | 删除1000向量 | 吞吐量 | "Recall@10" |
|------|-------------|-------------|---------|-------------|
| **CleANN** | 15-17ms | <1ms | 5.88M ops/s | 0.0% |
| **HNSW** | 172-176ms | <1ms | 568K ops/s | 10.4% |
| **MN-RU** | 173ms | <1ms | 578K ops/s | 9.9% |
| **Wolverine** | 154ms | 581ms | 136K ops/s | 9.3% |

**可信指标** ✅:
- 插入/删除速度
- 吞吐量
- 内存占用

**不可信指标** ❌:
- Recall (ground truth不匹配)

### 关键发现

1. **CleANN 速度优势明显**
   - 插入速度: 比HNSW/MN-RU快 **10倍**
   - 删除速度: 几乎为零
   - 吞吐量: 5.88M ops/s (最高)

2. **Wolverine 删除性能问题**
   - 删除1000向量需要581ms
   - 比/workspace/vector-update-benchmark/RECALL_ANALYSIS.md **1000倍**
   - 严重拖累整体吞吐量

3. **HNSW/MN-RU 性能**
   - 都在 ~170ms 插入时间
   - 都在 ~570K ops/s 吞吐量

## 建议

### 立即行动 🔴
1. **使用完整1M数据集测试** - 获得有意义的recall
2. **修复Wolverine删除慢问题** - 581ms不合理
3. **优化DiskANN参数** - 让它能完成测试

### 中期目标 🟡
4. **生成10K/100K的ground truth** - 加速测试迭代
5. **测试更大规模** - 5M, 10M vectors
6. **真实工作负载模式** - 混合读写比例

### 长期优化 🟢
7. **参数调优** - 每个算法的最优配置
8. **并发测试** - 多线程性能
9. **不同数据分布** - Deep1B, GIST等

## 结论

**Recall低的真正原因**：
1. ~~ID映 ❌<<~~ (已修复)
2. ❌ ~~参数传递错误~~ (已修复)  
3. ✅ **Ground truth与子集数据不匹配** ← 核心问题

**解决方案**：使用完整1M数据集，或生成子集专用ground truth。

**当前测试的价值**：
- ✅ 动态操作性能（插入/删除速度）可信
- ✅ 相对性能排名可信
- ❌ Recall数值不可信（ground truth不匹配）

---

**测试时间**: 2025-11-24  
**分析人**: AI Assistant  
**状态**: 已识别根本原因，等待使用匹配数据集重新测试
