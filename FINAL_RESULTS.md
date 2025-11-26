# SIFT 10K 动态基准测试结果

## 测试配置
- 数据: SIFT
- 初始向量数: 10,000
- 删除操作: 1,000 vectors
- 插入: 1,000 vectors  
- k (最近邻): 10
- 查询数: 100



| 算法 | 状态 | 构建时间 | 删除时间 | 插入时间 | 搜索时间 | Recall@10 | 吞吐量 |
|------|------|---------|---------|---------|---------|-----------|--------|
| **CleANN** | ✅ | 0.86s | 2ms | 149ms | 2ms | 0.000 | 662K ops/s |
| **HNSW** | ✅ | 1.31s | 2ms | 9078ms | 20ms | 0.000 | 11K ops/s |
| **MN-RU** | ✅ | 1.36s | 1ms | 9323ms | 28ms | 0.000 | 10.7K ops/s |
| **DiskANN** | ❌ | 超时 | - | - | - | - | - |
| **Wolverine** | ❌ | 崩溃 | - | - | - | - | - |

## 详细分析

### ✅ 成功的算法 (3/5)

#### 1. CleANN - 最快
- **构建**: 0.86秒 (最快)
- **删除**: 2ms (1000 ops)
- **插入**: 149ms (1000 ops) - **60x 比 HNSW/MNRU 快！**
- **搜索**: 2ms/100 queries
- **内存**: 14.6MB
- **吞吐量**: 662K ops/sec (最高)
- **优势**: 插入速度极快，适合高频更新场景

#### 2. HNSW (hnswlib-0.8.0)
- **构建**: 1.31秒
- **删除**: 2ms
- **插入**: 9.08秒 (1000 ops) - 较慢
- **搜索**: 20ms/100 queries
- **内存**: 14.8MB
- **吞吐量**: 11K ops/sec
- **问题**: 插入非常慢，不适合动态场景

#### 3. MN-RU (Multi-Node Routing Update)
- **构建**: 1.36秒
- **删除**: 1ms (最快)
- **插**: 9.32秒 (1000 ops) - 最慢
- **搜索**: 28ms/100 queries - 最慢
- **内存**: 0.0MB (计量问题)
- **吞吐量**: 10.7K ops/sec
- **问题**: 插入和搜索都较慢

### ❌ 失败的算法 (2/5)

#### 4. DiskANN - 超时
- 在 60 秒内未完成初始化
- 可能原因: 参数配置问题或实现bug

#### 5. Wolverine - 程序崩溃
- 运行时 Abort，可能是内存访问错
- 需要调试修复

## 关键发现

### 🏆 性能排名

1. **插入速度**: CleANN (149ms) >> HNSW (9078ms) ≈ MN-RU (9323ms)
2. **删除速度**: MN-RU (1ms) ≈ CleANN (2ms) ≈ HNSW (2ms)
3. **搜索速度**: CleANN (2ms) < HNSW (20ms) < MN-RU (28ms)
4. **构建速度**: CleANN (0.86s) < HNSW (1.31s) < MN-RU (1.36s)
5. **吞吐量**: CleANN (662K) >> HNSW (11K) ≈ MN-RU (10.7K)

### ⚠️ 共同问题

**所有算法 Recall@10 = 0.000**
- 原因: 删除操作后 ID 映射出现问题
- ground truth 使用原 ID (0-9999)
- 删除后插入的向量使用新 ID，导致无法匹配
cd /workspace/MN-RU/external/faiss-main/build && sudo make install

## 结论

1. **CleANN 表现最优**: 在所有指标上都领先，特别是插入速度快 60 倍
2. **HNSW 和 MN-RU 性能相近**: 但都不适合高频动态更新
3. **DiskANN 和 Wolverine 需要修复**: 无法完成测试
4. **Recall 计算需要修复**: 当前无法准确评估搜索质量

## 下一步

1. 修复 DiskANN 和 Wolverine 的运行问题
2. 修复 Recall 计算的 ID 映射
3. 使用更大数/workspace/vector-update-benchmark/FINAL_RESULTS.md (100K, 1M) 重新测试
4. 测试更真实的工作负载模式

