# Quick Start Guide

## 🎯 概述

您已经成功创建了一个可扩展的向量更新性能基准测试框架！这个框架可以：

- 统一测试不同ANN算法的更新性能
- 支持插件式添加新算法
- 提供全面的性能指标分析
- 生成详细的性能报告和图表

## 📁 项目结构

```
vector-update-benchmark/
├── algorithms/              # 算法源码目录
│   ├── diskann/             # DiskANN完整源码（包含Fresh-DiskANN)
│   ├── mnru/                # MN-RU完整源码
│   └── wolverine/           # Wolverine完整源码
├── configs/                 # 配置文件
│   ├── algorithms.yaml      # 算法参数配置
│   ├── datasets.yaml        # 数据集配置
│   └── experiments.yaml     # 实验配置
├── scripts/                 # 自动化脚本
│   ├── build_all.sh         # 一键构建
│   ├── prepare_datasets.sh  # 数据准备
│   └── run_benchmarks.sh    # 运行基准测试
├── adapters/                # 算法适配器(待实现)
├── benchmark/               # 基准测试框架
├── results/                 # 实验结果
└── docs/                    # 文档
```

## 🚀 快速开始

### 1. 验证算法源码

```bash
cd vector-update-benchmark
ls -la algorithms/
# 应该看到三个完整的算法源码目录
# diskann/    - DiskANN源码（包含Fresh-DiskANN）
# mnru/       - MN-RU源码  
# wolverine/  - Wolverine源码
```

### 2. 安装依赖

```bash
# Ubuntu/Debian系统
sudo apt update
sudo apt install -y cmake g++ libaio-dev libgoogle-perftools-dev
sudo apt install -y libboost-all-dev python3 python3-pip

# Intel MKL (DiskANN需要)
sudo apt install -y libmkl-full-dev  # Ubuntu 20.04+

# Python分析工具
pip3 install numpy pandas matplotlib seaborn pyyaml
```

### 3. 构建框架

```bash
./scripts/build_all.sh
```

### 4. 准备数据集

```bash
# 快速开始：只生成合成数据
./scripts/prepare_datasets.sh --synthetic-only

# 完整数据集：包括SIFT、GIST等
./scripts/prepare_datasets.sh
```

### 5. 运行基准测试

```bash
# 运行所有实验
./scripts/run_benchmarks.sh

# 运行特定实验
./scripts/run_benchmarks.sh basic_update_performance
```

## ⚙️ 下一步：实现算法适配器

### 当前状态
- ✅ 框架结构已建立
- ✅ 配置文件已创建  
- ✅ 构建脚本已准备
- ⏳ 需要实现各算法的适配器类

### 实现适配器的步骤

1. **为每个算法创建适配器类**：
   ```bash
   # 在adapters/目录下创建
   adapters/diskann/diskann_adapter.cpp
   adapters/mnru/mnru_adapter.cpp  
   adapters/wolverine/wolverine_adapter.cpp
   ```

2. **实现统一接口**：
   每个适配器都需要实现 `VectorIndexAdapter` 接口，包括：
   - `build_index()` - 构建索引
   - `insert_vector()` - 插入向量
   - `update_vector()` - 更新向量
   - `delete_vector()` - 删除向量
   - `search()` - 搜索最近邻
   - `get_metrics()` - 获取性能指标

3. **配置CMake构建**：
   为每个适配器创建对应的CMakeLists.txt文件

## 🔧 算法配置

### DiskANN (包含Fresh-DiskANN)
```yaml
# configs/algorithms.yaml中的配置
- name: "diskann"
  parameters:
    R: "64"              # 图的最大度数
    L: "128"             # 构建时的搜索列表大小
    search_L: "64"       # 查询时的搜索列表大小

- name: "diskann_fresh"  # 启用Fresh-DiskANN功能
  parameters:
    enable_fresh_updates: "true"
    update_buffer_size: "1000"
```

### 实验配置
```yaml
# configs/experiments.yaml
experiments:
  - name: "basic_update_performance"
    algorithms: ["diskann", "mnru", "wolverine"]
    datasets: ["sift1m", "synthetic"]
    workloads:
      - name: "mixed_updates"
        num_updates: 1000
        insert_ratio: 0.3
        update_ratio: 0.4
        delete_ratio: 0.3
```

## 📊 性能指标

框架将测量以下指标：

- **更新延迟** - 单次更新操作的时间
- **更新吞吐量** - 每秒处理的更新操作数
- **搜索准确率** - Recall@K
- **搜索延迟** - 查询响应时间
- **内存使用量** - 索引占用的内存
- **索引大小** - 磁盘存储大小

## 🎨 结果分析

运行完成后，结果将保存在：

- `results/raw_data/` - CSV格式的原始数据
- `results/plots/` - 自动生成的性能对比图
- `results/analysis/` - 统计分析报告

## 🔄 添加新算法

框架采用插件式设计，添加新算法非常简单：

1. 将新算法仓库链接到 `algorithms/` 目录
2. 创建对应的适配器类
3. 更新 `configs/algorithms.yaml` 配置
4. 重新构建框架

详细指南请参考：`docs/adding_algorithms.md`

## 🐛 常见问题

### 构建失败
- 检查依赖是否安装完整
- 确认Intel MKL已正确安装（DiskANN需要）
- 查看构建日志：`./scripts/build_all.sh --verbose`

### 算法链接问题  
- 确认原始算法仓库路径正确
- 重新运行：`./scripts/setup_simple.sh`

### 权限问题
- 确保脚本有执行权限：`chmod +x scripts/*.sh`

## 📈 预期工作流程

1. **第一阶段**：实现基础适配器
   - DiskANN适配器（标准模式）
   - MN-RU适配器  
   - Wolverine适配器

2. **第二阶段**：增强功能
   - Fresh-DiskANN动态更新支持
   - 批量操作优化
   - 更多性能指标

3. **第三阶段**：扩展分析
   - 参数敏感性分析
   - 不同工作负载下的性能对比
   - 内存约束下的性能测试

## 💡 设计优势

- **可扩展性**：插件式架构，易于添加新算法
- **标准化**：统一的接口和指标定义
- **自动化**：完整的构建、测试、分析流程
- **可配置性**：YAML配置文件，灵活调整参数
- **可重现性**：版本控制和详细日志

您现在有了一个完整的基准测试框架基础！下一步就是根据各个算法的API实现具体的适配器类。