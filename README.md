# Vector Update Performance Benchmark

A comprehensive benchmarking framework for evaluating vector update performance across different approximate nearest neighbor (ANN) algorithms.

## Overview

This repository provides a unified framework for comparing the performance of various ANN algorithms in dynamic scenarios with vector updates, insertions, and deletions. The framework is designed to be highly extensible, allowing easy addition of new algorithms and benchmarks.

## Supported Algorithms

- **DiskANN**: Microsoft's scalable ANN algorithm with Fresh-DiskANN updates (included in `algorithms/diskann/`)
- **MN-RU (Mint)**: Optimized algorithm for update scenarios (included in `algorithms/mnru/`)
- **Wolverine**: HNSW-based efficient monotonic search path repair (included in `algorithms/wolverine/`)

Note: Fresh-DiskANN functionality is integrated within the main DiskANN codebase.

## Features

- 🔄 **Unified Interface**: Common API for all algorithms
- 📊 **Comprehensive Metrics**: Update latency, throughput, search accuracy, memory usage
- 🎯 **Multiple Workloads**: Batch updates, random updates, mixed search/update scenarios
- 📈 **Automated Analysis**: Performance plots and statistical analysis
- 🔧 **Easy Extension**: Plugin-style architecture for adding new algorithms
- ⚙️ **Configurable**: YAML-based configuration for experiments and algorithms

## Quick Start

### Prerequisites

```bash
sudo apt update
sudo apt install -y cmake g++ libaio-dev libgoogle-perftools-dev
sudo apt install -y libmkl-full-dev libboost-all-dev
sudo apt install -y python3 python3-pip
pip3 install numpy pandas matplotlib seaborn pyyaml
```

### Build

```bash
# Clone the repository
git clone <repository-url>
cd vector-update-benchmark

# All algorithm source code is included in algorithms/ directory
# Build all algorithms and framework
./scripts/build_all.sh

# Prepare datasets
./scripts/prepare_datasets.sh

# Run benchmarks
./scripts/run_benchmarks.sh
```

## Project Structure

```
vector-update-benchmark/
├── README.md                    # This file
├── CMakeLists.txt              # Main build configuration
├── scripts/                    # Build and execution scripts
├── algorithms/                 # Algorithm implementations (submodules)
├── adapters/                   # Algorithm adapters for unified interface
├── benchmark/                  # Core benchmarking framework
├── datasets/                   # Dataset storage and utilities
├── results/                    # Experimental results and analysis
├── configs/                    # Configuration files
├── include/                    # Common headers
├── src/                        # Framework implementation
├── tests/                      # Unit tests
├── tools/                      # Utility tools
└── docs/                       # Documentation
```

## Adding New Algorithms

1. Add the algorithm as a git submodule in `algorithms/`
2. Create an adapter class implementing `VectorIndexAdapter`
3. Add build configuration in CMakeLists.txt
4. Update algorithm registry in `configs/algorithms.yaml`

See [docs/adding_algorithms.md](docs/adding_algorithms.md) for detailed instructions.

## Configuration

The framework uses YAML files for configuration:

- `configs/algorithms.yaml`: Algorithm-specific parameters
- `configs/datasets.yaml`: Dataset configurations  
- `configs/experiments.yaml`: Experiment scenarios and metrics

## Results

Results are automatically generated in the `results/` directory:

- `raw_data/`: CSV files with raw performance metrics
- `plots/`: Performance comparison charts
- `analysis/`: Statistical analysis reports

## License

MIT License - see [LICENSE](LICENSE) for details.

## Citation

If you use this benchmark in your research, please cite:

```bibtex
@misc{vector-update-benchmark,
    title={Vector Update Performance Benchmark Framework},
    author={Your Name},
    year={2025},
    url={https://github.com/your-username/vector-update-benchmark}
}
```