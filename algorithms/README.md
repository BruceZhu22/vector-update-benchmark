# Algorithm Directory Overview

This directory contains the source code for all supported algorithms. Each algorithm is self-contained with its own build system and can be used independently.

## 📁 Directory Structure

```
algorithms/
├── diskann/     # Microsoft DiskANN with Fresh-DiskANN support
├── mnru/        # MN-RU (Mint) algorithm for efficient updates  
└── wolverine/   # Wolverine HNSW-based algorithm
```

## 🔧 Individual Algorithm Details

### DiskANN (`algorithms/diskann/`)
- **Description**: Microsoft's DiskANN algorithm with integrated Fresh-DiskANN functionality
- **Key Files**: 
  - `include/index.h` - Main index interface
  - `src/index.cpp` - Core implementation
  - `CMakeLists.txt` - Build configuration
- **Dependencies**: Intel MKL, Boost, libaio
- **Fresh-DiskANN**: Dynamic update features are integrated within the main codebase

### MN-RU (`algorithms/mnru/`)
- **Description**: Mint algorithm optimized for vector update scenarios
- **Key Files**:
  - `include/` - Header files
  - `src/` - Implementation files  
  - `CMakeLists.txt` - Build configuration
- **Dependencies**: Boost (minimal dependencies)
- **Features**: Specialized for high-frequency update workloads

### Wolverine (`algorithms/wolverine/`)
- **Description**: HNSW-based algorithm with monotonic search path repair
- **Key Files**:
  - `hnsw_Wolverine/` - Main implementation directory
  - `Makefile` - Build configuration
  - `*.cpp` - Test and example files
- **Dependencies**: Standard C++ libraries
- **Features**: Efficient path repair for dynamic graphs

## 🏗️ Building Individual Algorithms

Each algorithm can be built independently:

### DiskANN
```bash
cd algorithms/diskann
mkdir build && cd build
cmake .. && make -j$(nproc)
```

### MN-RU  
```bash
cd algorithms/mnru
mkdir build && cd build
cmake .. && make -j$(nproc)
```

### Wolverine
```bash
cd algorithms/wolverine
make
```

## 🔧 Integration with Framework

The benchmark framework uses **adapter classes** to provide a unified interface to all algorithms:

- `adapters/diskann/` - DiskANN adapter implementation
- `adapters/mnru/` - MN-RU adapter implementation  
- `adapters/wolverine/` - Wolverine adapter implementation

Each adapter implements the `VectorIndexAdapter` interface defined in `include/vector_index_adapter.hpp`.

## 📝 Algorithm Configuration

Algorithm-specific parameters are configured in `configs/algorithms.yaml`:

```yaml
algorithms:
  - name: "diskann"
    parameters:
      R: "64"              # Max degree
      L: "128"             # Build search list size
      search_L: "64"       # Query search list size
      
  - name: "mnru"  
    parameters:
      M: "16"              # Max connections
      efConstruction: "200" # Build parameter
      
  - name: "wolverine"
    parameters:
      M: "16"
      efSearch: "50"
      repair_method: "monotonic"
```

## 🔄 Version Control

- **Included**: All algorithm source code is included in the repository
- **Excluded**: Build directories (`*/build/`) and git metadata (`*/.git/`)
- **Benefits**: Self-contained repository that works out-of-the-box

## 🚀 Next Steps

1. **Review Algorithm APIs**: Examine each algorithm's interface
2. **Implement Adapters**: Create adapter classes for the unified interface
3. **Configure Parameters**: Adjust algorithm settings in `configs/algorithms.yaml`
4. **Test Integration**: Build and test the complete framework

For detailed adapter implementation instructions, see `../docs/adding_algorithms.md`.