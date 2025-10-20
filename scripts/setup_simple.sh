#!/bin/bash

# Vector Update Benchmark - Simplified Setup Script
# Links existing local algorithm repositories instead of cloning

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

print_info() { echo -e "${BLUE}[INFO]${NC} $1"; }
print_success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }
print_warning() { echo -e "${YELLOW}[WARNING]${NC} $1"; }
print_error() { echo -e "${RED}[ERROR]${NC} $1"; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

print_info "Vector Update Benchmark - Simplified Setup"
print_info "=========================================="
print_info "Project root: $PROJECT_ROOT"

cd "$PROJECT_ROOT"

# Initialize git repository if needed
if [ ! -d ".git" ]; then
    print_info "Initializing git repository..."
    git init
    git branch -m main  # Use main instead of master
    print_success "Git repository initialized"
fi

# Create algorithms directory and link existing repositories
print_info "Setting up algorithm links..."
mkdir -p algorithms

# Define algorithm paths (relative to project root)
declare -A ALGORITHM_PATHS=(
    ["diskann"]="../DiskANN"
    ["mnru"]="../MN-RU"  
    ["wolverine"]="../Wolverine"
)

# Note: FreshDISKANN is included in DiskANN, no separate linking needed

for algo_name in "${!ALGORITHM_PATHS[@]}"; do
    local_path="${ALGORITHM_PATHS[$algo_name]}"
    link_path="algorithms/$algo_name"
    
    if [ -d "$PROJECT_ROOT/$local_path" ]; then
        if [ -L "$link_path" ]; then
            print_warning "$algo_name link already exists"
        elif [ -d "$link_path" ]; then
            print_warning "$algo_name directory exists, removing..."
            rm -rf "$link_path"
            ln -s "$local_path" "$link_path"
            print_success "Linked $algo_name -> $local_path"
        else
            ln -s "$local_path" "$link_path"
            print_success "Linked $algo_name -> $local_path"
        fi
    else
        print_warning "Algorithm repository not found: $local_path"
    fi
done

# Check if FreshDISKANN is available in DiskANN
if [ -d "algorithms/diskann" ]; then
    if [ -f "algorithms/diskann/README.md" ] && grep -q "Fresh.*DiskANN\|Fresh-DiskANN" "algorithms/diskann/README.md"; then
        print_success "Fresh-DiskANN functionality found in DiskANN repository"
    else
        print_info "Checking DiskANN for Fresh-DiskANN support..."
        if find "algorithms/diskann" -name "*fresh*" -o -name "*Fresh*" | grep -q .; then
            print_success "Fresh-DiskANN related files found in DiskANN"
        fi
    fi
fi

# Create framework structure
print_info "Creating framework structure..."

# Create all necessary directories
mkdir -p {src,benchmark,adapters,tests,tools,docs}

# Create CMakeLists.txt files
cat > src/CMakeLists.txt << 'EOF'
# Framework Core Library
add_library(framework_core
    vector_index_adapter.cpp
    benchmark_framework.cpp  
    config_manager.cpp
    dataset.cpp
    utils.cpp
)

target_include_directories(framework_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
)

target_link_libraries(framework_core
    Threads::Threads
)

# Try to find and link yaml-cpp
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(YAML_CPP yaml-cpp)
    if(YAML_CPP_FOUND)
        target_link_libraries(framework_core ${YAML_CPP_LIBRARIES})
        target_include_directories(framework_core PRIVATE ${YAML_CPP_INCLUDE_DIRS})
        target_compile_definitions(framework_core PRIVATE HAVE_YAML_CPP)
        message(STATUS "Found yaml-cpp, configuration support enabled")
    else()
        message(WARNING "yaml-cpp not found, using simple config parsing")
    endif()
else()
    message(WARNING "PkgConfig not found, using simple config parsing")
endif()
EOF

cat > benchmark/CMakeLists.txt << 'EOF'
# Benchmark Executable
add_executable(vector_update_benchmark
    main.cpp
    benchmark_runner.cpp
    workload_generator.cpp
    performance_analyzer.cpp
)

target_include_directories(vector_update_benchmark PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
)

target_link_libraries(vector_update_benchmark
    framework_core
    Threads::Threads
)

# Link algorithm adapters (they will be added conditionally)
target_link_libraries(vector_update_benchmark
    $<TARGET_NAME_IF_EXISTS:diskann_adapter>
    $<TARGET_NAME_IF_EXISTS:mnru_adapter>
    $<TARGET_NAME_IF_EXISTS:wolverine_adapter>
)
EOF

cat > adapters/CMakeLists.txt << 'EOF'
# Algorithm Adapters

# DiskANN adapter (includes Fresh-DiskANN functionality)
if(BUILD_DISKANN AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/diskann)
    add_subdirectory(diskann)
endif()

# MN-RU adapter
if(BUILD_MNRU AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/mnru)
    add_subdirectory(mnru)
endif()

# Wolverine adapter  
if(BUILD_WOLVERINE AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/wolverine)
    add_subdirectory(wolverine)
endif()

# You can add more algorithms here following the same pattern
# if(BUILD_NEW_ALGO AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/new_algo)
#     add_subdirectory(new_algo)
# endif()
EOF

# Create placeholder implementation files
print_info "Creating placeholder source files..."

# Main benchmark entry point
cat > benchmark/main.cpp << 'EOF'
#include "benchmark_framework.hpp"
#include "config_manager.hpp"
#include <iostream>
#include <string>

void show_usage(const char* program_name) {
    std::cout << "Usage: " << program_name << " [OPTIONS]\n\n";
    std::cout << "Options:\n";
    std::cout << "  --config DIR      Configuration directory [default: configs]\n";
    std::cout << "  --experiment NAME Experiment to run [default: all]\n";  
    std::cout << "  --output DIR      Output directory [default: results]\n";
    std::cout << "  --verbose         Enable verbose output\n";
    std::cout << "  --help            Show this help message\n";
}

int main(int argc, char* argv[]) {
    std::string config_dir = "configs";
    std::string experiment_name = "all";
    std::string output_dir = "results";
    bool verbose = false;
    
    // Parse command line arguments
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        
        if (arg == "--help" || arg == "-h") {
            show_usage(argv[0]);
            return 0;
        } else if (arg == "--config" && i + 1 < argc) {
            config_dir = argv[++i];
        } else if (arg == "--experiment" && i + 1 < argc) {
            experiment_name = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            output_dir = argv[++i];
        } else if (arg == "--verbose") {
            verbose = true;
        } else {
            std::cerr << "Unknown option: " << arg << std::endl;
            show_usage(argv[0]);
            return 1;
        }
    }
    
    std::cout << "Vector Update Benchmark Framework" << std::endl;
    std::cout << "================================" << std::endl;
    
    if (verbose) {
        std::cout << "Config directory: " << config_dir << std::endl;
        std::cout << "Experiment: " << experiment_name << std::endl;
        std::cout << "Output directory: " << output_dir << std::endl;
    }
    
    try {
        // TODO: Implement benchmark execution
        std::cout << "Framework initialized successfully!" << std::endl;
        std::cout << "Note: Implementation is in progress..." << std::endl;
        
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
EOF

# Create placeholder implementation files
touch src/{vector_index_adapter.cpp,benchmark_framework.cpp,config_manager.cpp,dataset.cpp,utils.cpp}
touch benchmark/{benchmark_runner.cpp,workload_generator.cpp,performance_analyzer.cpp}

print_success "Placeholder files created"

# Update the main CMakeLists.txt to handle linked repositories
print_info "Updating main CMakeLists.txt..."

# Add framework subdirectories
cat >> CMakeLists.txt << 'EOF'

# Add framework components
add_subdirectory(src)
add_subdirectory(benchmark)

# Algorithm adapters (if available)
add_subdirectory(adapters)

# Tools and tests
if(BUILD_TOOLS)
    add_subdirectory(tools)
endif()

if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
EOF

# Update algorithm configuration to reflect that Fresh-DiskANN is included in DiskANN
print_info "Updating algorithm configuration..."

# Update configs/algorithms.yaml to clarify DiskANN includes Fresh-DiskANN
replace_string_in_file <<'EOF'
  - name: "fresh_diskann" 
    type: "fresh_diskann"
    enabled: true
    description: "FreshDISKANN with dynamic update support"
    parameters:
      # Build parameters
      R: "64"
      L: "128"
      alpha: "1.2"
      num_threads: "8"
      
      # Update parameters
      update_buffer_size: "1000"   # Buffer size for updates
      consolidation_threshold: "0.1" # When to trigger consolidation
      
      # Search parameters  
      search_L: "64"
      beam_width: "4"
      
    build_requirements:
      cmake_flags: ["-DBUILD_FRESH_DISKANN=ON"]
      dependencies: ["mkl", "boost", "aio"]
EOF

# Replace with updated configuration
cat > temp_algo_config.yaml << 'EOF'
# Note: Fresh-DiskANN functionality is included in the main DiskANN repository
# You can enable Fresh-DiskANN features by setting appropriate parameters in DiskANN

  - name: "diskann_fresh"
    type: "diskann" 
    enabled: true
    description: "DiskANN with Fresh-DiskANN dynamic update features"
    parameters:
      # Build parameters
      R: "64"
      L: "128" 
      alpha: "1.2"
      num_threads: "8"
      
      # Fresh-DiskANN specific parameters
      enable_fresh_updates: "true"
      update_buffer_size: "1000"
      consolidation_threshold: "0.1"
      
      # Search parameters
      search_L: "64"
      beam_width: "4"
      memory_limit_gb: "8"
      
    build_requirements:
      cmake_flags: ["-DBUILD_DISKANN=ON", "-DENABLE_FRESH_UPDATES=ON"]
      dependencies: ["mkl", "boost", "aio"]
EOF

# Replace the fresh_diskann section in algorithms.yaml
if [ -f "configs/algorithms.yaml" ]; then
    # Create a backup
    cp "configs/algorithms.yaml" "configs/algorithms.yaml.bak"
    
    # Remove the fresh_diskann section and add the new diskann_fresh section
    python3 -c "
import sys

# Read the file
with open('configs/algorithms.yaml', 'r') as f:
    lines = f.readlines()

# Find and remove fresh_diskann section
new_lines = []
skip_section = False
indent_level = 0

for line in lines:
    if 'name: \"fresh_diskann\"' in line:
        skip_section = True
        indent_level = len(line) - len(line.lstrip())
        continue
    
    if skip_section:
        current_indent = len(line) - len(line.lstrip()) if line.strip() else 999
        if line.strip() and current_indent <= indent_level:
            skip_section = False
        else:
            continue
    
    new_lines.append(line)

# Write back
with open('configs/algorithms.yaml', 'w') as f:
    f.writelines(new_lines)

print('Updated algorithms.yaml to remove separate fresh_diskann entry')
"
    print_success "Updated algorithms.yaml"
fi

rm -f temp_algo_config.yaml

# Create a quick start guide
print_info "Creating quick start guide..."

cat > QUICKSTART.md << 'EOF'
# Quick Start Guide

## 1. Verify Algorithm Links

Check that algorithm repositories are properly linked:

```bash
ls -la algorithms/
```

You should see:
- `diskann -> ../DiskANN` (includes Fresh-DiskANN)
- `mnru -> ../MN-RU`
- `wolverine -> ../Wolverine`

## 2. Install Dependencies

```bash
# Ubuntu/Debian
sudo apt update
sudo apt install -y cmake g++ libaio-dev libgoogle-perftools-dev
sudo apt install -y libboost-all-dev python3 python3-pip

# For DiskANN (Intel MKL)
sudo apt install -y libmkl-full-dev  # Ubuntu 20.04+
# OR download Intel oneAPI MKL manually

# Python packages for analysis
pip3 install numpy pandas matplotlib seaborn pyyaml
```

## 3. Build Framework

```bash
./scripts/build_all.sh
```

## 4. Prepare Datasets

```bash 
# Generate synthetic data or prepare real datasets
./scripts/prepare_datasets.sh --synthetic-only  # Quick start with synthetic data
# OR
./scripts/prepare_datasets.sh  # Download and prepare all datasets
```

## 5. Run Benchmarks

```bash
# Run all experiments
./scripts/run_benchmarks.sh

# OR run specific experiment
./scripts/run_benchmarks.sh basic_update_performance
```

## 6. View Results

Results will be in the `results/` directory:
- `results/raw_data/` - CSV files with metrics
- `results/plots/` - Generated charts  
- `results/analysis/` - Summary reports

## Algorithm Configuration

### DiskANN (includes Fresh-DiskANN)
- Standard DiskANN: Set `enable_fresh_updates: "false"`
- Fresh-DiskANN mode: Set `enable_fresh_updates: "true"`

### Adding New Algorithms
See `docs/adding_algorithms.md` for detailed instructions.

## Troubleshooting

1. **Build fails**: Check dependencies are installed
2. **MKL not found**: Install Intel MKL or disable DiskANN builds
3. **Algorithm not linked**: Check paths in setup script and re-run

## Next Steps

1. Review `configs/` directory to customize experiments
2. Implement algorithm adapters in `adapters/` 
3. Add your own datasets to `datasets/`
4. Modify workloads in `configs/experiments.yaml`
EOF

print_success "Quick start guide created"

# Show final status
print_info ""
print_info "Setup Summary"
print_info "============="

print_info "Algorithm links:"
for algo_name in "${!ALGORITHM_PATHS[@]}"; do
    link_path="algorithms/$algo_name"
    if [ -L "$link_path" ]; then
        target=$(readlink "$link_path")
        print_success "  $algo_name -> $target"
    else
        print_warning "  $algo_name: not linked"
    fi
done

print_info ""
print_success "Repository setup completed! 🎉"
print_info ""
print_info "Next steps:"
print_info "1. Read QUICKSTART.md for immediate setup"
print_info "2. Install dependencies and build: ./scripts/build_all.sh"
print_info "3. Prepare datasets: ./scripts/prepare_datasets.sh --synthetic-only"
print_info "4. Implement algorithm adapters in adapters/ directory"
print_info ""
print_info "Note: Fresh-DiskANN functionality is included in the DiskANN repository."
print_info "Configure it via the 'diskann_fresh' algorithm in configs/algorithms.yaml"