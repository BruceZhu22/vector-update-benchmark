#!/bin/bash

# Vector Update Benchmark - Setup Repository Script
# This script initializes the repository and adds algorithm submodules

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

show_usage() {
    cat << EOF
Usage: $0 [OPTIONS]

This script sets up the vector update benchmark repository with algorithm submodules.
It should be run once after cloning or creating the repository.

Options:
    --skip-git-init     Skip git repository initialization
    --algorithms-only   Only add algorithm submodules, skip other setup
    --force             Force re-initialization (removes existing submodules)
    -h, --help          Show this help message

Examples:
    $0                      # Full setup
    $0 --algorithms-only    # Only add algorithm submodules
    $0 --force              # Force complete re-setup
EOF
}

# Default settings
SKIP_GIT_INIT=false
ALGORITHMS_ONLY=false
FORCE_SETUP=false

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-git-init)
            SKIP_GIT_INIT=true
            shift
            ;;
        --algorithms-only)
            ALGORITHMS_ONLY=true
            shift
            ;;
        --force)
            FORCE_SETUP=true
            shift
            ;;
        -h|--help)
            show_usage
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            show_usage
            exit 1
            ;;
    esac
done

print_info "Vector Update Benchmark Repository Setup"
print_info "========================================"
print_info "Project root: $PROJECT_ROOT"

cd "$PROJECT_ROOT"

# Initialize git repository if needed
if [ "$SKIP_GIT_INIT" = false ] && [ "$ALGORITHMS_ONLY" = false ]; then
    if [ ! -d ".git" ]; then
        print_info "Initializing git repository..."
        git init
        print_success "Git repository initialized"
    else
        print_info "Git repository already exists"
    fi
    
    # Create .gitignore if it doesn't exist
    if [ ! -f ".gitignore" ]; then
        print_info "Creating .gitignore..."
        cat > .gitignore << 'EOF'
# Build directories
build/
*/build/

# Results and logs
results/raw_data/
results/logs/
results/plots/
results/analysis/
*.log

# IDE files
.vscode/
.idea/
*.swp
*.swo
*~

# OS files
.DS_Store
Thumbs.db

# Temporary files
*.tmp
*.temp
temp/
tmp/

# Python
__pycache__/
*.pyc
*.pyo
*.pyd
.Python
env/
venv/
.venv/

# CMake
CMakeCache.txt
CMakeFiles/
cmake_install.cmake
Makefile
compile_commands.json

# Datasets (optional - comment out if you want to track datasets)
datasets/*.fvecs
datasets/*.bvecs
datasets/*.bin
datasets/*.ivecs
datasets/temp/

# Algorithm-specific ignores
algorithms/*/build/
algorithms/*/.git/
EOF
        print_success ".gitignore created"
    fi
fi

# Function to add algorithm submodule
add_algorithm_submodule() {
    local name="$1"
    local url="$2"
    local path="algorithms/$name"
    
    if [ -d "$path" ] && [ "$FORCE_SETUP" = false ]; then
        print_warning "Algorithm $name already exists, skipping"
        return 0
    fi
    
    if [ "$FORCE_SETUP" = true ] && [ -d "$path" ]; then
        print_info "Removing existing $name submodule..."
        git submodule deinit -f "$path" 2>/dev/null || true
        rm -rf "$path"
        git rm -f "$path" 2>/dev/null || true
    fi
    
    print_info "Adding $name as submodule..."
    if git submodule add "$url" "$path"; then
        print_success "Added $name submodule"
    else
        print_error "Failed to add $name submodule"
        return 1
    fi
}

# Add algorithm submodules
print_info "Setting up algorithm submodules..."

# Note: Replace these URLs with actual repository URLs
# These are placeholders - you'll need to update them with real repositories

# DiskANN - Microsoft's repository
if command -v git &> /dev/null && git ls-remote --exit-code https://github.com/microsoft/DiskANN.git &> /dev/null; then
    add_algorithm_submodule "diskann" "https://github.com/microsoft/DiskANN.git"
else
    print_warning "DiskANN repository not accessible, skipping"
fi

# Add your local repositories as submodules
print_info "Adding local algorithm repositories..."

# Check if local repositories exist and add them as submodules
LOCAL_REPOS=(
    "DiskANN:../DiskANN"
    "FreshDISKANN:../FreshDISKANN"
    "MN-RU:../MN-RU"
    "Wolverine:../Wolverine"
)

for repo_info in "${LOCAL_REPOS[@]}"; do
    IFS=':' read -r name path <<< "$repo_info"
    
    if [ -d "$PROJECT_ROOT/$path" ]; then
        # Convert to absolute path
        abs_path=$(cd "$PROJECT_ROOT/$path" && pwd)
        
        if [ -d "$abs_path/.git" ]; then
            print_info "Adding local repository: $name"
            add_algorithm_submodule "${name,,}" "$abs_path"  # Convert to lowercase
        else
            print_warning "$name directory exists but is not a git repository: $path"
        fi
    else
        print_warning "Local repository not found: $path"
    fi
done

# Update all submodules
if [ -f ".gitmodules" ]; then
    print_info "Initializing and updating submodules..."
    git submodule update --init --recursive
    print_success "Submodules updated"
fi

# Create initial CMakeLists.txt for adapters if needed
if [ "$ALGORITHMS_ONLY" = false ]; then
    print_info "Setting up adapter CMake files..."
    
    mkdir -p adapters
    
    if [ ! -f "adapters/CMakeLists.txt" ]; then
        cat > adapters/CMakeLists.txt << 'EOF'
# Algorithm Adapters CMakeLists.txt

# Add adapter subdirectories based on available algorithms and build options
if(BUILD_DISKANN AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/diskann)
    add_subdirectory(diskann)
endif()

if(BUILD_FRESH_DISKANN AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/freshdiskann)
    add_subdirectory(fresh_diskann)
endif()

if(BUILD_MNRU AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/mn-ru)
    add_subdirectory(mnru)
endif()

if(BUILD_WOLVERINE AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/wolverine)
    add_subdirectory(wolverine)
endif()

# Template for adding new algorithms:
# if(BUILD_NEW_ALGORITHM AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/new_algorithm)
#     add_subdirectory(new_algorithm)
# endif()
EOF
        print_success "Adapter CMakeLists.txt created"
    fi
    
    # Create benchmark and src CMakeLists.txt files
    mkdir -p benchmark src
    
    if [ ! -f "benchmark/CMakeLists.txt" ]; then
        cat > benchmark/CMakeLists.txt << 'EOF'
# Benchmark CMakeLists.txt

# Create benchmark executable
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

# Add algorithm adapters
target_link_libraries(vector_update_benchmark
    $<TARGET_NAME_IF_EXISTS:diskann_adapter>
    $<TARGET_NAME_IF_EXISTS:fresh_diskann_adapter>
    $<TARGET_NAME_IF_EXISTS:mnru_adapter>
    $<TARGET_NAME_IF_EXISTS:wolverine_adapter>
)
EOF
        print_success "Benchmark CMakeLists.txt created"
    fi
    
    if [ ! -f "src/CMakeLists.txt" ]; then
        cat > src/CMakeLists.txt << 'EOF'
# Framework Core CMakeLists.txt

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

# Add YAML-CPP if available
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(YAML_CPP yaml-cpp)
    if(YAML_CPP_FOUND)
        target_link_libraries(framework_core ${YAML_CPP_LIBRARIES})
        target_include_directories(framework_core PRIVATE ${YAML_CPP_INCLUDE_DIRS})
        target_compile_definitions(framework_core PRIVATE HAVE_YAML_CPP)
    endif()
endif()
EOF
        print_success "Framework CMakeLists.txt created"
    fi
fi

# Create placeholder source files if they don't exist
if [ "$ALGORITHMS_ONLY" = false ]; then
    print_info "Creating placeholder source files..."
    
    # These will be implemented later
    touch src/{vector_index_adapter.cpp,benchmark_framework.cpp,config_manager.cpp,dataset.cpp,utils.cpp}
    touch benchmark/{main.cpp,benchmark_runner.cpp,workload_generator.cpp,performance_analyzer.cpp}
    
    print_success "Placeholder files created"
fi

# Show repository status
print_info ""
print_info "Repository Status"
print_info "=================="

if [ -f ".gitmodules" ]; then
    print_info "Configured submodules:"
    git submodule status 2>/dev/null | while read -r line; do
        print_success "  $line"
    done
else
    print_warning "No submodules configured"
fi

print_info ""
print_info "Algorithm directories:"
if [ -d "algorithms" ]; then
    find algorithms -maxdepth 1 -type d -not -name "algorithms" | while read -r dir; do
        if [ -d "$dir/.git" ]; then
            print_success "  $(basename "$dir") (git repository)"
        else
            print_info "  $(basename "$dir") (directory)"
        fi
    done
fi

print_info ""
print_success "Repository setup completed! 🎉"
print_info ""
print_info "Next steps:"
print_info "1. Review and update configs/algorithms.yaml with correct parameters"
print_info "2. Implement adapter classes for each algorithm in adapters/"
print_info "3. Build the framework: ./scripts/build_all.sh"
print_info "4. Prepare datasets: ./scripts/prepare_datasets.sh"
print_info ""
print_info "For adding new algorithms later, see: docs/adding_algorithms.md"