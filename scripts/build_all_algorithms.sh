#!/bin/bash

# Vector Update Benchmark - Build All Algorithms Script
# This script builds all algorithm implementations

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
ALGORITHMS_DIR="$PROJECT_ROOT/algorithms"

# Default settings
BUILD_TYPE="Release"
NUM_THREADS=$(nproc)
CLEAN_BUILD=false
VERBOSE=false

# Algorithm selection
BUILD_DISKANN=true
BUILD_MNRU=true
BUILD_WOLVERINE=true
BUILD_PIPEANN=true

show_usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Build all algorithm implementations for vector update benchmarking.

Options:
    -t, --type TYPE        Build type (Release/Debug) [default: Release]
    -j, --jobs NUM         Number of parallel jobs [default: $(nproc)]
    -c, --clean            Clean build directories before building
    -v, --verbose          Verbose output
    
    --only-diskann         Build only DiskANN
    --only-mnru           Build only MN-RU
    --only-wolverine      Build only Wolverine
    --only-pipeann        Build only PipeANN
    
    --skip-diskann        Skip DiskANN build
    --skip-mnru          Skip MN-RU build
    --skip-wolverine     Skip Wolverine build
    --skip-pipeann       Skip PipeANN build
    
    -h, --help            Show this help message

Examples:
    $0                      # Build all algorithms
    $0 --only-pipeann       # Build only PipeANN
    $0 --skip-diskann -j 16 # Skip DiskANN, use 16 threads
    $0 -c -v                # Clean build with verbose output
EOF
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -t|--type)
            BUILD_TYPE="$2"
            shift 2
            ;;
        -j|--jobs)
            NUM_THREADS="$2"
            shift 2
            ;;
        -c|--clean)
            CLEAN_BUILD=true
            shift
            ;;
        -v|--verbose)
            VERBOSE=true
            shift
            ;;
        --only-diskann)
            BUILD_DISKANN=true
            BUILD_MNRU=false
            BUILD_WOLVERINE=false
            BUILD_PIPEANN=false
            shift
            ;;
        --only-mnru)
            BUILD_DISKANN=false
            BUILD_MNRU=true
            BUILD_WOLVERINE=false
            BUILD_PIPEANN=false
            shift
            ;;
        --only-wolverine)
            BUILD_DISKANN=false
            BUILD_MNRU=false
            BUILD_WOLVERINE=true
            BUILD_PIPEANN=false
            shift
            ;;
        --only-pipeann)
            BUILD_DISKANN=false
            BUILD_MNRU=false
            BUILD_WOLVERINE=false
            BUILD_PIPEANN=true
            shift
            ;;
        --skip-diskann)
            BUILD_DISKANN=false
            shift
            ;;
        --skip-mnru)
            BUILD_MNRU=false
            shift
            ;;
        --skip-wolverine)
            BUILD_WOLVERINE=false
            shift
            ;;
        --skip-pipeann)
            BUILD_PIPEANN=false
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

print_info "====================================="
print_info "Build All Algorithms"
print_info "====================================="
print_info "Build type: $BUILD_TYPE"
print_info "Parallel jobs: $NUM_THREADS"
print_info "Clean build: $CLEAN_BUILD"
print_info ""

# Build success tracker
SUCCESSFUL_BUILDS=()
FAILED_BUILDS=()

# Function to build an algorithm
build_algorithm() {
    local algo_name=$1
    local algo_dir=$2
    local build_cmd=$3
    
    print_info ""
    print_info "======================================" 
    print_info "Building: $algo_name"
    print_info "Directory: $algo_dir"
    print_info "======================================"
    
    if [ ! -d "$algo_dir" ]; then
        print_error "$algo_name directory not found: $algo_dir"
        FAILED_BUILDS+=("$algo_name (directory not found)")
        return 1
    fi
    
    cd "$algo_dir"
    
    # Clean build directory if requested
    if [ "$CLEAN_BUILD" = true ]; then
        print_info "Cleaning build directory..."
        rm -rf build
    fi
    
    # Execute build command
    print_info "Build command: $build_cmd"
    
    local start_time=$(date +%s)
    
    if [ "$VERBOSE" = true ]; then
        eval "$build_cmd"
        local build_result=$?
    else
        eval "$build_cmd" > "$PROJECT_ROOT/build_${algo_name}.log" 2>&1
        local build_result=$?
    fi
    
    local end_time=$(date +%s)
    local duration=$((end_time - start_time))
    
    if [ $build_result -eq 0 ]; then
        print_success "$algo_name built successfully in ${duration}s"
        SUCCESSFUL_BUILDS+=("$algo_name")
        return 0
    else
        print_error "$algo_name build failed after ${duration}s"
        if [ "$VERBOSE" = false ]; then
            print_info "Check log: $PROJECT_ROOT/build_${algo_name}.log"
        fi
        FAILED_BUILDS+=("$algo_name")
        return 1
    fi
}

# Build DiskANN
if [ "$BUILD_DISKANN" = true ]; then
    build_algorithm "DiskANN" "$ALGORITHMS_DIR/diskann" \
        "mkdir -p build && cd build && cmake -DCMAKE_BUILD_TYPE=$BUILD_TYPE .. && make -j$NUM_THREADS"
fi

# Build MN-RU
if [ "$BUILD_MNRU" = true ]; then
    # Check if MN-RU has a build script
    if [ -f "$ALGORITHMS_DIR/mnru/shell/build.sh" ]; then
        build_algorithm "MN-RU" "$ALGORITHMS_DIR/mnru" \
            "bash shell/build.sh"
    else
        build_algorithm "MN-RU" "$ALGORITHMS_DIR/mnru" \
            "mkdir -p build && cd build && cmake -DCMAKE_BUILD_TYPE=$BUILD_TYPE .. && make -j$NUM_THREADS"
    fi
fi

# Build Wolverine
if [ "$BUILD_WOLVERINE" = true ]; then
    if [ -f "$ALGORITHMS_DIR/wolverine/Makefile" ]; then
        build_algorithm "Wolverine" "$ALGORITHMS_DIR/wolverine" \
            "make -j$NUM_THREADS"
    else
        build_algorithm "Wolverine" "$ALGORITHMS_DIR/wolverine" \
            "mkdir -p build && cd build && cmake -DCMAKE_BUILD_TYPE=$BUILD_TYPE .. && make -j$NUM_THREADS"
    fi
fi

# Build PipeANN
if [ "$BUILD_PIPEANN" = true ]; then
    # First build liburing
    if [ -d "$ALGORITHMS_DIR/PipeANN/third_party/liburing" ]; then
        print_info "Building liburing for PipeANN..."
        cd "$ALGORITHMS_DIR/PipeANN/third_party/liburing"
        if [ ! -f "Makefile" ]; then
            ./configure
        fi
        make -j$NUM_THREADS
        cd "$ALGORITHMS_DIR/PipeANN"
    fi
    
    build_algorithm "PipeANN" "$ALGORITHMS_DIR/PipeANN" \
        "bash build.sh"
fi

# Print summary
cd "$PROJECT_ROOT"

print_info ""
print_info "======================================"
print_info "Build Summary"
print_info "======================================"

if [ ${#SUCCESSFUL_BUILDS[@]} -gt 0 ]; then
    print_info "Successful builds (${#SUCCESSFUL_BUILDS[@]}):"
    for algo in "${SUCCESSFUL_BUILDS[@]}"; do
        print_success "  ✓ $algo"
    done
fi

if [ ${#FAILED_BUILDS[@]} -gt 0 ]; then
    echo ""
    print_info "Failed builds (${#FAILED_BUILDS[@]}):"
    for algo in "${FAILED_BUILDS[@]}"; do
        print_error "  ✗ $algo"
    done
    echo ""
    print_warning "Some algorithms failed to build. Check the logs for details."
    exit 1
else
    echo ""
    print_success "All selected algorithms built successfully! ✓"
    echo ""
    print_info "Next steps:"
    print_info "1. Prepare datasets: ./scripts/prepare_datasets.sh"
    print_info "2. Run unified tests: ./scripts/run_unified_benchmark.sh"
fi

print_info "======================================"