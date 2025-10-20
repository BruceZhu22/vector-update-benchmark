#!/bin/bash

# Vector Update Benchmark - Build All Script
# This script builds the benchmark framework and all enabled algorithms

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Default settings
BUILD_TYPE="Release"
NUM_THREADS=$(nproc)
CLEAN_BUILD=false
VERBOSE=false

# Function to print colored output
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to show usage
show_usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Options:
    -t, --type TYPE        Build type (Release/Debug) [default: Release]
    -j, --jobs NUM         Number of parallel jobs [default: $(nproc)]
    -c, --clean            Clean build directory before building
    -v, --verbose          Verbose output
    -h, --help             Show this help message

Examples:
    $0                     # Build with default settings
    $0 -t Debug -j 4       # Debug build with 4 jobs
    $0 --clean --verbose   # Clean build with verbose output
EOF
}

# Parse command line arguments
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

print_info "Vector Update Benchmark Build Script"
print_info "======================================"
print_info "Project root: $PROJECT_ROOT"
print_info "Build type: $BUILD_TYPE"
print_info "Parallel jobs: $NUM_THREADS"
print_info "Clean build: $CLEAN_BUILD"

# Change to project root
cd "$PROJECT_ROOT"

# Check dependencies
print_info "Checking dependencies..."

check_dependency() {
    if command -v "$1" &> /dev/null; then
        print_success "$1 found"
        return 0
    else
        print_error "$1 not found"
        return 1
    fi
}

# Required tools
DEPS_OK=true
check_dependency "cmake" || DEPS_OK=false
check_dependency "make" || DEPS_OK=false  
check_dependency "g++" || DEPS_OK=false
check_dependency "git" || DEPS_OK=false

if [ "$DEPS_OK" = false ]; then
    print_error "Missing required dependencies. Please install them first."
    print_info "On Ubuntu/Debian: sudo apt install cmake build-essential git"
    exit 1
fi

# Check for optional dependencies
print_info "Checking optional dependencies..."
check_dependency "pkg-config" || print_warning "pkg-config not found (may affect some builds)"

# Check for MKL
if [ -d "/opt/intel/mkl" ] || [ -f "/usr/include/mkl.h" ]; then
    print_success "Intel MKL found"
    HAS_MKL=true
else
    print_warning "Intel MKL not found (required for DiskANN)"
    HAS_MKL=false
fi

# Initialize and update git submodules
print_info "Initializing git submodules..."
if [ -f ".gitmodules" ]; then
    git submodule update --init --recursive
    print_success "Git submodules initialized"
else
    print_warning "No git submodules found"
fi

# Create build directory
BUILD_DIR="$PROJECT_ROOT/build"
if [ "$CLEAN_BUILD" = true ] && [ -d "$BUILD_DIR" ]; then
    print_info "Cleaning build directory..."
    rm -rf "$BUILD_DIR"
fi

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# Configure CMake
print_info "Configuring CMake..."
CMAKE_ARGS=(
    "-DCMAKE_BUILD_TYPE=$BUILD_TYPE"
    "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"
)

if [ "$VERBOSE" = true ]; then
    CMAKE_ARGS+=("-DCMAKE_VERBOSE_MAKEFILE=ON")
fi

# Add algorithm-specific flags based on availability
if [ "$HAS_MKL" = true ]; then
    CMAKE_ARGS+=("-DBUILD_DISKANN=ON")
    CMAKE_ARGS+=("-DBUILD_FRESH_DISKANN=ON")
else
    print_warning "Disabling DiskANN builds due to missing MKL"
    CMAKE_ARGS+=("-DBUILD_DISKANN=OFF")
    CMAKE_ARGS+=("-DBUILD_FRESH_DISKANN=OFF")
fi

# Always try to build MN-RU and Wolverine (fewer dependencies)
CMAKE_ARGS+=("-DBUILD_MNRU=ON")
CMAKE_ARGS+=("-DBUILD_WOLVERINE=ON")
CMAKE_ARGS+=("-DBUILD_TESTS=ON")
CMAKE_ARGS+=("-DBUILD_TOOLS=ON")

print_info "CMake configuration: ${CMAKE_ARGS[*]}"

if ! cmake "${CMAKE_ARGS[@]}" ..; then
    print_error "CMake configuration failed"
    exit 1
fi

print_success "CMake configuration completed"

# Build the project
print_info "Building project with $NUM_THREADS parallel jobs..."
if [ "$VERBOSE" = true ]; then
    make -j "$NUM_THREADS" VERBOSE=1
else
    make -j "$NUM_THREADS"
fi

if [ $? -eq 0 ]; then
    print_success "Build completed successfully!"
else
    print_error "Build failed"
    exit 1
fi

# Create results directories
print_info "Creating results directories..."
mkdir -p "$PROJECT_ROOT/results/"{raw_data,plots,analysis}

# Show build summary
print_info ""
print_info "Build Summary"
print_info "============="
print_info "Build directory: $BUILD_DIR"
print_info "Executables:"

# List built executables
if [ -d "$BUILD_DIR/benchmark" ]; then
    find "$BUILD_DIR" -type f -executable -name "*benchmark*" | while read -r exe; do
        print_success "  $(basename "$exe")"
    done
fi

if [ -d "$BUILD_DIR/tools" ]; then
    find "$BUILD_DIR/tools" -type f -executable | while read -r exe; do
        print_success "  $(basename "$exe")"
    done
fi

print_info ""
print_info "Next steps:"
print_info "1. Prepare datasets: ./scripts/prepare_datasets.sh"
print_info "2. Run benchmarks: ./scripts/run_benchmarks.sh"
print_info "3. Generate reports: ./scripts/generate_reports.py"

print_success "All done! 🚀"