#!/bin/bash

# Vector Update Benchmark - Unified Dependencies Setup
# This script installs all dependencies required by all algorithms in the benchmark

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

print_info "====================================="
print_info "Unified Dependencies Setup"
print_info "====================================="
print_info "This script will install dependencies for:"
print_info "  - DiskANN/Fresh-DiskANN"
print_info "  - MN-RU"
print_info "  - Wolverine"
print_info "  - PipeANN/OdinANN"
print_info ""

# Check if running as root
if [ "$EUID" -eq 0 ]; then 
    print_warning "Running as root. Will install system packages directly."
    SUDO=""
else
    SUDO="sudo"
fi

# Detect OS
print_info "Detecting operating system..."
if [ -f /etc/os-release ]; then
    . /etc/os-release
    OS=$ID
    VER=$VERSION_ID
    print_info "Detected: $PRETTY_NAME"
else
    print_error "Cannot detect OS. /etc/os-release not found."
    exit 1
fi

# Check Ubuntu version
if [ "$OS" != "ubuntu" ]; then
    print_warning "This script is tested on Ubuntu. Your OS is $OS."
    read -p "Continue anyway? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

print_info ""
print_info "Installing basic build tools..."
$SUDO apt update
$SUDO apt install -y \
    build-essential \
    cmake \
    g++ \
    make \
    git \
    wget \
    curl \
    pkg-config

print_success "Basic tools installed"

# Common dependencies for all algorithms
print_info ""
print_info "Installing common dependencies..."
$SUDO apt install -y \
    libboost-all-dev \
    libaio-dev \
    libgoogle-perftools-dev \
    clang-format \
    libeigen3-dev \
    libomp-dev

print_success "Common dependencies installed"

# Intel MKL (for DiskANN and PipeANN)
print_info ""
print_info "Installing Intel MKL..."

# Check Ubuntu version for MKL installation
if [[ "$VER" =~ ^2[0-9]\. ]] && [ "${VER%%.*}" -ge 20 ]; then
    # Ubuntu 20.04 and later
    print_info "Installing MKL from apt repository (Ubuntu $VER)..."
    $SUDO apt install -y libmkl-full-dev || {
        print_warning "Failed to install MKL from apt. Trying alternative method..."
        install_mkl_manually
    }
else
    # Earlier Ubuntu versions
    print_warning "Ubuntu $VER detected. Installing MKL manually..."
    install_mkl_manually
fi

install_mkl_manually() {
    print_info "Downloading Intel oneAPI MKL installer..."
    
    MKL_URL="https://registrationcenter-download.intel.com/akdlm/IRC_NAS/18487/l_BaseKit_p_2022.1.2.146.sh"
    MKL_INSTALLER="$PROJECT_ROOT/temp_mkl_installer.sh"
    
    mkdir -p "$PROJECT_ROOT/temp"
    
    if command -v wget &> /dev/null; then
        wget -q --show-progress -O "$MKL_INSTALLER" "$MKL_URL" || {
            print_error "Failed to download MKL installer"
            return 1
        }
    elif command -v curl &> /dev/null; then
        curl -L --progress-bar -o "$MKL_INSTALLER" "$MKL_URL" || {
            print_error "Failed to download MKL installer"
            return 1
        }
    fi
    
    chmod +x "$MKL_INSTALLER"
    
    print_info "Installing MKL (this may take a while)..."
    $SUDO sh "$MKL_INSTALLER" -a --components intel.oneapi.lin.mkl.devel --action install --eula accept -s
    
    rm -f "$MKL_INSTALLER"
    
    print_success "MKL installed manually"
}

# Check MKL installation
if [ -d "/opt/intel/mkl" ] || [ -f "/usr/include/mkl.h" ]; then
    print_success "Intel MKL is available"
else
    print_warning "Intel MKL may not be installed correctly. Some algorithms may not build."
fi

# Python dependencies
print_info ""
print_info "Installing Python and dependencies..."
$SUDO apt install -y \
    python3 \
    python3-dev \
    python3-pip \
    python3-venv

# Install Python packages for analysis
print_info "Installing Python analysis packages..."
pip3 install --user --upgrade pip
pip3 install --user numpy pandas matplotlib seaborn pyyaml scipy scikit-learn

# For PipeANN Python interface
print_info "Installing pybind11 for PipeANN..."
pip3 install --user "pybind11[global]"

print_success "Python dependencies installed"

# liburing for PipeANN (if not using AIO)
print_info ""
print_info "Checking liburing for PipeANN..."
if [ -d "$PROJECT_ROOT/algorithms/PipeANN/third_party/liburing" ]; then
    print_info "Building liburing from source (included in PipeANN)..."
    cd "$PROJECT_ROOT/algorithms/PipeANN/third_party/liburing"
    
    if [ ! -f "Makefile" ]; then
        ./configure
    fi
    
    if ! make -j$(nproc) 2>&1 | grep -q "Nothing to be done\|is up to date"; then
        print_success "liburing built successfully"
    else
        print_info "liburing already built"
    fi
    
    cd "$PROJECT_ROOT"
else
    print_warning "PipeANN not found. Skipping liburing build."
fi

# Optional: Install jemalloc or tcmalloc
print_info ""
print_info "Installing memory allocators..."
$SUDO apt install -y libtcmalloc-minimal4 libjemalloc-dev || {
    print_warning "Failed to install some memory allocators (not critical)"
}

# Create summary
print_info ""
print_info "======================================"
print_info "Dependency Installation Summary"
print_info "======================================"

# Check key dependencies
check_dependency() {
    local name=$1
    local check_cmd=$2
    
    if eval "$check_cmd" &> /dev/null; then
        print_success "✓ $name"
        return 0
    else
        print_error "✗ $name (MISSING)"
        return 1
    fi
}

DEPS_OK=true

echo ""
print_info "Build Tools:"
check_dependency "CMake" "cmake --version" || DEPS_OK=false
check_dependency "GCC/G++" "g++ --version" || DEPS_OK=false
check_dependency "Make" "make --version" || DEPS_OK=false

echo ""
print_info "Libraries:"
check_dependency "Boost" "ldconfig -p | grep -q libboost" || DEPS_OK=false
check_dependency "Intel MKL" "[ -d /opt/intel/mkl ] || [ -f /usr/include/mkl.h ]" || DEPS_OK=false
check_dependency "AIO" "ldconfig -p | grep -q libaio" || DEPS_OK=false
check_dependency "TCMalloc" "ldconfig -p | grep -q libtcmalloc" || DEPS_OK=false
check_dependency "Eigen3" "[ -d /usr/include/eigen3 ]" || DEPS_OK=false

echo ""
print_info "Python Environment:"
check_dependency "Python3" "python3 --version" || DEPS_OK=false
check_dependency "pip3" "pip3 --version" || DEPS_OK=false
check_dependency "NumPy" "python3 -c 'import numpy'" || DEPS_OK=false
check_dependency "Pandas" "python3 -c 'import pandas'" || DEPS_OK=false
check_dependency "Matplotlib" "python3 -c 'import matplotlib'" || DEPS_OK=false
check_dependency "pybind11" "python3 -c 'import pybind11'" || DEPS_OK=false

echo ""
if [ "$DEPS_OK" = true ]; then
    print_success "All dependencies installed successfully! ✓"
else
    print_warning "Some dependencies are missing. You may encounter build issues."
fi

print_info ""
print_info "======================================"
print_info "Algorithm-Specific Notes:"
print_info "======================================"
print_info "DiskANN/Fresh-DiskANN:"
print_info "  - Requires Intel MKL"
print_info "  - Uses Boost, AIO"
print_info ""
print_info "MN-RU:"
print_info "  - Requires Boost"
print_info "  - Relatively simple dependencies"
print_info ""
print_info "Wolverine:"
print_info "  - Minimal dependencies"
print_info "  - Uses standard C++ libraries"
print_info ""
print_info "PipeANN/OdinANN:"
print_info "  - Requires Intel MKL, Eigen3"
print_info "  - Uses liburing (included) or AIO"
print_info "  - Optional: Python interface with pybind11"
print_info ""
print_info "Next steps:"
print_info "1. Build individual algorithms: cd algorithms/<name> && ./build.sh"
print_info "2. Or use unified build: ./scripts/build_all_algorithms.sh"
print_info "======================================"