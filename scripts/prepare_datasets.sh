#!/bin/bash

# Vector Update Benchmark - Dataset Preparation Script
# This script downloads, prepares, and validates datasets for benchmarking

set -e

# Colors for output  
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
DATASETS_DIR="$PROJECT_ROOT/datasets"

print_info() { echo -e "${BLUE}[INFO]${NC} $1"; }
print_success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }
print_warning() { echo -e "${YELLOW}[WARNING]${NC} $1"; }
print_error() { echo -e "${RED}[ERROR]${NC} $1"; }

show_usage() {
    cat << EOF
Usage: $0 [OPTIONS] [DATASETS...]

Options:
    --download-only     Only download, don't process
    --no-download       Skip downloads, only process existing data  
    --force             Force re-download and re-process
    --synthetic-only    Only generate synthetic datasets
    -h, --help          Show this help message

Dataset options:
    sift1m, sift10m, gist1m, synthetic, all (default)

Examples:
    $0                        # Prepare all datasets
    $0 sift1m gist1m         # Prepare only SIFT1M and GIST1M
    $0 --synthetic-only      # Generate only synthetic datasets
    $0 --download-only sift1m # Only download SIFT1M
EOF
}

# Default settings
DOWNLOAD_ONLY=false
NO_DOWNLOAD=false
FORCE=false
SYNTHETIC_ONLY=false
DATASETS_TO_PREPARE=()

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --download-only)
            DOWNLOAD_ONLY=true
            shift
            ;;
        --no-download)
            NO_DOWNLOAD=true
            shift
            ;;
        --force)
            FORCE=true
            shift
            ;;
        --synthetic-only)
            SYNTHETIC_ONLY=true
            shift
            ;;
        -h|--help)
            show_usage
            exit 0
            ;;
        sift1m|sift10m|gist1m|synthetic|all)
            DATASETS_TO_PREPARE+=("$1")
            shift
            ;;
        *)
            print_error "Unknown option: $1"
            show_usage
            exit 1
            ;;
    esac
done

# Default to all datasets if none specified
if [ ${#DATASETS_TO_PREPARE[@]} -eq 0 ]; then
    if [ "$SYNTHETIC_ONLY" = true ]; then
        DATASETS_TO_PREPARE=("synthetic")
    else
        DATASETS_TO_PREPARE=("all")
    fi
fi

print_info "Dataset Preparation Script"
print_info "========================="
print_info "Project root: $PROJECT_ROOT"
print_info "Datasets directory: $DATASETS_DIR"
print_info "Datasets to prepare: ${DATASETS_TO_PREPARE[*]}"

# Create datasets directory structure
mkdir -p "$DATASETS_DIR"/{sift,gist,synthetic,temp}

# Function to check if file exists and is not empty
file_exists() {
    [ -f "$1" ] && [ -s "$1" ]
}

# Function to download file with progress
download_file() {
    local url="$1"
    local output="$2"
    local description="$3"
    
    if file_exists "$output" && [ "$FORCE" = false ]; then
        print_info "$description already exists, skipping download"
        return 0
    fi
    
    print_info "Downloading $description..."
    print_info "URL: $url"
    print_info "Output: $output"
    
    # Try wget first, then curl
    if command -v wget &> /dev/null; then
        wget --progress=bar --show-progress -O "$output" "$url"
    elif command -v curl &> /dev/null; then
        curl -L --progress-bar -o "$output" "$url"  
    else
        print_error "Neither wget nor curl found. Please install one of them."
        return 1
    fi
    
    if file_exists "$output"; then
        print_success "Downloaded $description"
        return 0
    else
        print_error "Failed to download $description"
        return 1
    fi
}

# Function to extract archive
extract_archive() {
    local archive="$1"
    local dest_dir="$2"
    local description="$3"
    
    print_info "Extracting $description..."
    
    case "$archive" in
        *.tar.gz|*.tgz)
            tar -xzf "$archive" -C "$dest_dir"
            ;;
        *.tar)
            tar -xf "$archive" -C "$dest_dir"
            ;;
        *.zip)
            unzip -q "$archive" -d "$dest_dir"
            ;;
        *)
            print_error "Unsupported archive format: $archive"
            return 1
            ;;
    esac
    
    print_success "Extracted $description"
}

# Function to prepare SIFT dataset
prepare_sift() {
    local dataset_size="$1"  # "1m" or "10m"
    local sift_dir="$DATASETS_DIR/sift"
    
    print_info "Preparing SIFT$dataset_size dataset..."
    
    if [ "$dataset_size" = "1m" ]; then
        local url="ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"
        local archive="$DATASETS_DIR/temp/sift.tar.gz"
        local extracted_dir="sift"
    else
        local url="ftp://ftp.irisa.fr/local/texmex/corpus/bigann.tar.gz"  
        local archive="$DATASETS_DIR/temp/bigann.tar.gz"
        local extracted_dir="bigann"
    fi
    
    if [ "$NO_DOWNLOAD" = false ]; then
        download_file "$url" "$archive" "SIFT$dataset_size"
        extract_archive "$archive" "$DATASETS_DIR/temp" "SIFT$dataset_size"
    fi
    
    # Move files to proper location
    if [ -d "$DATASETS_DIR/temp/$extracted_dir" ]; then
        cp -r "$DATASETS_DIR/temp/$extracted_dir"/* "$sift_dir/"
        print_success "SIFT$dataset_size dataset prepared"
    else
        print_error "Failed to find extracted SIFT$dataset_size files"
        return 1
    fi
}

# Function to prepare GIST dataset  
prepare_gist() {
    local gist_dir="$DATASETS_DIR/gist"
    local url="ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz"
    local archive="$DATASETS_DIR/temp/gist.tar.gz"
    
    print_info "Preparing GIST dataset..."
    
    if [ "$NO_DOWNLOAD" = false ]; then
        download_file "$url" "$archive" "GIST1M"
        extract_archive "$archive" "$DATASETS_DIR/temp" "GIST1M"  
    fi
    
    if [ -d "$DATASETS_DIR/temp/gist" ]; then
        cp -r "$DATASETS_DIR/temp/gist"/* "$gist_dir/"
        print_success "GIST dataset prepared"
    else
        print_error "Failed to find extracted GIST files"
        return 1
    fi
}

# Function to generate synthetic datasets
generate_synthetic() {
    local synthetic_dir="$DATASETS_DIR/synthetic"
    
    print_info "Generating synthetic datasets..."
    
    # Check if synthetic data generator exists
    local generator="$PROJECT_ROOT/build/tools/synthetic_data_generator"
    if [ ! -f "$generator" ]; then
        print_warning "Synthetic data generator not found. Building it first..."
        cd "$PROJECT_ROOT" && make -C build synthetic_data_generator
    fi
    
    if [ -f "$generator" ]; then
        # Generate different synthetic datasets
        print_info "Generating random_100k_128d..."
        "$generator" --size 100000 --dimension 128 --distribution gaussian \
                    --output "$synthetic_dir/random_100k_128d.bin"
        
        print_info "Generating random_1m_64d..."  
        "$generator" --size 1000000 --dimension 64 --distribution gaussian \
                    --output "$synthetic_dir/random_1m_64d.bin"
                    
        print_success "Synthetic datasets generated"
    else
        print_error "Failed to build synthetic data generator"
        return 1
    fi
}

# Function to validate dataset  
validate_dataset() {
    local dataset_path="$1"
    local expected_size="$2"
    local expected_dim="$3"
    
    if [ ! -f "$dataset_path" ]; then
        print_error "Dataset not found: $dataset_path"
        return 1
    fi
    
    # Use dataset validator tool if available
    local validator="$PROJECT_ROOT/build/tools/dataset_validator"
    if [ -f "$validator" ]; then
        "$validator" "$dataset_path" "$expected_size" "$expected_dim"
    else
        # Basic file size check
        local file_size=$(stat -f%z "$dataset_path" 2>/dev/null || stat -c%s "$dataset_path")
        print_info "Dataset size: $file_size bytes"
    fi
}

# Main preparation logic
main() {
    cd "$PROJECT_ROOT"
    
    for dataset in "${DATASETS_TO_PREPARE[@]}"; do
        case "$dataset" in
            "sift1m")
                prepare_sift "1m"
                ;;
            "sift10m") 
                prepare_sift "10m"
                ;;
            "gist1m")
                prepare_gist
                ;;
            "synthetic")
                generate_synthetic
                ;;
            "all")
                if [ "$SYNTHETIC_ONLY" = false ]; then
                    prepare_sift "1m"
                    prepare_gist  
                fi
                generate_synthetic
                ;;
            *)
                print_error "Unknown dataset: $dataset"
                ;;
        esac
    done
    
    # Cleanup temp files unless debugging
    if [ -d "$DATASETS_DIR/temp" ] && [ -z "$DEBUG" ]; then
        print_info "Cleaning up temporary files..."
        rm -rf "$DATASETS_DIR/temp"
    fi
    
    # Show summary
    print_info ""
    print_info "Dataset Summary"
    print_info "==============="
    
    find "$DATASETS_DIR" -name "*.fvecs" -o -name "*.bvecs" -o -name "*.bin" | while read -r file; do
        if [ -f "$file" ]; then
            local size=$(stat -f%z "$file" 2>/dev/null || stat -c%s "$file")
            print_success "$(basename "$file"): $(numfmt --to=iec "$size")"
        fi
    done
    
    print_success "Dataset preparation completed! 📊"
    print_info ""
    print_info "Next step: Run benchmarks with ./scripts/run_benchmarks.sh"
}

# Run main function
main