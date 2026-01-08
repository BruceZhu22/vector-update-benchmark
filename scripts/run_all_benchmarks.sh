#!/bin/bash

# =============================================================================
# All Algorithms Benchmark Script (Fixed Recall @ 0.95)
# Runs all algorithms on SIFT1M and GIST1M datasets
# Uses unified_dynamic_benchmark with binary search for target recall
# Tracks distance computations for all operations
# =============================================================================

set -e

# Configuration
PROJECT_ROOT="/workspace/vector-update-benchmark"
BUILD_DIR="${PROJECT_ROOT}/build"
OUTPUT_DIR="${PROJECT_ROOT}/benchmark_results"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# Benchmark parameters
INITIAL_SIZE=1000000
DELETE_SIZE=50000
INSERT_SIZE=50000
NUM_CYCLES=10
NUM_QUERIES=1000
K=10
TARGET_RECALL=0.95
NUM_THREADS=96

# DiskANN variants (mutually exclusive - must compile separately)
DISKANN_VARIANTS=("greator" "ipdiskann" "lmdiskann" "cleann")

# Non-DiskANN algorithms (can run together in same build)
BASE_ALGORITHMS=("hnsw" "wolverine" "mnru")

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Create output directory
mkdir -p "${OUTPUT_DIR}"

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to compile with specific DiskANN variant
compile_variant() {
    local variant=$1
    log_info "Compiling with DISKANN_VARIANT=${variant}..."
    
    cd "${PROJECT_ROOT}"
    rm -rf "${BUILD_DIR}"
    mkdir -p "${BUILD_DIR}"
    cd "${BUILD_DIR}"
    
    if cmake .. -DDISKANN_VARIANT="${variant}" > cmake_${variant}.log 2>&1; then
        if make -j$(nproc) > make_${variant}.log 2>&1; then
            log_success "Compilation successful for ${variant}"
            return 0
        else
            log_error "Make failed for ${variant}. Check ${BUILD_DIR}/make_${variant}.log"
            cat "${BUILD_DIR}/make_${variant}.log" | tail -20
            return 1
        fi
    else
        log_error "CMake failed for ${variant}. Check ${BUILD_DIR}/cmake_${variant}.log"
        return 1
    fi
}

# Function to run unified benchmark for a dataset
run_unified_benchmark() {
    local dataset=$1
    local algorithm=$2
    local output_file="${OUTPUT_DIR}/${dataset}_${algorithm}_${TIMESTAMP}.txt"
    
    local dataset_path=""
    case $dataset in
        sift)
            dataset_path="datasets/sift"
            ;;
        gist)
            dataset_path="datasets/gist"
            ;;
        laion)
            dataset_path="/data/share/users/pqyin/data/laion400m"
            ;;
    esac
    
    log_info "Running ${dataset^^} benchmark for ${algorithm} @ ${TARGET_RECALL} recall..."
    
    cd "${PROJECT_ROOT}"
    
    local timeout_sec=14400  # 4 hours timeout
    
    if timeout ${timeout_sec} ./build/tools/unified_dynamic_benchmark \
        --dataset "${dataset}" \
        --dataset-path "${dataset_path}" \
        --algorithm "${algorithm}" \
        --initial-size ${INITIAL_SIZE} \
        --delete-size ${DELETE_SIZE} \
        --insert-size ${INSERT_SIZE} \
        --cycles ${NUM_CYCLES} \
        --queries ${NUM_QUERIES} \
        --k ${K} \
        --target-recall ${TARGET_RECALL} \
        --threads ${NUM_THREADS} \
        > "${output_file}" 2>&1; then
        log_success "${dataset^^} ${algorithm} completed. Output: ${output_file}"
        return 0
    else
        log_error "${dataset^^} ${algorithm} failed or timed out. Check ${output_file}"
        return 1
    fi
}

# Function to print final summary
print_summary() {
    echo ""
    echo "=============================================="
    echo "BENCHMARK SUMMARY"
    echo "=============================================="
    echo "Timestamp: ${TIMESTAMP}"
    echo "Output directory: ${OUTPUT_DIR}"
    echo "Target Recall: ${TARGET_RECALL}"
    echo ""
    echo "Parameters:"
    echo "  Initial size: ${INITIAL_SIZE}"
    echo "  Delete/Insert per cycle: ${DELETE_SIZE}/${INSERT_SIZE}"
    echo "  Cycles: ${NUM_CYCLES}"
    echo ""
    echo "Results files:"
    ls -la "${OUTPUT_DIR}"/*_${TIMESTAMP}.txt 2>/dev/null || echo "No results files found"
    echo ""
}

# Main execution
main() {
    echo "=============================================="
    echo "Unified Dynamic Benchmark Runner"
    echo "=============================================="
    echo "Configuration:"
    echo "  Initial size: ${INITIAL_SIZE}"
    echo "  Delete/Insert per cycle: ${DELETE_SIZE}/${INSERT_SIZE}"
    echo "  Number of cycles: ${NUM_CYCLES}"
    echo "  Target Recall: ${TARGET_RECALL}"
    echo "  Queries: ${NUM_QUERIES}"
    echo "  k: ${K}"
    echo "=============================================="
    echo ""
    
    local total_start=$(date +%s)
    local failed_tests=()
    local passed_tests=()
    
    # Parse command line arguments
    RUN_SIFT=true
    RUN_GIST=true
    RUN_LAION=false
    SELECTED_ALGORITHMS=()
    
    while [[ $# -gt 0 ]]; do
        case $1 in
            --sift-only)
                RUN_GIST=false
                RUN_LAION=false
                shift
                ;;
            --gist-only)
                RUN_SIFT=false
                RUN_LAION=false
                shift
                ;;
            --laion-only)
                RUN_SIFT=false
                RUN_GIST=false
                RUN_LAION=true
                shift
                ;;
            --all-datasets)
                RUN_SIFT=true
                RUN_GIST=true
                RUN_LAION=true
                shift
                ;;
            --algorithms)
                IFS=',' read -ra SELECTED_ALGORITHMS <<< "$2"
                shift 2
                ;;
            --initial-size)
                INITIAL_SIZE=$2
                shift 2
                ;;
            --delete-size)
                DELETE_SIZE=$2
                shift 2
                ;;
            --insert-size)
                INSERT_SIZE=$2
                shift 2
                ;;
            --cycles)
                NUM_CYCLES=$2
                shift 2
                ;;
            --target-recall)
                TARGET_RECALL=$2
                shift 2
                ;;
            --help)
                echo "Usage: $0 [options]"
                echo "Options:"
                echo "  --sift-only           Run only SIFT1M benchmarks"
                echo "  --gist-only           Run only GIST1M benchmarks"
                echo "  --laion-only          Run only LAION benchmarks"
                echo "  --all-datasets        Run all datasets (SIFT, GIST, LAION)"
                echo "  --algorithms <list>   Comma-separated list of algorithms"
                echo "                        (e.g., hnsw,wolverine,greator)"
                echo "  --initial-size <n>    Initial index size (default: 1000000)"
                echo "  --delete-size <n>     Delete size per cycle (default: 50000)"
                echo "  --insert-size <n>     Insert size per cycle (default: 50000)"
                echo "  --cycles <n>          Number of cycles (default: 10)"
                echo "  --target-recall <f>   Target recall (default: 0.95)"
                echo ""
                echo "Available algorithms:"
                echo "  Base: ${BASE_ALGORITHMS[*]}"
                echo "  DiskANN variants: ${DISKANN_VARIANTS[*]}"
                exit 0
                ;;
            *)
                log_warning "Unknown option: $1"
                shift
                ;;
        esac
    done
    
    # Determine datasets to run
    DATASETS=()
    if $RUN_SIFT; then DATASETS+=("sift"); fi
    if $RUN_GIST; then DATASETS+=("gist"); fi
    if $RUN_LAION; then DATASETS+=("laion"); fi
    
    log_info "Datasets: ${DATASETS[*]}"
    
    # Determine which algorithms to run
    if [ ${#SELECTED_ALGORITHMS[@]} -eq 0 ]; then
        ALL_ALGORITHMS=("${BASE_ALGORITHMS[@]}" "${DISKANN_VARIANTS[@]}")
    else
        ALL_ALGORITHMS=("${SELECTED_ALGORITHMS[@]}")
    fi
    
    log_info "Algorithms: ${ALL_ALGORITHMS[*]}"
    echo ""
    
    # First, compile and run base algorithms (non-DiskANN)
    local base_to_run=()
    for algo in "${ALL_ALGORITHMS[@]}"; do
        for base_algo in "${BASE_ALGORITHMS[@]}"; do
            if [[ "${algo}" == "${base_algo}" ]]; then
                base_to_run+=("${algo}")
            fi
        done
    done
    
    if [ ${#base_to_run[@]} -gt 0 ]; then
        log_info "=== Running base algorithms: ${base_to_run[*]} ==="
        
        if compile_variant "none"; then
            for algo in "${base_to_run[@]}"; do
                for dataset in "${DATASETS[@]}"; do
                    if run_unified_benchmark "${dataset}" "${algo}"; then
                        passed_tests+=("${dataset^^}-${algo}")
                    else
                        failed_tests+=("${dataset^^}-${algo}")
                    fi
                done
            done
        else
            log_error "Failed to compile base algorithms"
            for algo in "${base_to_run[@]}"; do
                for dataset in "${DATASETS[@]}"; do
                    failed_tests+=("${dataset^^}-${algo}")
                done
            done
        fi
    fi
    
    # Run DiskANN variants (each requires separate compilation)
    for variant in "${DISKANN_VARIANTS[@]}"; do
        # Check if this variant is in the selected algorithms
        local should_run=false
        for algo in "${ALL_ALGORITHMS[@]}"; do
            if [[ "${algo}" == "${variant}" ]]; then
                should_run=true
                break
            fi
        done
        
        if ! $should_run; then
            continue
        fi
        
        log_info "=== Running DiskANN variant: ${variant} ==="
        
        if compile_variant "${variant}"; then
            for dataset in "${DATASETS[@]}"; do
                if run_unified_benchmark "${dataset}" "${variant}"; then
                    passed_tests+=("${dataset^^}-${variant}")
                else
                    failed_tests+=("${dataset^^}-${variant}")
                fi
            done
        else
            log_error "Failed to compile ${variant}"
            for dataset in "${DATASETS[@]}"; do
                failed_tests+=("${dataset^^}-${variant}")
            done
        fi
    done
    
    local total_end=$(date +%s)
    local total_duration=$((total_end - total_start))
    local hours=$((total_duration / 3600))
    local minutes=$(((total_duration % 3600) / 60))
    local seconds=$((total_duration % 60))
    
    print_summary
    
    echo "=============================================="
    echo "FINAL RESULTS"
    echo "=============================================="
    echo "Total runtime: ${hours}h ${minutes}m ${seconds}s"
    echo ""
    echo "Passed tests (${#passed_tests[@]}):"
    for test in "${passed_tests[@]}"; do
        echo -e "  ${GREEN}✓${NC} ${test}"
    done
    echo ""
    echo "Failed tests (${#failed_tests[@]}):"
    for test in "${failed_tests[@]}"; do
        echo -e "  ${RED}✗${NC} ${test}"
    done
    echo "=============================================="
    
    # Generate combined summary from all result files
    if [ ${#passed_tests[@]} -gt 0 ]; then
        echo ""
        echo "=============================================="
        echo "COMBINED RESULTS SUMMARY"
        echo "=============================================="
        
        for result_file in "${OUTPUT_DIR}"/*_${TIMESTAMP}.txt; do
            if [ -f "$result_file" ]; then
                echo ""
                echo "--- $(basename "$result_file") ---"
                # Extract summary section
                grep -A 20 "BENCHMARK SUMMARY" "$result_file" 2>/dev/null | head -25 || true
            fi
        done
    fi
    
    if [ ${#failed_tests[@]} -gt 0 ]; then
        exit 1
    fi
    exit 0
}

main "$@"
