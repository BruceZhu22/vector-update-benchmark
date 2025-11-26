#!/bin/bash

# Vector Update Benchmark - Unified Benchmark Runner
# Runs update performance tests across all algorithms with consistent parameters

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

# Default configuration
DATASET="sift1m"
DATA_PATH=""
NUM_UPDATES=10000
UPDATE_BATCH_SIZE=100
NUM_QUERIES=1000
TOPK=10
OUTPUT_DIR="$PROJECT_ROOT/results/unified_benchmark_$(date +%Y%m%d_%H%M%S)"

# Algorithm selection
RUN_DISKANN=true
RUN_MNRU=true
RUN_WOLVERINE=true
RUN_PIPEANN=true

show_usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Run unified update performance benchmarks across all algorithms.

Options:
    -d, --dataset NAME     Dataset name (sift1m, sift10m, etc) [default: sift1m]
    --data-path PATH       Override dataset path
    --num-updates N        Number of update operations [default: 10000]
    --batch-size N         Update batch size [default: 100]
    --num-queries N        Number of queries [default: 1000]
    -k, --topk N           Top-K neighbors [default: 10]
    -o, --output DIR       Output directory [default: auto-generated]
    
    --only ALGO            Run only specified algorithm
    --skip ALGO            Skip specified algorithm
                          ALGO can be: diskann, mnru, wolverine, pipeann
    
    -h, --help            Show this help message

Examples:
    $0                                # Run all with defaults
    $0 --dataset sift10m --only pipeann  # Test PipeANN on SIFT10M
    $0 --num-updates 50000 --batch-size 500  # Large batch updates
EOF
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -d|--dataset)
            DATASET="$2"
            shift 2
            ;;
        --data-path)
            DATA_PATH="$2"
            shift 2
            ;;
        --num-updates)
            NUM_UPDATES="$2"
            shift 2
            ;;
        --batch-size)
            UPDATE_BATCH_SIZE="$2"
            shift 2
            ;;
        --num-queries)
            NUM_QUERIES="$2"
            shift 2
            ;;
        -k|--topk)
            TOPK="$2"
            shift 2
            ;;
        -o|--output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --only)
            case "$2" in
                diskann) RUN_DISKANN=true; RUN_MNRU=false; RUN_WOLVERINE=false; RUN_PIPEANN=false ;;
                mnru) RUN_DISKANN=false; RUN_MNRU=true; RUN_WOLVERINE=false; RUN_PIPEANN=false ;;
                wolverine) RUN_DISKANN=false; RUN_MNRU=false; RUN_WOLVERINE=true; RUN_PIPEANN=false ;;
                pipeann) RUN_DISKANN=false; RUN_MNRU=false; RUN_WOLVERINE=false; RUN_PIPEANN=true ;;
                *) print_error "Unknown algorithm: $2"; exit 1 ;;
            esac
            shift 2
            ;;
        --skip)
            case "$2" in
                diskann) RUN_DISKANN=false ;;
                mnru) RUN_MNRU=false ;;
                wolverine) RUN_WOLVERINE=false ;;
                pipeann) RUN_PIPEANN=false ;;
                *) print_error "Unknown algorithm: $2"; exit 1 ;;
            esac
            shift 2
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

# Create output directory
mkdir -p "$OUTPUT_DIR"

print_info "====================================="
print_info "Unified Vector Update Benchmark"
print_info "====================================="
print_info "Dataset: $DATASET"
print_info "Number of updates: $NUM_UPDATES"
print_info "Update batch size: $UPDATE_BATCH_SIZE"
print_info "Number of queries: $NUM_QUERIES"
print_info "Top-K: $TOPK"
print_info "Output directory: $OUTPUT_DIR"
print_info ""

# Determine dataset path if not specified
if [ -z "$DATA_PATH" ]; then
    # Try to find dataset in common locations
    POSSIBLE_PATHS=(
        "$PROJECT_ROOT/datasets/$DATASET"
        "$PROJECT_ROOT/../datasets/$DATASET"
        "/mnt/nvme/data/$DATASET"
    )
    
    for path in "${POSSIBLE_PATHS[@]}"; do
        if [ -d "$path" ] || [ -f "$path"/*.bin ] || [ -f "$path"/*.fvecs ]; then
            DATA_PATH="$path"
            break
        fi
    done
    
    if [ -z "$DATA_PATH" ]; then
        print_error "Could not find dataset: $DATASET"
        print_info "Please specify --data-path explicitly"
        exit 1
    fi
fi

print_info "Using dataset path: $DATA_PATH"

# Result collection
RESULTS_CSV="$OUTPUT_DIR/benchmark_results.csv"
echo "Algorithm,UpdateLatency(ms),UpdateThroughput(ops/s),SearchLatency(ms),SearchRecall,MemoryUsage(MB),IndexSize(MB)" > "$RESULTS_CSV"

# Function to run benchmark for an algorithm
run_benchmark() {
    local algo_name=$1
    local test_script=$2
    
    print_info ""
    print_info "======================================"
    print_info "Running: $algo_name"
    print_info "======================================"
    
    local start_time=$(date +%s)
    local log_file="$OUTPUT_DIR/${algo_name}_benchmark.log"
    
    # Execute algorithm-specific test script
    if eval "$test_script" > "$log_file" 2>&1; then
        local end_time=$(date +%s)
        local duration=$((end_time - start_time))
        print_success "$algo_name completed in ${duration}s"
        
        # Parse results and add to CSV
        # This is a placeholder - actual parsing depends on each algorithm's output format
        parse_results "$algo_name" "$log_file"
    else
        print_error "$algo_name benchmark failed"
        echo "$algo_name,ERROR,ERROR,ERROR,ERROR,ERROR,ERROR" >> "$RESULTS_CSV"
    fi
}

# Function to parse results (to be customized for each algorithm)
parse_results() {
    local algo=$1
    local logfile=$2
    
    # Placeholder - actual parsing logic needs to be implemented
    # based on each algorithm's output format
    print_warning "Result parsing for $algo not yet implemented"
    echo "$algo,TBD,TBD,TBD,TBD,TBD,TBD" >> "$RESULTS_CSV"
}

# Run benchmarks for each algorithm
if [ "$RUN_DISKANN" = true ]; then
    run_benchmark "DiskANN" "echo 'DiskANN benchmark - to be implemented'"
fi

if [ "$RUN_MNRU" = true ]; then
    run_benchmark "MN-RU" "echo 'MN-RU benchmark - to be implemented'"
fi

if [ "$RUN_WOLVERINE" = true ]; then
    run_benchmark "Wolverine" "echo 'Wolverine benchmark - to be implemented'"
fi

if [ "$RUN_PIPEANN" = true ]; then
    # PipeANN example benchmark
    PIPEANN_DIR="$PROJECT_ROOT/algorithms/PipeANN"
    if [ -d "$PIPEANN_DIR" ] && [ -f "$PIPEANN_DIR/build/tests/test_insert_search" ]; then
        run_benchmark "PipeANN" "$PIPEANN_DIR/build/tests/test_insert_search uint8 $DATA_PATH/base.bin 128 $UPDATE_BATCH_SIZE $((NUM_UPDATES / UPDATE_BATCH_SIZE)) 10 32 2 $OUTPUT_DIR/pipeann_index $DATA_PATH/query.bin $DATA_PATH/gt 0 $TOPK 4 4 0 20 30 40"
    else
        print_warning "PipeANN not built or test binary not found"
    fi
fi

# Generate summary report
print_info ""
print_info "======================================"
print_info "Generating Summary Report"
print_info "======================================"

cat > "$OUTPUT_DIR/README.md" << EOF
# Vector Update Benchmark Results

Generated: $(date)

## Configuration

- Dataset: $DATASET
- Data Path: $DATA_PATH
- Number of Updates: $NUM_UPDATES
- Update Batch Size: $UPDATE_BATCH_SIZE
- Number of Queries: $NUM_QUERIES
- Top-K: $TOPK

## Results

See \`benchmark_results.csv\` for detailed results.

## Algorithms Tested

$([ "$RUN_DISKANN" = true ] && echo "- DiskANN")
$([ "$RUN_MNRU" = true ] && echo "- MN-RU")
$([ "$RUN_WOLVERINE" = true ] && echo "- Wolverine")
$([ "$RUN_PIPEANN" = true ] && echo "- PipeANN")

## Individual Logs

Each algorithm has its own log file in this directory.
EOF

print_info "Results saved to: $OUTPUT_DIR"
print_info "Summary: $OUTPUT_DIR/README.md"
print_info "CSV data: $RESULTS_CSV"

print_success "Benchmark completed!"

print_info ""
print_info "======================================"
print_info "Next Steps:"
print_info "======================================"
print_info "1. Review results: cat $RESULTS_CSV"
print_info "2. Generate plots: python3 scripts/plot_results.py $OUTPUT_DIR"
print_info "3. Compare algorithms: python3 scripts/compare_algorithms.py $OUTPUT_DIR"