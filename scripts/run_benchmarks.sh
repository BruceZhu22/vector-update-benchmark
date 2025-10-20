#!/bin/bash

# Vector Update Benchmark - Run Benchmarks Script
# This script executes benchmarks according to configuration files

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="$PROJECT_ROOT/build"

print_info() { echo -e "${BLUE}[INFO]${NC} $1"; }
print_success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }
print_warning() { echo -e "${YELLOW}[WARNING]${NC} $1"; }
print_error() { echo -e "${RED}[ERROR]${NC} $1"; }

show_usage() {
    cat << EOF
Usage: $0 [OPTIONS] [EXPERIMENTS...]

Options:
    -c, --config DIR       Configuration directory [default: configs]
    -o, --output DIR       Output directory [default: results]  
    -j, --jobs NUM         Max parallel jobs [default: 1]
    --dry-run              Show what would be run without executing
    --continue-on-error    Continue running other experiments if one fails
    --profile              Enable detailed profiling
    -v, --verbose          Verbose output
    -h, --help             Show this help message

Experiment options:
    Specify experiment names from configs/experiments.yaml
    Use 'all' to run all experiments [default]

Examples:
    $0                                    # Run all experiments  
    $0 basic_update_performance          # Run specific experiment
    $0 -j 2 --verbose                   # Run with 2 parallel jobs, verbose
    $0 --dry-run scalability_test        # Show what would be executed
EOF
}

# Default settings
CONFIG_DIR="$PROJECT_ROOT/configs"
OUTPUT_DIR="$PROJECT_ROOT/results"
MAX_JOBS=1
DRY_RUN=false
CONTINUE_ON_ERROR=false
ENABLE_PROFILING=false
VERBOSE=false
EXPERIMENTS_TO_RUN=()

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -c|--config)
            CONFIG_DIR="$2"
            shift 2
            ;;
        -o|--output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -j|--jobs)
            MAX_JOBS="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --continue-on-error)
            CONTINUE_ON_ERROR=true
            shift
            ;;
        --profile)
            ENABLE_PROFILING=true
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
            EXPERIMENTS_TO_RUN+=("$1")
            shift
            ;;
    esac
done

# Default to all experiments if none specified
if [ ${#EXPERIMENTS_TO_RUN[@]} -eq 0 ]; then
    EXPERIMENTS_TO_RUN=("all")
fi

print_info "Vector Update Benchmark Runner"
print_info "============================="
print_info "Project root: $PROJECT_ROOT"
print_info "Config directory: $CONFIG_DIR"
print_info "Output directory: $OUTPUT_DIR" 
print_info "Max parallel jobs: $MAX_JOBS"
print_info "Experiments: ${EXPERIMENTS_TO_RUN[*]}"

# Check if benchmark executable exists
BENCHMARK_EXE="$BUILD_DIR/benchmark/vector_update_benchmark"
if [ ! -f "$BENCHMARK_EXE" ]; then
    print_error "Benchmark executable not found: $BENCHMARK_EXE"
    print_info "Please run './scripts/build_all.sh' first"
    exit 1
fi

# Check if configuration files exist
if [ ! -f "$CONFIG_DIR/experiments.yaml" ]; then
    print_error "Experiments configuration not found: $CONFIG_DIR/experiments.yaml"
    exit 1
fi

# Create output directories
mkdir -p "$OUTPUT_DIR"/{raw_data,plots,analysis,logs}

# Function to get experiment list
get_experiment_list() {
    # Parse YAML to get experiment names (simplified)
    if command -v yq &> /dev/null; then
        yq e '.experiments[].name' "$CONFIG_DIR/experiments.yaml"
    elif python3 -c "import yaml" &> /dev/null; then
        python3 -c "
import yaml
with open('$CONFIG_DIR/experiments.yaml') as f:
    config = yaml.safe_load(f)
    for exp in config['experiments']:
        print(exp['name'])
"
    else
        # Fallback: grep for experiment names
        grep -E '^\s*-\s*name:\s*' "$CONFIG_DIR/experiments.yaml" | \
        sed -E 's/^\s*-\s*name:\s*["\'"'"']?([^"'"'"']+)["\'"'"']?.*$/\1/'
    fi
}

# Function to run single experiment
run_experiment() {
    local experiment_name="$1"
    local log_file="$OUTPUT_DIR/logs/${experiment_name}_$(date +%Y%m%d_%H%M%S).log"
    
    print_info "Running experiment: $experiment_name"
    
    local cmd=(
        "$BENCHMARK_EXE"
        "--config" "$CONFIG_DIR"
        "--experiment" "$experiment_name"
        "--output" "$OUTPUT_DIR"
    )
    
    if [ "$VERBOSE" = true ]; then
        cmd+=("--verbose")
    fi
    
    if [ "$ENABLE_PROFILING" = true ]; then
        cmd+=("--profile")
    fi
    
    if [ "$DRY_RUN" = true ]; then
        print_info "Would execute: ${cmd[*]}"
        return 0
    fi
    
    print_info "Command: ${cmd[*]}"
    print_info "Log file: $log_file"
    
    # Run the experiment
    local start_time=$(date +%s)
    if "${cmd[@]}" 2>&1 | tee "$log_file"; then
        local end_time=$(date +%s)
        local duration=$((end_time - start_time))
        print_success "Experiment '$experiment_name' completed in ${duration}s"
        return 0
    else
        local end_time=$(date +%s) 
        local duration=$((end_time - start_time))
        print_error "Experiment '$experiment_name' failed after ${duration}s"
        return 1
    fi
}

# Function to run experiments with job control
run_experiments_parallel() {
    local experiments=("$@")
    local job_count=0
    local failed_experiments=()
    
    for experiment in "${experiments[@]}"; do
        # Wait if we've reached max jobs
        while [ "$job_count" -ge "$MAX_JOBS" ]; do
            wait -n  # Wait for any job to finish
            job_count=$((job_count - 1))
        done
        
        # Start experiment in background
        (
            if run_experiment "$experiment"; then
                exit 0
            else
                exit 1
            fi
        ) &
        
        job_count=$((job_count + 1))
        
        # Store job info for error handling
        local job_pid=$!
        echo "$experiment $job_pid" >> "$OUTPUT_DIR/logs/running_jobs.txt"
    done
    
    # Wait for all remaining jobs
    while [ "$job_count" -gt 0 ]; do
        if wait -n; then
            print_info "A job completed successfully"
        else
            local failed_pid=$?
            # Find which experiment failed (simplified)
            if [ "$CONTINUE_ON_ERROR" = false ]; then
                print_error "An experiment failed. Stopping..."
                # Kill remaining jobs
                jobs -p | xargs -r kill 2>/dev/null || true
                exit 1
            else
                print_warning "An experiment failed, but continuing with others..."
            fi
        fi
        job_count=$((job_count - 1))
    done
    
    # Clean up job tracking
    rm -f "$OUTPUT_DIR/logs/running_jobs.txt"
}

# Function to validate system resources
check_system_resources() {
    print_info "Checking system resources..."
    
    # Check available memory
    local available_mem_gb
    if command -v free &> /dev/null; then
        available_mem_gb=$(free -g | awk '/^Mem:/{print $7}')
        print_info "Available memory: ${available_mem_gb}GB"
        
        if [ "$available_mem_gb" -lt 4 ]; then
            print_warning "Low available memory: ${available_mem_gb}GB"
            print_warning "Some experiments may fail or perform poorly"
        fi
    fi
    
    # Check available disk space
    local available_disk_gb
    available_disk_gb=$(df -BG "$OUTPUT_DIR" | tail -1 | awk '{print $4}' | sed 's/G//')
    print_info "Available disk space: ${available_disk_gb}GB"
    
    if [ "$available_disk_gb" -lt 10 ]; then
        print_warning "Low available disk space: ${available_disk_gb}GB"
        print_warning "Results may not be saved properly"
    fi
    
    # Check CPU cores
    local cpu_cores=$(nproc)
    print_info "Available CPU cores: $cpu_cores"
    
    if [ "$MAX_JOBS" -gt "$cpu_cores" ]; then
        print_warning "Max jobs ($MAX_JOBS) exceeds CPU cores ($cpu_cores)"
    fi
}

# Function to show pre-run summary
show_pre_run_summary() {
    print_info ""
    print_info "Pre-run Summary"
    print_info "==============="
    
    # List available algorithms
    print_info "Available algorithms:"
    if [ -f "$CONFIG_DIR/algorithms.yaml" ]; then
        get_algorithm_list | while read -r algo; do
            print_info "  - $algo"
        done
    fi
    
    # List available datasets  
    print_info "Available datasets:"
    find "$PROJECT_ROOT/datasets" -name "*.fvecs" -o -name "*.bvecs" -o -name "*.bin" | while read -r file; do
        if [ -f "$file" ]; then
            local basename=$(basename "$file")
            local size=$(stat -f%z "$file" 2>/dev/null || stat -c%s "$file")
            print_info "  - $basename ($(numfmt --to=iec "$size"))"
        fi
    done
    
    print_info ""
}

# Function to get algorithm list (simplified)
get_algorithm_list() {
    if [ -f "$CONFIG_DIR/algorithms.yaml" ]; then
        grep -E '^\s*-\s*name:\s*' "$CONFIG_DIR/algorithms.yaml" | \
        sed -E 's/^\s*-\s*name:\s*["\'"'"']?([^"'"'"']+)["\'"'"']?.*$/\1/'
    fi
}

# Main execution
main() {
    cd "$PROJECT_ROOT"
    
    # System checks
    check_system_resources
    show_pre_run_summary
    
    # Get list of experiments to run
    local experiments_to_execute=()
    
    for requested_exp in "${EXPERIMENTS_TO_RUN[@]}"; do
        if [ "$requested_exp" = "all" ]; then
            # Add all available experiments
            while IFS= read -r exp_name; do
                experiments_to_execute+=("$exp_name")
            done < <(get_experiment_list)
        else
            # Add specific experiment
            experiments_to_execute+=("$requested_exp")
        fi
    done
    
    # Remove duplicates
    local unique_experiments=($(printf '%s\n' "${experiments_to_execute[@]}" | sort -u))
    
    print_info ""
    print_info "Experiments to run:"
    for exp in "${unique_experiments[@]}"; do
        print_info "  - $exp"
    done
    
    if [ "$DRY_RUN" = false ]; then
        print_info ""
        read -p "Press Enter to continue or Ctrl+C to abort..."
    fi
    
    # Record start time
    local overall_start_time=$(date +%s)
    echo "Benchmark run started at $(date)" > "$OUTPUT_DIR/logs/benchmark_run.log"
    
    # Run experiments
    if [ "$MAX_JOBS" -eq 1 ]; then
        # Sequential execution
        for experiment in "${unique_experiments[@]}"; do
            if ! run_experiment "$experiment"; then
                if [ "$CONTINUE_ON_ERROR" = false ]; then
                    print_error "Stopping due to failed experiment: $experiment"
                    exit 1
                fi
            fi
        done
    else
        # Parallel execution
        run_experiments_parallel "${unique_experiments[@]}"
    fi
    
    # Calculate total time
    local overall_end_time=$(date +%s)
    local total_duration=$((overall_end_time - overall_start_time))
    
    print_success "All experiments completed!"
    print_info "Total execution time: ${total_duration}s"
    
    # Generate summary report
    print_info "Generating summary report..."
    if [ -f "$BUILD_DIR/tools/generate_report" ]; then
        "$BUILD_DIR/tools/generate_report" --input "$OUTPUT_DIR" --output "$OUTPUT_DIR/analysis"
    fi
    
    print_info ""
    print_info "Results saved to: $OUTPUT_DIR"
    print_info "Next step: Check results with ./scripts/analyze_results.py"
    
    echo "Benchmark run completed at $(date)" >> "$OUTPUT_DIR/logs/benchmark_run.log"
}

# Run main function
main