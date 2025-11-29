#!/bin/bash
# OOD Full Dynamic Benchmark Test
# This script runs comprehensive OOD tests and logs all output

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="results/ood_benchmark_logs"
LOG_FILE="${LOG_DIR}/ood_full_test_${TIMESTAMP}.log"

echo "=========================================" | tee -a "$LOG_FILE"
echo "OOD Full Dynamic Benchmark Test" | tee -a "$LOG_FILE"
echo "Started at: $(date)" | tee -a "$LOG_FILE"
echo "=========================================" | tee -a "$LOG_FILE"

# Test 1: Small scale test (10K vectors, quick validation)
echo "" | tee -a "$LOG_FILE"
echo "=== Test 1: Small Scale (10K vectors) ===" | tee -a "$LOG_FILE"
./build/tools/ood_dynamic_benchmark \
    --algorithm all \
    --initial-size 10000 \
    --delete-size 1000 \
    --insert-size 1000 \
    --num-cycles 5 \
    --num-queries 200 \
    2>&1 | tee -a "$LOG_FILE"

# Test 2: Medium scale test (50K vectors)
echo "" | tee -a "$LOG_FILE"
echo "=== Test 2: Medium Scale (50K vectors) ===" | tee -a "$LOG_FILE"
./build/tools/ood_dynamic_benchmark \
    --algorithm all \
    --initial-size 50000 \
    --delete-size 5000 \
    --insert-size 5000 \
    --num-cycles 5 \
    --num-queries 500 \
    2>&1 | tee -a "$LOG_FILE"

# Test 3: Large scale test (100K vectors)
echo "" | tee -a "$LOG_FILE"
echo "=== Test 3: Large Scale (100K vectors) ===" | tee -a "$LOG_FILE"
./build/tools/ood_dynamic_benchmark \
    --algorithm all \
    --initial-size 100000 \
    --delete-size 10000 \
    --insert-size 10000 \
    --num-cycles 5 \
    --num-queries 1000 \
    2>&1 | tee -a "$LOG_FILE"

# Test 4: Static OOD benchmark for comparison
echo "" | tee -a "$LOG_FILE"
echo "=== Test 4: Static OOD Benchmark (100K) ===" | tee -a "$LOG_FILE"
./build/tools/ood_benchmark \
    --algorithm all \
    --max-base 100000 \
    --max-queries 1000 \
    2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "=========================================" | tee -a "$LOG_FILE"
echo "All tests completed at: $(date)" | tee -a "$LOG_FILE"
echo "Log file: $LOG_FILE" | tee -a "$LOG_FILE"
echo "=========================================" | tee -a "$LOG_FILE"
