#!/bin/bash
# GIST Dynamic Benchmark - Run all algorithms sequentially

cd /workspace/vector-update-benchmark

LOG_DIR="results"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "============================================"
echo "GIST Dynamic Benchmark - Full Test Suite"
echo "Start time: $(date)"
echo "============================================"

# Common parameters
INITIAL_SIZE=100000
DELETE_SIZE=10000
INSERT_SIZE=10000
NUM_CYCLES=5
NUM_QUERIES=1000

# Test each algorithm individually to avoid crashes
for algo in mnru hnsw wolverine diskann cleann; do
    echo ""
    echo "=========================================="
    echo "Testing: $algo"
    echo "Time: $(date)"
    echo "=========================================="
    
    ./build/tools/gist_dynamic_benchmark \
        --algorithm $algo \
        --initial-size $INITIAL_SIZE \
        --delete-size $DELETE_SIZE \
        --insert-size $INSERT_SIZE \
        --num-cycles $NUM_CYCLES \
        --num-queries $NUM_QUERIES \
        2>&1 | tee "${LOG_DIR}/gist_${algo}_${TIMESTAMP}.log"
    
    echo ""
    echo "Completed: $algo"
    echo "=========================================="
done

echo ""
echo "============================================"
echo "All GIST tests completed!"
echo "End time: $(date)"
echo "============================================"
