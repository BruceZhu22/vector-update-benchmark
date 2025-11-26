#!/bin/bash
# Test all working algorithms with batch delete (48 threads for Wolverine)
# 测试所有算法的批量删除功能

set -e

DATASET="datasets/sift"
INITIAL_SIZE=1000000
DELETE_SIZE=50000
INSERT_SIZE=50000
NUM_CYCLES=5

echo "=========================================="
echo "Testing All Algorithms with Batch Delete"
echo "=========================================="
echo "Configuration:"
echo "  - Initial size: $INITIAL_SIZE"
echo "  - Delete/Insert size: $DELETE_SIZE"
echo "  - Cycles: $NUM_CYCLES"
echo ""

# Test Wolverine (48 threads)
echo "=========================================="
echo "1. Testing Wolverine (48 threads)"
echo "=========================================="
./build/tools/sift1m_dynamic_benchmark \
    --dataset $DATASET \
    --algorithm wolverine \
    --initial-size $INITIAL_SIZE \
    --delete-size $DELETE_SIZE \
    --insert-size $INSERT_SIZE \
    --num-cycles $NUM_CYCLES \
    2>&1 | tee results/wolverine_batch_48threads.log

echo ""
echo "=========================================="
echo "2. Testing HNSW"
echo "=========================================="
./build/tools/sift1m_dynamic_benchmark \
    --dataset $DATASET \
    --algorithm hnsw \
    --initial-size $INITIAL_SIZE \
    --delete-size $DELETE_SIZE \
    --insert-size $INSERT_SIZE \
    --num-cycles $NUM_CYCLES \
    2>&1 | tee results/hnsw_batch.log

echo ""
echo "=========================================="
echo "3. Testing CleANN"
echo "=========================================="
./build/tools/sift1m_dynamic_benchmark \
    --dataset $DATASET \
    --algorithm cleann \
    --initial-size $INITIAL_SIZE \
    --delete-size $DELETE_SIZE \
    --insert-size $INSERT_SIZE \
    --num-cycles $NUM_CYCLES \
    2>&1 | tee results/cleann_batch.log

echo ""
echo "=========================================="
echo "All tests completed!"
echo "=========================================="
echo "Results saved in results/ directory"
echo "  - wolverine_batch_48threads.log"
echo "  - hnsw_batch.log"
echo "  - cleann_batch.log"
