#!/bin/bash

# DiskANN SIFT1M Rolling Update Test
# Initial index: 500k vectors
# Each cycle: delete 50k, insert 50k (100 batches of 500 vectors each)
# Total: 1 complete 500k rolling update cycle

set -e

# Configuration
DATASET_DIR="/workspace/vector-update-benchmark/datasets/sift"
OUTPUT_DIR="/workspace/vector-update-benchmark/results/diskann_sift1m_rolling_update_$(date +%Y%m%d_%H%M%S)"
ALGO="diskann"

# Dataset files
DATA_FILE="${DATASET_DIR}/sift_base.fbin"
QUERY_FILE="${DATASET_DIR}/sift_query.fbin"

# Index parameters (matching CleANN test)
INITIAL_SIZE=500000
ACTIVE_WINDOW=500000
CONSOLIDATE_INTERVAL=5000  # 5K vectors per batch
MAX_POINTS=1000000

# DiskANN parameters  
R=64
L_BUILD=100
L_SEARCH=64
ALPHA=1.2
NUM_THREADS=48  # Match CleANN's 48 threads

# Calculate derived parameters
# Total updates = 100 batches * 5k = 500k vectors
NUM_BATCHES=100

echo "======================================"
echo "DiskANN SIFT1M Rolling Update Test"
echo "======================================"
echo "Dataset: SIFT1M"
echo "Initial index size: ${INITIAL_SIZE} vectors"
echo "Active window: ${ACTIVE_WINDOW} vectors"
echo "Consolidate interval: ${CONSOLIDATE_INTERVAL} vectors per batch"
echo "Total batches: ${NUM_BATCHES}"
echo "Max points: ${MAX_POINTS}"
echo "Threads: ${NUM_THREADS}"
echo "======================================"
echo ""

# Create output directory
mkdir -p "${OUTPUT_DIR}"

# Build directory
BUILD_DIR="/workspace/vector-update-benchmark/build"

if [ ! -f "${BUILD_DIR}/test_diskann_rolling_update" ]; then
    echo "Error: test_diskann_rolling_update not found!"
    echo "Please build the project first with: cd build && cmake .. && make"
    exit 1
fi

# Check if data files exist
if [ ! -f "${DATA_FILE}" ]; then
    echo "Error: Data file not found: ${DATA_FILE}"
    echo "Converting from .fvecs to .fbin..."
    
    if [ -f "${DATASET_DIR}/sift_base.fvecs" ]; then
        ${BUILD_DIR}/apps/utils/fvecs_to_bin float "${DATASET_DIR}/sift_base.fvecs" "${DATA_FILE}"
    else
        echo "Error: sift_base.fvecs not found either!"
        exit 1
    fi
fi

if [ ! -f "${QUERY_FILE}" ]; then
    echo "Error: Query file not found: ${QUERY_FILE}"
    echo "Converting from .fvecs to .fbin..."
    
    if [ -f "${DATASET_DIR}/sift_query.fvecs" ]; then
        ${BUILD_DIR}/apps/utils/fvecs_to_bin float "${DATASET_DIR}/sift_query.fvecs" "${QUERY_FILE}"
    else
        echo "Error: sift_query.fvecs not found either!"
        exit 1
    fi
fi

# Index path
INDEX_PREFIX="${OUTPUT_DIR}/diskann_index"

echo "Running DiskANN rolling update test..."
echo "Command:"
echo "${BUILD_DIR}/test_diskann_rolling_update \\"
echo "  --data_type float \\"
echo "  --dist_fn l2 \\"
echo "  --data_file ${DATA_FILE} \\"
echo "  --index_path_prefix ${INDEX_PREFIX} \\"
echo "  -R ${R} \\"
echo "  -L ${L_BUILD} \\"
echo "  --alpha ${ALPHA} \\"
echo "  --insert_threads ${NUM_THREADS} \\"
echo "  --consolidate_threads ${NUM_THREADS} \\"
echo "  --max_points_to_insert ${MAX_POINTS} \\"
echo "  --active_window ${ACTIVE_WINDOW} \\"
echo "  --consolidate_interval ${CONSOLIDATE_INTERVAL} \\"
echo "  --start_point_norm 508"
echo ""

# Run the test
${BUILD_DIR}/test_diskann_rolling_update \
  --data_type float \
  --dist_fn l2 \
  --data_file "${DATA_FILE}" \
  --index_path_prefix "${INDEX_PREFIX}" \
  -R ${R} \
  -L ${L_BUILD} \
  --alpha ${ALPHA} \
  --insert_threads ${NUM_THREADS} \
  --consolidate_threads ${NUM_THREADS} \
  --max_points_to_insert ${MAX_POINTS} \
  --active_window ${ACTIVE_WINDOW} \
  --consolidate_interval ${CONSOLIDATE_INTERVAL} \
  --start_point_norm 508 \
  2>&1 | tee "${OUTPUT_DIR}/diskann_rolling_update.log"

echo ""
echo "======================================"
echo "Test completed!"
echo "Results saved to: ${OUTPUT_DIR}"
echo "Log file: ${OUTPUT_DIR}/diskann_rolling_update.log"
echo "======================================"
