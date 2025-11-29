#!/bin/bash
# DiskANN Static Index Test
# Build static index and measure recall

set -e

DISKANN_DIR="algorithms/diskann/build/apps"
DATA_DIR="datasets/sift"
RESULT_DIR="results/diskann_native_test"

mkdir -p ${RESULT_DIR}

# Parameters
type='float'
data="${DATA_DIR}/sift_base.fbin"
query="${DATA_DIR}/sift_query.fbin"
gt="${DATA_DIR}/sift_groundtruth_k100.bin"
index_prefix="${RESULT_DIR}/sift_static_index"
result="${RESULT_DIR}/search_result"

echo "=========================================="
echo "DiskANN Static Index Test"
echo "=========================================="
echo "Data: $data"
echo "Query: $query"
echo "=========================================="

# Step 1: Build static index
echo ""
echo "Step 1: Building static memory index..."
${DISKANN_DIR}/build_memory_index \
    --data_type ${type} \
    --dist_fn l2 \
    --data_path ${data} \
    --index_path_prefix ${index_prefix} \
    -R 64 \
    -L 100 \
    --alpha 1.2 \
    -T 8

echo ""
echo "Step 1 completed. Index files:"
ls -la ${index_prefix}*

# Step 2: Search the index with different L values
echo ""
echo "Step 2: Searching the index..."
${DISKANN_DIR}/search_memory_index \
    --data_type ${type} \
    --dist_fn l2 \
    --index_path_prefix ${index_prefix} \
    --result_path ${result} \
    --query_file ${query} \
    --gt_file ${gt} \
    -K 10 \
    -L 10 20 40 60 80 100 150 200 \
    -T 8

echo ""
echo "=========================================="
echo "Static Test completed!"
echo "=========================================="
