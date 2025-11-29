#!/bin/bash
# DiskANN Native Streaming Scenario Test
# Following the README example

set -e

DISKANN_DIR="algorithms/diskann/build/apps"
DATA_DIR="datasets/sift"
RESULT_DIR="results/diskann_native_test"

# Parameters following README
type='float'
data="${DATA_DIR}/sift_learn.fbin"
query="${DATA_DIR}/sift_query.fbin"
index_prefix="${RESULT_DIR}/idx_learn_str"

# Streaming scenario parameters
ins_thr=8
cons_thr=8
inserts=100000
active=20000
cons_int=10000

index="${index_prefix}.after-streaming-act${active}-cons${cons_int}-max${inserts}"
gt="${RESULT_DIR}/gt100_learn-act${active}-cons${cons_int}-max${inserts}"
result="${RESULT_DIR}/search_result"

echo "=========================================="
echo "DiskANN Native Streaming Scenario Test"
echo "=========================================="
echo "Parameters:"
echo "  Data: $data"
echo "  Max points: $inserts"
echo "  Active window: $active"
echo "  Consolidate interval: $cons_int"
echo "  Insert threads: $ins_thr"
echo "  Consolidate threads: $cons_thr"
echo "=========================================="

# Step 1: Build streaming index
echo ""
echo "Step 1: Building streaming index..."
${DISKANN_DIR}/test_streaming_scenario \
    --data_type ${type} \
    --dist_fn l2 \
    --data_path ${data} \
    --index_path_prefix ${index_prefix} \
    -R 64 \
    -L 100 \
    --alpha 1.2 \
    --insert_threads ${ins_thr} \
    --consolidate_threads ${cons_thr} \
    --max_points_to_insert ${inserts} \
    --active_window ${active} \
    --consolidate_interval ${cons_int} \
    --start_point_norm 500

echo ""
echo "Step 1 completed. Index files:"
ls -la ${index}* 2>/dev/null || echo "Index files not found at expected location"
ls -la ${index_prefix}* 2>/dev/null || echo "Checking prefix..."

# Step 2: Compute ground truth
echo ""
echo "Step 2: Computing ground truth..."
${DISKANN_DIR}/utils/compute_groundtruth \
    --data_type ${type} \
    --dist_fn l2 \
    --base_file ${index}.data \
    --query_file ${query} \
    --K 100 \
    --gt_file ${gt} \
    --tags_file ${index}.tags

# Step 3: Search the index
echo ""
echo "Step 3: Searching the index..."
${DISKANN_DIR}/search_memory_index \
    --data_type ${type} \
    --dist_fn l2 \
    --index_path_prefix ${index} \
    --result_path ${result} \
    --query_file ${query} \
    --gt_file ${gt} \
    -K 10 \
    -L 20 40 60 80 100 150 200 \
    -T 8 \
    --dynamic true \
    --tags 1

echo ""
echo "=========================================="
echo "Test completed!"
echo "=========================================="
