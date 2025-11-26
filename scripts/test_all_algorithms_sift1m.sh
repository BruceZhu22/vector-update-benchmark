#!/bin/bash
# Test all 5 algorithms on SIFT 1M dataset with dynamic operations

set -e

WORKSPACE="/workspace/vector-update-benchmark"
EXECUTABLE="$WORKSPACE/build/tools/sift1m_dynamic_benchmark"
DATASET_DIR="$WORKSPACE/datasets/sift"
RESULTS_DIR="$WORKSPACE/results/all_algorithms_$(date +%Y%m%d_%H%M%S)"

echo "=========================================="
echo "Testing All Algorithms on SIFT 1M Dataset"
echo "=========================================="
echo ""

# Check if executable exists
if [ ! -f "$EXECUTABLE" ]; then
    echo "❌ Executable not found: $EXECUTABLE"
    echo "Building the project..."
    cd "$WORKSPACE/build"
    cmake .. -DCMAKE_BUILD_TYPE=Release
    make sift1m_dynamic_benchmark -j$(nproc)
fi

# Check if dataset exists
if [ ! -f "$DATASET_DIR/sift_base.fvecs" ]; then
    echo "❌ SIFT dataset not found in $DATASET_DIR"
    exit 1
fi

# Create results directory
mkdir -p "$RESULTS_DIR"

# Algorithm list (all 5 adapters)
ALGORITHMS=("cleann" "diskann" "hnsw" "mnru" "wolverine")

echo "📊 Algorithms to test: ${ALGORITHMS[@]}"
echo "📁 Results directory: $RESULTS_DIR"
echo ""

# Test each algorithm
for algo in "${ALGORITHMS[@]}"; do
    echo "=========================================="
    echo "🚀 Testing: $algo"
    echo "=========================================="
    echo ""
    
    LOG_FILE="$RESULTS_DIR/${algo}_test.log"
    
    # Run test in background with nohup
    echo "Starting test for $algo..."
    nohup "$EXECUTABLE" --algorithm "$algo" \
        --dataset-path "$DATASET_DIR" \
        --initial-size 1000000 \
        --delete-size 50000 \
        --insert-size 50000 \
        --k 100 \
        --num-queries 1000 \
        > "$LOG_FILE" 2>&1 &
    
    PID=$!
    echo "✓ Started $algo test (PID: $PID)"
    echo "  Log: $LOG_FILE"
    echo ""
    
    # Wait for this algorithm to complete before starting next
    echo "⏳ Waiting for $algo to complete..."
    wait $PID
    
    EXIT_CODE=$?
    if [ $EXIT_CODE -eq 0 ]; then
        echo "✅ $algo completed successfully"
        
        # Extract key metrics
        echo ""
        echo "--- Summary for $algo ---"
        grep -E "Build time|Delete time|Insert time|Recall@100|Search latency|Memory usage" "$LOG_FILE" || true
        echo ""
    else
        echo "❌ $algo failed with exit code $EXIT_CODE"
        echo "Check log: $LOG_FILE"
        echo ""
    fi
    
    echo "=========================================="
    echo ""
    sleep 2
done

echo ""
echo "=========================================="
echo "✅ All Tests Completed!"
echo "=========================================="
echo ""
echo "Results saved in: $RESULTS_DIR"
echo ""
echo "Generating comparison report..."

# Generate comparison report
REPORT="$RESULTS_DIR/comparison_report.txt"
cat > "$REPORT" << 'EOF'
========================================
SIFT 1M Dynamic Benchmark - All Algorithms
========================================

Test Configuration:
- Dataset: SIFT 1M (1,000,000 vectors, 128D)
- Initial vectors: 1,000,000
- Delete operations: 50,000 vectors
- Insert operations: 50,000 vectors
- Search queries: 1,000
- k (neighbors): 100

========================================
Results Summary
========================================

EOF

for algo in "${ALGORITHMS[@]}"; do
    LOG_FILE="$RESULTS_DIR/${algo}_test.log"
    
    if [ -f "$LOG_FILE" ]; then
        echo "" >> "$REPORT"
        echo "--- $algo ---" >> "$REPORT"
        
        # Extract metrics
        grep -E "Algorithm:|Build time:|Delete.*time:|Insert.*time:|Consolidation:|Recall@100:|Search latency:|Memory usage:|Throughput:" "$LOG_FILE" >> "$REPORT" 2>/dev/null || echo "  (metrics not found)" >> "$REPORT"
        echo "" >> "$REPORT"
    fi
done

echo "" >> "$REPORT"
echo "========================================" >> "$REPORT"
echo "Detailed logs available in:" >> "$REPORT"
echo "$RESULTS_DIR" >> "$REPORT"
echo "========================================" >> "$REPORT"

# Display the report
cat "$REPORT"

echo ""
echo "📊 Comparison report saved to: $REPORT"
echo ""
echo "Individual logs:"
for algo in "${ALGORITHMS[@]}"; do
    echo "  - $algo: $RESULTS_DIR/${algo}_test.log"
done
echo ""
