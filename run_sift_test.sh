#!/bin/bash

echo "🚀 Starting SIFT 1M Insert/Delete Performance Test"
echo "📊 Configuration: 10K inserts + 10K deletes, repeated 10 times"
echo "🔬 Algorithms: MN-RU vs Wolverine"
echo ""

# Record start time
start_time=$(date)
echo "⏰ Start time: $start_time"
echo ""

# Run the benchmark
cd /workspace/vector-update-benchmark
./build/benchmark/vector_update_benchmark --experiment sift1m_insert_delete_performance > results/sift1m_test_results.log 2>&1 &

# Get the process ID
PID=$!
echo "🔄 Running benchmark (PID: $PID)..."

# Monitor progress
while kill -0 $PID 2>/dev/null; do
    echo "⏳ Still running... ($(date))"
    sleep 30
done

# Wait for completion
wait $PID
EXIT_CODE=$?

# Record end time
end_time=$(date)
echo ""
echo "✅ Benchmark completed!"
echo "⏰ End time: $end_time"
echo "🔢 Exit code: $EXIT_CODE"
echo ""
echo "📁 Results saved to: results/sift1m_test_results.log"
echo ""
echo "📊 Quick Results Summary:"
echo "========================"
tail -20 results/sift1m_test_results.log