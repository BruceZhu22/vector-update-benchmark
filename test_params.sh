#!/bin/bash

# Test multiple R/L parameter combinations for CleANN/DiskANN in I2I benchmark
# to find the configuration that gives ~92% recall

cd /workspace/vector-update-benchmark

# Build first
cd build && ninja tools/laion_benchmark 2>&1 | tail -3

echo "============================================"
echo "Testing CleANN/DiskANN parameters for I2I"
echo "Target: ~92% recall to match other algorithms"
echo "============================================"

# Test configurations (R, L) - focusing on higher R values for 92% recall
configs=(
    "10 25"
    "10 30"
    "11 30"
    "12 30"
    "12 35"
    "13 35"
    "14 35"
    "14 40"
    "15 40"
)

echo ""
echo "R   L   Initial_Recall  Final_Recall  QPS"
echo "-------------------------------------------"

for config in "${configs[@]}"; do
    R=$(echo $config | cut -d' ' -f1)
    L=$(echo $config | cut -d' ' -f2)
    
    # Update laion_benchmark.cpp with new params
    sed -i "s/build_params\[\"max_degree\"\] = \"[0-9]*\";/build_params[\"max_degree\"] = \"$R\";/" \
        ../tools/laion_benchmark.cpp
    sed -i "s/build_params\[\"L\"\] = \"[0-9]*\";/build_params[\"L\"] = \"$L\";/" \
        ../tools/laion_benchmark.cpp
    sed -i "s/build_params\[\"R\"\] = \"[0-9]*\";/build_params[\"R\"] = \"$R\";/" \
        ../tools/laion_benchmark.cpp
    
    # Rebuild
    ninja tools/laion_benchmark 2>&1 | tail -1
    
    # Run quick test (1 cycle only to speed up)
    ./tools/laion_benchmark --algorithm cleann --scenario I2I \
        --initial-size 100000 --delete-size 10000 --insert-size 10000 \
        --cycles 1 --queries 1000 --k 10 --target-recall 0.92 \
        > /tmp/cleann_test.log 2>&1
    
    # Extract recall values
    init_recall=$(grep "Initial: ef=" /tmp/cleann_test.log | grep -oP "recall=\K[0-9.]+")
    final_recall=$(grep "Recall:" /tmp/cleann_test.log | tail -1 | grep -oP "Recall: \K[0-9.]+")
    qps=$(grep "Recall:" /tmp/cleann_test.log | tail -1 | grep -oP "QPS: \K[0-9]+")
    
    echo "$R   $L   $init_recall         $final_recall        $qps"
done

echo ""
echo "Done!"
