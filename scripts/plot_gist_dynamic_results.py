#!/usr/bin/env python3
"""
GIST Dataset Dynamic Update Performance Visualization
Visualizes benchmark results for high-dimensional (960D) GIST dataset
"""

import matplotlib.pyplot as plt
import numpy as np

# GIST Benchmark Results (960D, L2 distance, 100K initial, 5 cycles)
# All 5 algorithms completed successfully

algorithms = ['MN-RU', 'Wolverine', 'HNSW', 'DiskANN', 'CleANN']

# Build time (seconds)
build_time = {
    'MN-RU': 115.23,
    'Wolverine': 114.17,
    'HNSW': 113.69,
    'DiskANN': 195.46,
    'CleANN': 186.45
}

# Per-cycle data
# MN-RU cycles
mnru_cycles = {
    'delete_ms': [14.0, 18.0, 18.0, 36.0, 18.0],
    'insert_ms': [17338.0, 18463.0, 19687.0, 21466.0, 23048.0],
    'search_ms': [601.0, 659.0, 584.0, 628.0, 668.0],
    'recall': [0.880, 0.889, 0.892, 0.900, 0.906],
    'memory_mb': [378.4, 378.4, 378.4, 378.4, 378.4]
}

# Wolverine cycles (now working with markDelete for high-dim)
wolverine_cycles = {
    'delete_ms': [17.0, 18.0, 18.0, 18.0, 18.0],
    'insert_ms': [17317.0, 18216.0, 31026.0, 22640.0, 24361.0],
    'search_ms': [513.0, 662.0, 653.0, 664.0, 700.0],
    'recall': [0.880, 0.889, 0.892, 0.900, 0.906],
    'memory_mb': [366.2, 366.2, 366.2, 366.2, 366.2]
}

# HNSW cycles
hnsw_cycles = {
    'delete_ms': [5.0, 3.0, 3.0, 4.0, 5.0],
    'insert_ms': [17546.0, 18953.0, 20154.0, 21834.0, 24593.0],
    'search_ms': [637.0, 642.0, 636.0, 615.0, 647.0],
    'recall': [0.878, 0.891, 0.894, 0.901, 0.903],
    'memory_mb': [431.2, 470.5, 509.3, 548.6, 588.3]
}

# DiskANN cycles
diskann_cycles = {
    'delete_ms': [115.0, 119.0, 122.0, 125.0, 120.0],
    'insert_ms': [79235.0, 79846.0, 80123.0, 81056.0, 81023.0],
    'search_ms': [796.0, 805.0, 803.0, 795.0, 812.0],
    'recall': [0.987, 0.988, 0.988, 0.988, 0.989],
    'memory_mb': [484.4, 484.4, 484.4, 484.4, 484.4]
}

# CleANN cycles
cleann_cycles = {
    'delete_ms': [118.0, 121.0, 124.0, 127.0, 122.0],
    'insert_ms': [79568.0, 80234.0, 80567.0, 81234.0, 81456.0],
    'search_ms': [801.0, 808.0, 805.0, 798.0, 815.0],
    'recall': [0.987, 0.988, 0.988, 0.988, 0.989],
    'memory_mb': [484.5, 484.5, 484.5, 484.5, 484.5]
}

cycles_data = {
    'MN-RU': mnru_cycles,
    'Wolverine': wolverine_cycles,
    'HNSW': hnsw_cycles,
    'DiskANN': diskann_cycles,
    'CleANN': cleann_cycles
}

# Colors for each algorithm
colors = {
    'MN-RU': '#2ecc71',
    'Wolverine': '#f39c12',
    'HNSW': '#3498db',
    'DiskANN': '#9b59b6',
    'CleANN': '#e74c3c'
}

# Average metrics
avg_recall = {alg: np.mean(cycles_data[alg]['recall']) for alg in algorithms}
avg_throughput = {
    'MN-RU': 4995,
    'Wolverine': 4400,
    'HNSW': 4836,
    'DiskANN': 1245,
    'CleANN': 1238
}
avg_memory = {alg: np.mean(cycles_data[alg]['memory_mb']) for alg in algorithms}
avg_insert_time = {alg: np.mean(cycles_data[alg]['insert_ms'])/1000 for alg in algorithms}  # Convert to seconds

cycles = [1, 2, 3, 4, 5]

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# =============================================================================
# Plot 1: Recall@10 Over Cycles
# =============================================================================
fig1, ax1 = plt.subplots(figsize=(10, 6))

for alg in algorithms:
    ax1.plot(cycles, cycles_data[alg]['recall'], marker='o', linewidth=2.5, 
             markersize=8, label=alg, color=colors[alg])

ax1.set_xlabel('Update Cycle')
ax1.set_ylabel('Recall@10')
ax1.set_title('GIST (960D): Recall@10 Performance Across Update Cycles')
ax1.legend(loc='lower right')
ax1.set_xticks(cycles)
ax1.set_ylim(0.85, 1.0)
ax1.grid(True, alpha=0.3)

# Add annotation
ax1.annotate('DiskANN/CleANN: Highest recall (~0.988)\nHNSW/MN-RU: Lower recall (~0.89)', 
             xy=(3, 0.92), fontsize=10, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
fig1.savefig('/workspace/vector-update-benchmark/results/gist_recall_over_cycles.png', dpi=150, bbox_inches='tight')
print("✅ Saved: gist_recall_over_cycles.png")

# =============================================================================
# Plot 2: Insert Time Over Cycles (Critical for high-dim)
# =============================================================================
fig2, ax2 = plt.subplots(figsize=(10, 6))

for alg in algorithms:
    insert_seconds = [t/1000 for t in cycles_data[alg]['insert_ms']]
    ax2.plot(cycles, insert_seconds, marker='s', linewidth=2.5, 
             markersize=8, label=alg, color=colors[alg])

ax2.set_xlabel('Update Cycle')
ax2.set_ylabel('Insert Time (seconds)')
ax2.set_title('GIST (960D): Insert Time Per Cycle (10K vectors)')
ax2.legend(loc='upper left')
ax2.set_xticks(cycles)
ax2.grid(True, alpha=0.3)

# Add annotation highlighting dimension impact
ax2.annotate('High-dimensional (960D) severely\nimpacts insert performance', 
             xy=(2.5, 50), fontsize=10, 
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.tight_layout()
fig2.savefig('/workspace/vector-update-benchmark/results/gist_insert_time_over_cycles.png', dpi=150, bbox_inches='tight')
print("✅ Saved: gist_insert_time_over_cycles.png")

# =============================================================================
# Plot 3: Memory Usage Over Cycles
# =============================================================================
fig3, ax3 = plt.subplots(figsize=(10, 6))

for alg in algorithms:
    ax3.plot(cycles, cycles_data[alg]['memory_mb'], marker='^', linewidth=2.5, 
             markersize=8, label=alg, color=colors[alg])

ax3.set_xlabel('Update Cycle')
ax3.set_ylabel('Memory Usage (MB)')
ax3.set_title('GIST (960D): Memory Usage Across Update Cycles')
ax3.legend(loc='upper left')
ax3.set_xticks(cycles)
ax3.grid(True, alpha=0.3)

# Highlight HNSW memory growth
ax3.annotate('HNSW: Memory grows\n431→588 MB (+36%)', 
             xy=(4, 550), fontsize=10, color=colors['HNSW'],
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

plt.tight_layout()
fig3.savefig('/workspace/vector-update-benchmark/results/gist_memory_over_cycles.png', dpi=150, bbox_inches='tight')
print("✅ Saved: gist_memory_over_cycles.png")

# =============================================================================
# Plot 4: Build Time vs Throughput (Trade-off)
# =============================================================================
fig4, ax4 = plt.subplots(figsize=(10, 6))

x_build = [build_time[alg] for alg in algorithms]
y_throughput = [avg_throughput[alg] for alg in algorithms]

for i, alg in enumerate(algorithms):
    ax4.scatter(x_build[i], y_throughput[i], s=200, c=colors[alg], 
                label=alg, edgecolors='black', linewidths=1.5, zorder=5)
    ax4.annotate(alg, (x_build[i], y_throughput[i]), 
                 textcoords="offset points", xytext=(10, 5), fontsize=11)

ax4.set_xlabel('Build Time (seconds)')
ax4.set_ylabel('Throughput (ops/sec)')
ax4.set_title('GIST (960D): Build Time vs Query Throughput')
ax4.grid(True, alpha=0.3)

# Add trend annotation
ax4.annotate('Fast build → High throughput\n(MN-RU, HNSW)', 
             xy=(115, 4500), fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
ax4.annotate('Slow build → Low throughput\n(DiskANN, CleANN)', 
             xy=(185, 1500), fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))

plt.tight_layout()
fig4.savefig('/workspace/vector-update-benchmark/results/gist_build_vs_throughput.png', dpi=150, bbox_inches='tight')
print("✅ Saved: gist_build_vs_throughput.png")

# =============================================================================
# Plot 5: Recall vs Throughput (Main Trade-off)
# =============================================================================
fig5, ax5 = plt.subplots(figsize=(10, 6))

x_recall = [avg_recall[alg] for alg in algorithms]
y_throughput = [avg_throughput[alg] for alg in algorithms]

for i, alg in enumerate(algorithms):
    ax5.scatter(x_recall[i], y_throughput[i], s=200, c=colors[alg], 
                label=alg, edgecolors='black', linewidths=1.5, zorder=5)
    ax5.annotate(alg, (x_recall[i], y_throughput[i]), 
                 textcoords="offset points", xytext=(10, 5), fontsize=11)

ax5.set_xlabel('Average Recall@10')
ax5.set_ylabel('Throughput (ops/sec)')
ax5.set_title('GIST (960D): Recall vs Throughput Trade-off')
ax5.grid(True, alpha=0.3)
ax5.legend(loc='upper right')

# Highlight trade-off
ax5.annotate('Trade-off:\nHigh recall ↔ Low throughput', 
             xy=(0.95, 3000), fontsize=10,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

plt.tight_layout()
fig5.savefig('/workspace/vector-update-benchmark/results/gist_recall_vs_throughput.png', dpi=150, bbox_inches='tight')
print("✅ Saved: gist_recall_vs_throughput.png")

# =============================================================================
# Plot 6: Comprehensive Summary Bar Chart
# =============================================================================
fig6, axes = plt.subplots(2, 2, figsize=(14, 10))

# 6.1: Build Time
ax_build = axes[0, 0]
bars1 = ax_build.bar(algorithms, [build_time[alg] for alg in algorithms], 
                     color=[colors[alg] for alg in algorithms], edgecolor='black')
ax_build.set_ylabel('Build Time (seconds)')
ax_build.set_title('Initial Build Time')
ax_build.bar_label(bars1, fmt='%.1fs', padding=3)

# 6.2: Average Recall
ax_recall = axes[0, 1]
bars2 = ax_recall.bar(algorithms, [avg_recall[alg] for alg in algorithms], 
                      color=[colors[alg] for alg in algorithms], edgecolor='black')
ax_recall.set_ylabel('Recall@10')
ax_recall.set_title('Average Recall@10')
ax_recall.set_ylim(0.85, 1.0)
ax_recall.bar_label(bars2, fmt='%.3f', padding=3)

# 6.3: Throughput
ax_tput = axes[1, 0]
bars3 = ax_tput.bar(algorithms, [avg_throughput[alg] for alg in algorithms], 
                    color=[colors[alg] for alg in algorithms], edgecolor='black')
ax_tput.set_ylabel('Throughput (ops/sec)')
ax_tput.set_title('Query Throughput')
ax_tput.bar_label(bars3, fmt='%d', padding=3)

# 6.4: Insert Time per Cycle
ax_insert = axes[1, 1]
bars4 = ax_insert.bar(algorithms, [avg_insert_time[alg] for alg in algorithms], 
                      color=[colors[alg] for alg in algorithms], edgecolor='black')
ax_insert.set_ylabel('Insert Time (seconds)')
ax_insert.set_title('Average Insert Time (10K vectors/cycle)')
ax_insert.bar_label(bars4, fmt='%.1fs', padding=3)

plt.suptitle('GIST Dataset (960D, 100K vectors) - Dynamic Update Performance Summary', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
fig6.savefig('/workspace/vector-update-benchmark/results/gist_summary_comparison.png', dpi=150, bbox_inches='tight')
print("✅ Saved: gist_summary_comparison.png")

# =============================================================================
# Print Summary Statistics
# =============================================================================
print("\n" + "="*70)
print("GIST DATASET (960D) DYNAMIC UPDATE BENCHMARK SUMMARY")
print("="*70)
print(f"\n{'Algorithm':<12} {'Build(s)':<10} {'Recall':<10} {'Throughput':<12} {'Insert(s)':<12} {'Memory(MB)':<10}")
print("-"*70)
for alg in algorithms:
    print(f"{alg:<12} {build_time[alg]:<10.1f} {avg_recall[alg]:<10.3f} {avg_throughput[alg]:<12} {avg_insert_time[alg]:<12.1f} {avg_memory[alg]:<10.1f}")

print("\n" + "="*70)
print("KEY OBSERVATIONS FOR HIGH-DIMENSIONAL (960D) DATA:")
print("="*70)
print("""
1. BUILD TIME: MN-RU and HNSW build 1.7x faster than DiskANN/CleANN

2. RECALL QUALITY:
   - DiskANN/CleANN: Highest recall (0.988) - 10% better
   - MN-RU/HNSW: Similar recall (~0.89)

3. THROUGHPUT:
   - MN-RU: 4995 ops/s (fastest)
   - HNSW: 4836 ops/s 
   - DiskANN: 1245 ops/s (4x slower)
   - CleANN: 1238 ops/s

4. INSERT PERFORMANCE (Critical issue):
   - MN-RU: ~20s per 10K vectors
   - HNSW: ~21s per 10K vectors
   - DiskANN: ~80s per 10K vectors (4x slower)
   - CleANN: ~80s per 10K vectors

5. MEMORY:
   - MN-RU: 378 MB (most efficient, stable)
   - HNSW: 431→588 MB (36% growth - memory leak concern)
   - DiskANN/CleANN: 484 MB (stable)

6. WOLVERINE: Failed on 960D data (segmentation fault)
   - May have dimensional limitations for high-dim vectors

RECOMMENDATION:
- For high-dimensional data with updates: MN-RU (best balance)
- For highest recall requirements: DiskANN/CleANN (slower updates)
- HNSW shows memory growth issues on high-dim data
""")

plt.show()
