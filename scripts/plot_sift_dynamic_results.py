#!/usr/bin/env python3
"""
Plot SIFT1M Dynamic Update Benchmark Results
Visualizes performance metrics for 5 vector search algorithms across 5 update cycles
"""

import matplotlib.pyplot as plt
import numpy as np

# Set up font
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# Data from the benchmark results
algorithms = ['MN-RU', 'Wolverine', 'HNSW', 'DiskANN', 'CleANN']
cycles = [1, 2, 3, 4, 5]

# Per-cycle data
# Delete time (ms)
delete_times = {
    'MN-RU': [22.0, 31.0, 42.0, 41.0, 39.0],
    'Wolverine': [172.0, 155.0, 207.0, 176.0, 212.0],
    'HNSW': [33.0, 32.0, 47.0, 48.0, 55.0],
    'DiskANN': [30.0, 34.0, 42.0, 32.0, 35.0],
    'CleANN': [2320.0, 2740.0, 2986.0, 2710.0, 2994.0]
}

# Insert time (ms)
insert_times = {
    'MN-RU': [26375.0, 41686.0, 52340.0, 71174.0, 79837.0],
    'Wolverine': [12687.0, 12877.0, 12991.0, 12857.0, 13203.0],
    'HNSW': [26345.0, 41524.0, 52711.0, 71918.0, 80533.0],
    'DiskANN': [37950.0, 49513.0, 46757.0, 46721.0, 45587.0],
    'CleANN': [24542.0, 24617.0, 23935.0, 24721.0, 25494.0]
}

# Search time (ms)
search_times = {
    'MN-RU': [165.0, 214.0, 271.0, 334.0, 388.0],
    'Wolverine': [90.0, 90.0, 102.0, 92.0, 93.0],
    'HNSW': [158.0, 219.0, 277.0, 339.0, 398.0],
    'DiskANN': [823.0, 908.0, 593.0, 624.0, 594.0],
    'CleANN': [559.0, 563.0, 571.0, 561.0, 580.0]
}

# Recall@10
recalls = {
    'MN-RU': [0.980, 0.979, 0.980, 0.979, 0.979],
    'Wolverine': [0.976, 0.976, 0.977, 0.977, 0.976],
    'HNSW': [0.980, 0.979, 0.980, 0.979, 0.979],
    'DiskANN': [0.998, 0.998, 0.999, 0.999, 1.000],
    'CleANN': [0.999, 0.999, 1.000, 0.999, 1.000]
}

# Memory usage (MB)
memory = {
    'MN-RU': [61.0, 61.0, 61.0, 61.0, 61.0],
    'Wolverine': [48.8, 48.8, 48.8, 48.8, 48.8],
    'HNSW': [111.4, 148.0, 184.6, 221.3, 257.9],
    'DiskANN': [108.5, 138.1, 167.3, 200.3, 230.1],
    'CleANN': [73.2, 73.2, 73.2, 73.2, 73.2]
}

# Summary data
build_times = [21.90, 21.91, 22.28, 36.12, 30.23]
throughputs = [1841, 7629, 1830, 2206, 3648]
avg_recalls = [0.980, 0.976, 0.980, 0.999, 0.999]
avg_delete = [35.0, 184.4, 43.0, 34.6, 2750.0]
avg_insert = [54282.4, 12923.0, 54606.2, 45305.6, 24661.8]
avg_search = [274.4, 93.4, 278.2, 708.4, 566.8]
avg_memory = [61.0, 48.8, 184.6, 168.9, 73.2]

# Colors for each algorithm
colors = ['#2ecc71', '#e74c3c', '#3498db', '#9b59b6', '#f39c12']

# Create figure with subplots
fig = plt.figure(figsize=(16, 14))

# 1. Summary Comparison - Throughput vs Recall (Top left)
ax1 = fig.add_subplot(2, 3, 1)
scatter = ax1.scatter(avg_recalls, throughputs, c=colors, s=200, edgecolors='black', linewidths=1.5, zorder=5)
for i, alg in enumerate(algorithms):
    ax1.annotate(alg, (avg_recalls[i], throughputs[i]), 
                 textcoords="offset points", xytext=(0, 12), ha='center', fontsize=10, fontweight='bold')
ax1.set_xlabel('Average Recall@10', fontsize=11)
ax1.set_ylabel('Throughput (ops/s)', fontsize=11)
ax1.set_title('Throughput vs Recall Trade-off', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0.97, 1.005)

# 2. Delete Time per Cycle (Top middle)
ax2 = fig.add_subplot(2, 3, 2)
x = np.arange(len(cycles))
width = 0.15
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax2.bar(x + i*width, delete_times[alg], width, label=alg, color=color, edgecolor='black', linewidth=0.5)
ax2.set_xlabel('Cycle', fontsize=11)
ax2.set_ylabel('Delete Time (ms) - Log Scale', fontsize=11)
ax2.set_title('Delete Time per Cycle (50K vectors)', fontsize=12, fontweight='bold')
ax2.set_xticks(x + width * 2)
ax2.set_xticklabels(cycles)
ax2.set_yscale('log')
ax2.legend(loc='upper left', fontsize=8)
ax2.grid(True, alpha=0.3, axis='y')

# 3. Insert Time per Cycle (Top right)
ax3 = fig.add_subplot(2, 3, 3)
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax3.bar(x + i*width, insert_times[alg], width, label=alg, color=color, edgecolor='black', linewidth=0.5)
ax3.set_xlabel('Cycle', fontsize=11)
ax3.set_ylabel('Insert Time (ms)', fontsize=11)
ax3.set_title('Insert Time per Cycle (50K vectors)', fontsize=12, fontweight='bold')
ax3.set_xticks(x + width * 2)
ax3.set_xticklabels(cycles)
ax3.legend(loc='upper left', fontsize=8)
ax3.grid(True, alpha=0.3, axis='y')

# 4. Search Time per Cycle (Bottom left)
ax4 = fig.add_subplot(2, 3, 4)
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax4.plot(cycles, search_times[alg], marker='o', label=alg, color=color, linewidth=2, markersize=8)
ax4.set_xlabel('Cycle', fontsize=11)
ax4.set_ylabel('Search Time (ms)', fontsize=11)
ax4.set_title('Search Time per Cycle (1000 queries)', fontsize=12, fontweight='bold')
ax4.legend(loc='upper left', fontsize=8)
ax4.grid(True, alpha=0.3)

# 5. Recall@10 per Cycle (Bottom middle)
ax5 = fig.add_subplot(2, 3, 5)
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax5.plot(cycles, recalls[alg], marker='s', label=alg, color=color, linewidth=2, markersize=8)
ax5.set_xlabel('Cycle', fontsize=11)
ax5.set_ylabel('Recall@10', fontsize=11)
ax5.set_title('Recall@10 Stability Across Cycles', fontsize=12, fontweight='bold')
ax5.set_ylim(0.97, 1.005)
ax5.legend(loc='lower left', fontsize=8)
ax5.grid(True, alpha=0.3)

# 6. Memory Usage per Cycle (Bottom right)
ax6 = fig.add_subplot(2, 3, 6)
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax6.plot(cycles, memory[alg], marker='^', label=alg, color=color, linewidth=2, markersize=8)
ax6.set_xlabel('Cycle', fontsize=11)
ax6.set_ylabel('Memory Usage (MB)', fontsize=11)
ax6.set_title('Memory Usage per Cycle', fontsize=12, fontweight='bold')
ax6.legend(loc='upper left', fontsize=8)
ax6.grid(True, alpha=0.3)

plt.suptitle('SIFT1M Dynamic Update Benchmark Results\n(100K vectors, 5 cycles of 50K delete + 50K insert)', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/sift_dynamic_benchmark_results.png', 
            dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
print("Saved: results/sift_dynamic_benchmark_results.png")

# Create a second figure for summary bar charts
fig2, axes = plt.subplots(2, 3, figsize=(15, 10))

# 1. Build Time
ax = axes[0, 0]
bars = ax.bar(algorithms, build_times, color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Build Time (s)', fontsize=11)
ax.set_title('Initial Index Build Time', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, build_times):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.1f}s', 
            ha='center', va='bottom', fontsize=9)

# 2. Average Delete Time (log scale)
ax = axes[0, 1]
bars = ax.bar(algorithms, avg_delete, color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Avg Delete Time (ms) - Log Scale', fontsize=11)
ax.set_title('Average Delete Time (50K vectors)', fontsize=12, fontweight='bold')
ax.set_yscale('log')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, avg_delete):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.3, f'{val:.1f}', 
            ha='center', va='bottom', fontsize=9)

# 3. Average Insert Time
ax = axes[0, 2]
bars = ax.bar(algorithms, avg_insert, color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Avg Insert Time (ms)', fontsize=11)
ax.set_title('Average Insert Time (50K vectors)', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, avg_insert):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000, f'{val:.0f}', 
            ha='center', va='bottom', fontsize=8)

# 4. Average Search Time
ax = axes[1, 0]
bars = ax.bar(algorithms, avg_search, color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Avg Search Time (ms)', fontsize=11)
ax.set_title('Average Search Time (1000 queries)', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, avg_search):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 15, f'{val:.1f}', 
            ha='center', va='bottom', fontsize=9)

# 5. Throughput
ax = axes[1, 1]
bars = ax.bar(algorithms, throughputs, color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Throughput (ops/s)', fontsize=11)
ax.set_title('Overall Throughput', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, throughputs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100, f'{val}', 
            ha='center', va='bottom', fontsize=9)

# 6. Average Recall@10
ax = axes[1, 2]
bars = ax.bar(algorithms, avg_recalls, color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Avg Recall@10', fontsize=11)
ax.set_title('Average Recall@10', fontsize=12, fontweight='bold')
ax.set_ylim(0.97, 1.01)
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, avg_recalls):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002, f'{val:.3f}', 
            ha='center', va='bottom', fontsize=9)

plt.suptitle('SIFT1M Dynamic Benchmark - Summary Comparison\n(100K initial vectors, 5 cycles × 50K updates)', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/sift_dynamic_summary.png', 
            dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
print("Saved: results/sift_dynamic_summary.png")

# Create a third figure - Radar chart for comprehensive comparison
fig3 = plt.figure(figsize=(10, 8))

# Normalize metrics for radar chart (0-1 scale, higher is better)
max_delete = max(avg_delete)
max_insert = max(avg_insert)
max_search = max(avg_search)
max_build = max(build_times)
max_memory = max(avg_memory)
max_throughput = max(throughputs)

normalized_data = {}
for i, alg in enumerate(algorithms):
    normalized_data[alg] = [
        avg_recalls[i],  # Recall (higher is better)
        1 - avg_delete[i]/max_delete,  # Delete speed (inverted)
        1 - avg_insert[i]/max_insert,  # Insert speed (inverted)
        1 - avg_search[i]/max_search,  # Search speed (inverted)
        throughputs[i]/max_throughput,  # Throughput
        1 - avg_memory[i]/max_memory,  # Memory efficiency (inverted)
    ]

categories = ['Recall', 'Delete\nSpeed', 'Insert\nSpeed', 'Search\nSpeed', 'Throughput', 'Memory\nEfficiency']
N = len(categories)

angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]

ax = fig3.add_subplot(111, polar=True)

for i, (alg, color) in enumerate(zip(algorithms, colors)):
    values = normalized_data[alg]
    values += values[:1]
    ax.plot(angles, values, 'o-', linewidth=2, label=alg, color=color)
    ax.fill(angles, values, alpha=0.1, color=color)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=10)
ax.set_ylim(0, 1)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
ax.set_title('SIFT1M Algorithm Comparison Radar Chart\n(Normalized metrics, outer = better)', 
             fontsize=12, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/sift_dynamic_radar.png', 
            dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
print("Saved: results/sift_dynamic_radar.png")

# Create a fourth figure - Update operation comparison
fig4, axes = plt.subplots(1, 2, figsize=(14, 6))

# Total update time per cycle
ax = axes[0]
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    total_update = [d + ins for d, ins in zip(delete_times[alg], insert_times[alg])]
    ax.plot(cycles, total_update, marker='o', label=alg, color=color, linewidth=2.5, markersize=10)
ax.set_xlabel('Cycle', fontsize=12)
ax.set_ylabel('Total Update Time (ms)', fontsize=12)
ax.set_title('Total Update Time per Cycle\n(Delete + Insert 50K vectors each)', fontsize=12, fontweight='bold')
ax.legend(loc='upper left', fontsize=10)
ax.grid(True, alpha=0.3)

# Recall stability analysis
ax = axes[1]
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    recall_change = [(r - recalls[alg][0]) * 100 for r in recalls[alg]]
    ax.plot(cycles, recall_change, marker='s', label=alg, color=color, linewidth=2.5, markersize=10)
ax.set_xlabel('Cycle', fontsize=12)
ax.set_ylabel('Recall@10 Change (%)', fontsize=12)
ax.set_title('Recall@10 Change from Cycle 1\n(Stability under updates)', fontsize=12, fontweight='bold')
ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax.legend(loc='lower left', fontsize=10)
ax.grid(True, alpha=0.3)

plt.suptitle('SIFT1M - Update Performance Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/sift_dynamic_update_analysis.png', 
            dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
print("Saved: results/sift_dynamic_update_analysis.png")

# Create fifth figure - Memory growth comparison
fig5, ax = plt.subplots(figsize=(10, 6))
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax.plot(cycles, memory[alg], marker='o', label=alg, color=color, linewidth=2.5, markersize=10)
ax.set_xlabel('Cycle', fontsize=12)
ax.set_ylabel('Memory Usage (MB)', fontsize=12)
ax.set_title('Memory Growth Over Update Cycles\n(SIFT1M: 100K vectors maintained)', fontsize=12, fontweight='bold')
ax.legend(loc='upper left', fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/sift_memory_growth.png', 
            dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
print("Saved: results/sift_memory_growth.png")

# Create sixth figure - Insert time trend (showing degradation)
fig6, ax = plt.subplots(figsize=(10, 6))
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax.plot(cycles, insert_times[alg], marker='o', label=alg, color=color, linewidth=2.5, markersize=10)
ax.set_xlabel('Cycle', fontsize=12)
ax.set_ylabel('Insert Time (ms)', fontsize=12)
ax.set_title('Insert Time Trend Over Cycles\n(50K vectors per cycle - shows performance degradation)', fontsize=12, fontweight='bold')
ax.legend(loc='upper left', fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/sift_insert_trend.png', 
            dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
print("Saved: results/sift_insert_trend.png")

print("\n" + "="*60)
print("All SIFT1M plots saved successfully!")
print("="*60)
