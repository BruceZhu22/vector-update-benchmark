#!/usr/bin/env python3
"""
Plot OOD Dynamic Update Benchmark Results for Text2Image Dataset
Visualizes performance metrics for 5 vector search algorithms across 5 update cycles
"""

import matplotlib.pyplot as plt
import numpy as np

# Set up Chinese font support
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# Data from the benchmark results
algorithms = ['MN-RU', 'HNSW', 'Wolverine', 'DiskANN', 'CleANN']
cycles = [1, 2, 3, 4, 5]

# Per-cycle data
# Delete time (ms)
delete_times = {
    'MN-RU': [1.3, 1.8, 1.8, 1.7, 1.7],
    'HNSW': [1.8, 1.8, 2.0, 2.3, 2.5],
    'Wolverine': [128.6, 121.4, 159.9, 120.8, 121.0],
    'DiskANN': [10085.1, 10638.1, 10817.0, 10966.2, 10812.6],
    'CleANN': [9963.7, 10269.5, 11042.4, 11194.4, 11236.6]
}

# Insert time (ms)
insert_times = {
    'MN-RU': [6262.1, 6969.7, 7383.1, 7817.3, 8194.9],
    'HNSW': [6379.6, 6748.3, 7497.1, 7761.5, 8384.5],
    'Wolverine': [5658.1, 5716.5, 5752.1, 5644.6, 5682.8],
    'DiskANN': [8805.1, 9161.4, 9370.7, 9553.0, 9549.4],
    'CleANN': [8874.4, 9145.6, 9794.5, 9888.9, 9968.3]
}

# Search time (ms)
search_times = {
    'MN-RU': [318.3, 345.3, 355.0, 384.1, 391.6],
    'HNSW': [305.9, 336.1, 364.2, 385.2, 405.1],
    'Wolverine': [89.1, 180.1, 89.8, 90.9, 94.5],
    'DiskANN': [521.3, 529.6, 546.2, 549.4, 554.3],
    'CleANN': [569.1, 596.5, 589.2, 592.4, 597.8]
}

# Recall@10
recalls = {
    'MN-RU': [0.987, 0.986, 0.986, 0.987, 0.988],
    'HNSW': [0.987, 0.986, 0.986, 0.987, 0.988],
    'Wolverine': [0.924, 0.919, 0.927, 0.924, 0.926],
    'DiskANN': [0.989, 0.989, 0.988, 0.990, 0.991],
    'CleANN': [0.989, 0.988, 0.988, 0.990, 0.989]
}

# Memory usage (MB)
memory = {
    'MN-RU': [88.5, 88.5, 88.5, 88.5, 88.5],
    'HNSW': [112.3, 122.4, 132.4, 142.5, 152.6],
    'Wolverine': [76.3, 76.3, 76.3, 76.3, 76.3],
    'DiskANN': [100.7, 100.7, 100.7, 100.7, 100.7],
    'CleANN': [100.7, 100.7, 100.7, 100.7, 100.7]
}

# Summary data
build_times = [49.14, 53.09, 55.18, 62.02, 64.37]
throughputs = [2730, 2719, 3436, 1002, 986]
avg_recalls = [0.987, 0.987, 0.924, 0.989, 0.989]
avg_delete = [1.6, 2.1, 130.3, 10663.8, 10741.3]
avg_insert = [7325.4, 7354.2, 5690.8, 9287.9, 9534.4]
avg_search = [358.9, 359.3, 108.9, 540.2, 589.0]
avg_memory = [88.5, 132.4, 76.3, 100.7, 100.7]

# Colors for each algorithm
colors = ['#2ecc71', '#3498db', '#e74c3c', '#9b59b6', '#f39c12']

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
ax1.set_xlim(0.91, 1.0)

# 2. Delete Time per Cycle (Top middle)
ax2 = fig.add_subplot(2, 3, 2)
x = np.arange(len(cycles))
width = 0.15
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    # Use log scale for better visualization due to large differences
    ax2.bar(x + i*width, delete_times[alg], width, label=alg, color=color, edgecolor='black', linewidth=0.5)
ax2.set_xlabel('Cycle', fontsize=11)
ax2.set_ylabel('Delete Time (ms) - Log Scale', fontsize=11)
ax2.set_title('Delete Time per Cycle', fontsize=12, fontweight='bold')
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
ax3.set_title('Insert Time per Cycle (10K vectors)', fontsize=12, fontweight='bold')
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
ax4.set_title('Search Time per Cycle (500 queries)', fontsize=12, fontweight='bold')
ax4.legend(loc='upper left', fontsize=8)
ax4.grid(True, alpha=0.3)

# 5. Recall@10 per Cycle (Bottom middle)
ax5 = fig.add_subplot(2, 3, 5)
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax5.plot(cycles, recalls[alg], marker='s', label=alg, color=color, linewidth=2, markersize=8)
ax5.set_xlabel('Cycle', fontsize=11)
ax5.set_ylabel('Recall@10', fontsize=11)
ax5.set_title('Recall@10 Stability Across Cycles', fontsize=12, fontweight='bold')
ax5.set_ylim(0.90, 1.0)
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

plt.suptitle('Text2Image OOD Dynamic Update Benchmark Results\n(100K vectors, 5 cycles of 10K delete + 10K insert)', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/ood_dynamic_benchmark_results.png', 
            dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
print("Saved: results/ood_dynamic_benchmark_results.png")

# Create a second figure for summary bar charts
fig2, axes = plt.subplots(2, 3, figsize=(15, 10))

# 1. Build Time
ax = axes[0, 0]
bars = ax.bar(algorithms, build_times, color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Build Time (s)', fontsize=11)
ax.set_title('Initial Index Build Time', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, build_times):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val:.1f}s', 
            ha='center', va='bottom', fontsize=9)

# 2. Average Delete Time (log scale)
ax = axes[0, 1]
bars = ax.bar(algorithms, avg_delete, color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Avg Delete Time (ms) - Log Scale', fontsize=11)
ax.set_title('Average Delete Time (10K vectors)', fontsize=12, fontweight='bold')
ax.set_yscale('log')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, avg_delete):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.2, f'{val:.1f}', 
            ha='center', va='bottom', fontsize=9)

# 3. Average Insert Time
ax = axes[0, 2]
bars = ax.bar(algorithms, avg_insert, color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Avg Insert Time (ms)', fontsize=11)
ax.set_title('Average Insert Time (10K vectors)', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, avg_insert):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100, f'{val:.0f}', 
            ha='center', va='bottom', fontsize=9)

# 4. Average Search Time
ax = axes[1, 0]
bars = ax.bar(algorithms, avg_search, color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Avg Search Time (ms)', fontsize=11)
ax.set_title('Average Search Time (500 queries)', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, avg_search):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10, f'{val:.1f}', 
            ha='center', va='bottom', fontsize=9)

# 5. Throughput
ax = axes[1, 1]
bars = ax.bar(algorithms, throughputs, color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Throughput (ops/s)', fontsize=11)
ax.set_title('Overall Throughput', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, throughputs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50, f'{val}', 
            ha='center', va='bottom', fontsize=9)

# 6. Average Recall@10
ax = axes[1, 2]
bars = ax.bar(algorithms, avg_recalls, color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Avg Recall@10', fontsize=11)
ax.set_title('Average Recall@10', fontsize=12, fontweight='bold')
ax.set_ylim(0.9, 1.0)
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, avg_recalls):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002, f'{val:.3f}', 
            ha='center', va='bottom', fontsize=9)

plt.suptitle('Text2Image OOD Dynamic Benchmark - Summary Comparison\n(100K initial vectors, 5 cycles × 10K updates)', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/ood_dynamic_summary.png', 
            dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
print("Saved: results/ood_dynamic_summary.png")

# Create a third figure - Radar chart for comprehensive comparison
fig3 = plt.figure(figsize=(10, 8))

# Normalize metrics for radar chart (0-1 scale, higher is better)
# For time metrics, invert so lower is better
max_delete = max(avg_delete)
max_insert = max(avg_insert)
max_search = max(avg_search)
max_build = max(build_times)
max_memory = max(avg_memory)
max_throughput = max(throughputs)

normalized_data = {
    'MN-RU': [
        avg_recalls[0],  # Recall (higher is better)
        1 - avg_delete[0]/max_delete,  # Delete speed (inverted)
        1 - avg_insert[0]/max_insert,  # Insert speed (inverted)
        1 - avg_search[0]/max_search,  # Search speed (inverted)
        throughputs[0]/max_throughput,  # Throughput
        1 - avg_memory[0]/max_memory,  # Memory efficiency (inverted)
    ],
    'HNSW': [
        avg_recalls[1],
        1 - avg_delete[1]/max_delete,
        1 - avg_insert[1]/max_insert,
        1 - avg_search[1]/max_search,
        throughputs[1]/max_throughput,
        1 - avg_memory[1]/max_memory,
    ],
    'Wolverine': [
        avg_recalls[2],
        1 - avg_delete[2]/max_delete,
        1 - avg_insert[2]/max_insert,
        1 - avg_search[2]/max_search,
        throughputs[2]/max_throughput,
        1 - avg_memory[2]/max_memory,
    ],
    'DiskANN': [
        avg_recalls[3],
        1 - avg_delete[3]/max_delete,
        1 - avg_insert[3]/max_insert,
        1 - avg_search[3]/max_search,
        throughputs[3]/max_throughput,
        1 - avg_memory[3]/max_memory,
    ],
    'CleANN': [
        avg_recalls[4],
        1 - avg_delete[4]/max_delete,
        1 - avg_insert[4]/max_insert,
        1 - avg_search[4]/max_search,
        throughputs[4]/max_throughput,
        1 - avg_memory[4]/max_memory,
    ],
}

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
ax.set_title('Algorithm Comparison Radar Chart\n(Normalized metrics, outer = better)', 
             fontsize=12, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/ood_dynamic_radar.png', 
            dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
print("Saved: results/ood_dynamic_radar.png")

# Create a fourth figure - Update operation comparison (Delete + Insert combined)
fig4, axes = plt.subplots(1, 2, figsize=(14, 6))

# Total update time per cycle
ax = axes[0]
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    total_update = [d + ins for d, ins in zip(delete_times[alg], insert_times[alg])]
    ax.plot(cycles, total_update, marker='o', label=alg, color=color, linewidth=2.5, markersize=10)
ax.set_xlabel('Cycle', fontsize=12)
ax.set_ylabel('Total Update Time (ms)', fontsize=12)
ax.set_title('Total Update Time per Cycle\n(Delete + Insert 10K vectors each)', fontsize=12, fontweight='bold')
ax.legend(loc='upper left', fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_yscale('log')

# Recall degradation analysis
ax = axes[1]
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    recall_change = [(r - recalls[alg][0]) * 100 for r in recalls[alg]]  # Percentage change from cycle 1
    ax.plot(cycles, recall_change, marker='s', label=alg, color=color, linewidth=2.5, markersize=10)
ax.set_xlabel('Cycle', fontsize=12)
ax.set_ylabel('Recall@10 Change (%)', fontsize=12)
ax.set_title('Recall@10 Change from Cycle 1\n(Stability under updates)', fontsize=12, fontweight='bold')
ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax.legend(loc='lower left', fontsize=10)
ax.grid(True, alpha=0.3)

plt.suptitle('Text2Image OOD - Update Performance Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/ood_dynamic_update_analysis.png', 
            dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
print("Saved: results/ood_dynamic_update_analysis.png")

print("\n" + "="*60)
print("All plots saved successfully!")
print("="*60)
