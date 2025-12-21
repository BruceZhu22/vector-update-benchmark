#!/usr/bin/env python3
"""
Plot Fixed Recall Benchmark Results
Visualizes performance at fixed 95% recall target with degree statistics
"""

import matplotlib.pyplot as plt
import numpy as np

# Fixed Recall @ 95% Benchmark Results on SIFT-100K, 5 cycles
algorithms = ['MN-RU', 'Wolverine', 'HNSW', 'DiskANN', 'CleANN']

# Performance metrics (from benchmark)
build_time = [22.63, 22.27, 22.26, 36.73, 38.49]  # seconds
avg_ef_search = [32, 32, 32, 10, 10]
avg_recall = [0.955, 0.955, 0.955, 0.997, 0.997]
avg_qps = [10503, 10386, 9566, 1255, 1398]
avg_memory_mb = [61.0, 48.8, 96.7, 90.4, 90.4]
avg_throughput = [4988, 4784, 4823, 1246, 1318]  # ops/s

# Degree statistics (HNSW-based only have meaningful values)
avg_max_degree = [32.0, 32.0, 32.0, 0, 0]
avg_avg_degree = [20.13, 20.13, 20.13, 0, 0]
avg_min_degree = [2.0, 2.0, 2.0, 0, 0]

# Colors for algorithms
colors = ['#2E86AB', '#A23B72', '#F18F01', '#4ECDC4', '#95E06C']

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Fixed 95% Recall Benchmark - SIFT 100K (5 cycles)', fontsize=14, fontweight='bold')

# 1. QPS at 95% Recall
ax1 = axes[0, 0]
bars = ax1.bar(algorithms, avg_qps, color=colors, edgecolor='black', linewidth=0.5)
ax1.set_ylabel('Queries Per Second (QPS)')
ax1.set_title('Search Performance @ 95% Recall')
ax1.set_ylim(0, max(avg_qps) * 1.2)
for bar, val in zip(bars, avg_qps):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200, 
             f'{val:,.0f}', ha='center', va='bottom', fontsize=9)

# 2. Update Throughput
ax2 = axes[0, 1]
bars = ax2.bar(algorithms, avg_throughput, color=colors, edgecolor='black', linewidth=0.5)
ax2.set_ylabel('Operations Per Second')
ax2.set_title('Update Throughput (Delete + Insert)')
ax2.set_ylim(0, max(avg_throughput) * 1.2)
for bar, val in zip(bars, avg_throughput):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
             f'{val:,.0f}', ha='center', va='bottom', fontsize=9)

# 3. Memory Usage
ax3 = axes[0, 2]
bars = ax3.bar(algorithms, avg_memory_mb, color=colors, edgecolor='black', linewidth=0.5)
ax3.set_ylabel('Memory (MB)')
ax3.set_title('Memory Usage')
ax3.set_ylim(0, max(avg_memory_mb) * 1.3)
for bar, val in zip(bars, avg_memory_mb):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
             f'{val:.1f}', ha='center', va='bottom', fontsize=9)

# 4. ef_search Required for 95% Recall
ax4 = axes[1, 0]
bars = ax4.bar(algorithms, avg_ef_search, color=colors, edgecolor='black', linewidth=0.5)
ax4.set_ylabel('ef_search / L Parameter')
ax4.set_title('Search Parameter for 95% Recall')
ax4.set_ylim(0, max(avg_ef_search) * 1.3)
for bar, val in zip(bars, avg_ef_search):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f'{val}', ha='center', va='bottom', fontsize=9)

# 5. Average Degree (HNSW-based only)
ax5 = axes[1, 1]
hnsw_algos = ['MN-RU', 'Wolverine', 'HNSW']
hnsw_degrees = [20.13, 20.13, 20.13]
hnsw_colors = colors[:3]
bars = ax5.bar(hnsw_algos, hnsw_degrees, color=hnsw_colors, edgecolor='black', linewidth=0.5)
ax5.set_ylabel('Average Node Degree')
ax5.set_title('Index Average Degree (HNSW-based)')
ax5.set_ylim(0, 25)
ax5.axhline(y=20.13, color='red', linestyle='--', alpha=0.5, label='M*2=32 (max)')
ax5.legend()
for bar, val in zip(bars, hnsw_degrees):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{val:.2f}', ha='center', va='bottom', fontsize=9)

# 6. Build Time
ax6 = axes[1, 2]
bars = ax6.bar(algorithms, build_time, color=colors, edgecolor='black', linewidth=0.5)
ax6.set_ylabel('Build Time (seconds)')
ax6.set_title('Index Build Time')
ax6.set_ylim(0, max(build_time) * 1.2)
for bar, val in zip(bars, build_time):
    ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f'{val:.1f}s', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('results/plots/fixed_recall_benchmark.png', dpi=150, bbox_inches='tight')
plt.savefig('results/plots/fixed_recall_benchmark.pdf', bbox_inches='tight')
print("Saved: results/plots/fixed_recall_benchmark.png")
print("Saved: results/plots/fixed_recall_benchmark.pdf")

# Create summary comparison figure
fig2, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(algorithms))
width = 0.25

# Normalize metrics for comparison
qps_normalized = [q / max(avg_qps) for q in avg_qps]
throughput_normalized = [t / max(avg_throughput) for t in avg_throughput]
memory_normalized = [1 - m / max(avg_memory_mb) for m in avg_memory_mb]  # Lower is better

bars1 = ax.bar(x - width, qps_normalized, width, label='QPS (normalized)', color='#2E86AB', alpha=0.8)
bars2 = ax.bar(x, throughput_normalized, width, label='Throughput (normalized)', color='#A23B72', alpha=0.8)
bars3 = ax.bar(x + width, memory_normalized, width, label='Memory Efficiency', color='#F18F01', alpha=0.8)

ax.set_ylabel('Normalized Score (higher is better)')
ax.set_title('Algorithm Comparison @ Fixed 95% Recall - SIFT 100K', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(algorithms)
ax.legend(loc='upper right')
ax.set_ylim(0, 1.2)

# Add grid for readability
ax.grid(axis='y', linestyle='--', alpha=0.3)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig('results/plots/fixed_recall_comparison.png', dpi=150, bbox_inches='tight')
print("Saved: results/plots/fixed_recall_comparison.png")

plt.show()

# Print summary table
print("\n" + "="*80)
print("FIXED 95% RECALL BENCHMARK SUMMARY - SIFT 100K")
print("="*80)
print(f"{'Algorithm':<12} {'QPS':>8} {'Throughput':>12} {'Memory(MB)':>12} {'ef_search':>10} {'Avg Degree':>12}")
print("-"*80)
for i, algo in enumerate(algorithms):
    print(f"{algo:<12} {avg_qps[i]:>8,} {avg_throughput[i]:>12,} {avg_memory_mb[i]:>12.1f} {avg_ef_search[i]:>10} {avg_avg_degree[i]:>12.2f}")
print("="*80)

# Key insights
print("\n📊 KEY INSIGHTS:")
print("1. HNSW-based algorithms (MN-RU, Wolverine, HNSW) achieve ~95% recall with ef_search=30-40")
print("2. Graph-based algorithms (DiskANN, CleANN) achieve 99.7% recall with L=10 (over-qualified)")
print("3. MN-RU has best QPS (10,503) and lowest memory (61MB) among HNSW variants")
print("4. Wolverine achieves similar QPS with even lower memory (48.8MB)")
print("5. All HNSW-based algorithms maintain healthy degree distribution (avg=20.13, min=2)")
