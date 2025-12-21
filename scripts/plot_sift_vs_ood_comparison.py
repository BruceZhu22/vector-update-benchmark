#!/usr/bin/env python3
"""
Combined Comparison: SIFT1M (In-Distribution) vs Text2Image (Out-of-Distribution)
Visualizes performance differences between ID and OOD scenarios
"""

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# Algorithms
algorithms = ['MN-RU', 'Wolverine', 'HNSW', 'DiskANN', 'CleANN']

# ==================== SIFT1M Data (In-Distribution, L2) ====================
sift_build_times = [21.90, 21.91, 22.28, 36.12, 30.23]
sift_throughputs = [1841, 7629, 1830, 2206, 3648]
sift_avg_recalls = [0.980, 0.976, 0.980, 0.999, 0.999]
sift_avg_delete = [35.0, 184.4, 43.0, 34.6, 2750.0]
sift_avg_insert = [54282.4, 12923.0, 54606.2, 45305.6, 24661.8]
sift_avg_search = [274.4, 93.4, 278.2, 708.4, 566.8]
sift_avg_memory = [61.0, 48.8, 184.6, 168.9, 73.2]

# Per-cycle recalls for SIFT
sift_recalls = {
    'MN-RU': [0.980, 0.979, 0.980, 0.979, 0.979],
    'Wolverine': [0.976, 0.976, 0.977, 0.977, 0.976],
    'HNSW': [0.980, 0.979, 0.980, 0.979, 0.979],
    'DiskANN': [0.998, 0.998, 0.999, 0.999, 1.000],
    'CleANN': [0.999, 0.999, 1.000, 0.999, 1.000]
}

# ==================== Text2Image OOD Data (Out-of-Distribution, MIPS) ====================
# Note: OOD test uses 10K delete/insert per cycle, SIFT uses 50K
ood_build_times = [49.14, 55.18, 53.09, 62.02, 64.37]
ood_throughputs = [2730, 3436, 2719, 1002, 986]
ood_avg_recalls = [0.987, 0.924, 0.987, 0.989, 0.989]
ood_avg_delete = [1.6, 130.3, 2.1, 10663.8, 10741.3]
ood_avg_insert = [7325.4, 5690.8, 7354.2, 9287.9, 9534.4]
ood_avg_search = [358.9, 108.9, 359.3, 540.2, 589.0]
ood_avg_memory = [88.5, 76.3, 132.4, 100.7, 100.7]

# Per-cycle recalls for OOD
ood_recalls = {
    'MN-RU': [0.987, 0.986, 0.986, 0.987, 0.988],
    'Wolverine': [0.924, 0.919, 0.927, 0.924, 0.926],
    'HNSW': [0.987, 0.986, 0.986, 0.987, 0.988],
    'DiskANN': [0.989, 0.989, 0.988, 0.990, 0.991],
    'CleANN': [0.989, 0.988, 0.988, 0.990, 0.989]
}

# Colors
colors = ['#2ecc71', '#e74c3c', '#3498db', '#9b59b6', '#f39c12']
cycles = [1, 2, 3, 4, 5]

# ==================== Figure 1: Side-by-side comparison ====================
fig1, axes = plt.subplots(2, 3, figsize=(16, 11))

x = np.arange(len(algorithms))
width = 0.35

# 1. Build Time Comparison
ax = axes[0, 0]
bars1 = ax.bar(x - width/2, sift_build_times, width, label='SIFT1M (L2)', color='steelblue', edgecolor='black')
bars2 = ax.bar(x + width/2, ood_build_times, width, label='Text2Image OOD (MIPS)', color='coral', edgecolor='black')
ax.set_ylabel('Build Time (s)', fontsize=11)
ax.set_title('Initial Index Build Time', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(algorithms, fontsize=9)
ax.legend(loc='upper left', fontsize=9)
ax.grid(True, alpha=0.3, axis='y')

# 2. Throughput Comparison
ax = axes[0, 1]
bars1 = ax.bar(x - width/2, sift_throughputs, width, label='SIFT1M (L2)', color='steelblue', edgecolor='black')
bars2 = ax.bar(x + width/2, ood_throughputs, width, label='Text2Image OOD (MIPS)', color='coral', edgecolor='black')
ax.set_ylabel('Throughput (ops/s)', fontsize=11)
ax.set_title('Overall Throughput', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(algorithms, fontsize=9)
ax.legend(loc='upper left', fontsize=9)
ax.grid(True, alpha=0.3, axis='y')

# 3. Recall Comparison
ax = axes[0, 2]
bars1 = ax.bar(x - width/2, sift_avg_recalls, width, label='SIFT1M (L2)', color='steelblue', edgecolor='black')
bars2 = ax.bar(x + width/2, ood_avg_recalls, width, label='Text2Image OOD (MIPS)', color='coral', edgecolor='black')
ax.set_ylabel('Avg Recall@10', fontsize=11)
ax.set_title('Average Recall@10', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(algorithms, fontsize=9)
ax.set_ylim(0.9, 1.01)
ax.legend(loc='lower left', fontsize=9)
ax.grid(True, alpha=0.3, axis='y')

# 4. Delete Time Comparison (log scale due to large differences)
ax = axes[1, 0]
bars1 = ax.bar(x - width/2, sift_avg_delete, width, label='SIFT1M (50K/cycle)', color='steelblue', edgecolor='black')
bars2 = ax.bar(x + width/2, ood_avg_delete, width, label='Text2Image OOD (10K/cycle)', color='coral', edgecolor='black')
ax.set_ylabel('Avg Delete Time (ms) - Log Scale', fontsize=11)
ax.set_title('Average Delete Time', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(algorithms, fontsize=9)
ax.set_yscale('log')
ax.legend(loc='upper left', fontsize=9)
ax.grid(True, alpha=0.3, axis='y')

# 5. Insert Time Comparison
ax = axes[1, 1]
bars1 = ax.bar(x - width/2, sift_avg_insert, width, label='SIFT1M (50K/cycle)', color='steelblue', edgecolor='black')
bars2 = ax.bar(x + width/2, ood_avg_insert, width, label='Text2Image OOD (10K/cycle)', color='coral', edgecolor='black')
ax.set_ylabel('Avg Insert Time (ms)', fontsize=11)
ax.set_title('Average Insert Time', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(algorithms, fontsize=9)
ax.legend(loc='upper left', fontsize=9)
ax.grid(True, alpha=0.3, axis='y')

# 6. Search Time Comparison
ax = axes[1, 2]
bars1 = ax.bar(x - width/2, sift_avg_search, width, label='SIFT1M (1000 queries)', color='steelblue', edgecolor='black')
bars2 = ax.bar(x + width/2, ood_avg_search, width, label='Text2Image OOD (500 queries)', color='coral', edgecolor='black')
ax.set_ylabel('Avg Search Time (ms)', fontsize=11)
ax.set_title('Average Search Time', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(algorithms, fontsize=9)
ax.legend(loc='upper left', fontsize=9)
ax.grid(True, alpha=0.3, axis='y')

plt.suptitle('SIFT1M (In-Distribution) vs Text2Image (Out-of-Distribution) Comparison\nDynamic Update Benchmark', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/sift_vs_ood_comparison.png', 
            dpi=150, bbox_inches='tight', facecolor='white')
print("Saved: results/sift_vs_ood_comparison.png")

# ==================== Figure 2: Recall stability comparison ====================
fig2, axes = plt.subplots(1, 2, figsize=(14, 5))

# SIFT Recall over cycles
ax = axes[0]
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax.plot(cycles, sift_recalls[alg], marker='o', label=alg, color=color, linewidth=2, markersize=8)
ax.set_xlabel('Cycle', fontsize=11)
ax.set_ylabel('Recall@10', fontsize=11)
ax.set_title('SIFT1M (In-Distribution, L2)\nRecall Stability Over Cycles', fontsize=12, fontweight='bold')
ax.set_ylim(0.97, 1.005)
ax.legend(loc='lower right', fontsize=9)
ax.grid(True, alpha=0.3)

# OOD Recall over cycles
ax = axes[1]
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax.plot(cycles, ood_recalls[alg], marker='s', label=alg, color=color, linewidth=2, markersize=8)
ax.set_xlabel('Cycle', fontsize=11)
ax.set_ylabel('Recall@10', fontsize=11)
ax.set_title('Text2Image (Out-of-Distribution, MIPS)\nRecall Stability Over Cycles', fontsize=12, fontweight='bold')
ax.set_ylim(0.90, 1.005)
ax.legend(loc='lower right', fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/sift_vs_ood_recall_stability.png', 
            dpi=150, bbox_inches='tight', facecolor='white')
print("Saved: results/sift_vs_ood_recall_stability.png")

# ==================== Figure 3: Performance delta (OOD vs SIFT) ====================
fig3, axes = plt.subplots(2, 2, figsize=(12, 10))

# Calculate performance differences (OOD relative to SIFT)
recall_diff = [(o - s) * 100 for o, s in zip(ood_avg_recalls, sift_avg_recalls)]  # percentage points
throughput_ratio = [o / s for o, s in zip(ood_throughputs, sift_throughputs)]

# 1. Recall Difference (OOD - SIFT)
ax = axes[0, 0]
bar_colors = ['green' if d >= 0 else 'red' for d in recall_diff]
bars = ax.bar(algorithms, recall_diff, color=bar_colors, edgecolor='black', linewidth=1)
ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
ax.set_ylabel('Recall Difference (percentage points)', fontsize=11)
ax.set_title('Recall@10 Change: OOD vs SIFT\n(Positive = OOD better)', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, recall_diff):
    ypos = bar.get_height() + 0.1 if val >= 0 else bar.get_height() - 0.3
    ax.text(bar.get_x() + bar.get_width()/2, ypos, f'{val:+.1f}%', ha='center', fontsize=10, fontweight='bold')

# 2. Throughput Ratio (OOD / SIFT)
ax = axes[0, 1]
bar_colors = ['green' if r >= 1 else 'red' for r in throughput_ratio]
bars = ax.bar(algorithms, throughput_ratio, color=bar_colors, edgecolor='black', linewidth=1)
ax.axhline(y=1, color='black', linestyle='--', linewidth=1, label='Equal performance')
ax.set_ylabel('Throughput Ratio (OOD / SIFT)', fontsize=11)
ax.set_title('Throughput Ratio: OOD vs SIFT\n(>1 = OOD faster)', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, throughput_ratio):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, f'{val:.2f}x', ha='center', fontsize=10, fontweight='bold')

# 3. Scatter: Throughput vs Recall for both datasets
ax = axes[1, 0]
# SIFT points
ax.scatter(sift_avg_recalls, sift_throughputs, c=colors, s=200, marker='o', 
           edgecolors='black', linewidths=2, label='SIFT1M', zorder=5)
# OOD points
ax.scatter(ood_avg_recalls, ood_throughputs, c=colors, s=200, marker='s', 
           edgecolors='black', linewidths=2, label='Text2Image OOD', zorder=5)
# Connect same algorithms
for i, alg in enumerate(algorithms):
    ax.plot([sift_avg_recalls[i], ood_avg_recalls[i]], 
            [sift_throughputs[i], ood_throughputs[i]], 
            '--', color=colors[i], alpha=0.5, linewidth=1.5)
    # Label at midpoint
    mid_x = (sift_avg_recalls[i] + ood_avg_recalls[i]) / 2
    mid_y = (sift_throughputs[i] + ood_throughputs[i]) / 2
    ax.annotate(alg, (mid_x, mid_y), textcoords="offset points", 
                xytext=(5, 5), ha='left', fontsize=9, fontweight='bold')
ax.set_xlabel('Recall@10', fontsize=11)
ax.set_ylabel('Throughput (ops/s)', fontsize=11)
ax.set_title('Throughput vs Recall Trade-off\n(Circle=SIFT, Square=OOD, Lines connect same algorithm)', 
             fontsize=11, fontweight='bold')
ax.legend(loc='upper left', fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_xlim(0.91, 1.01)

# 4. Summary Table as text
ax = axes[1, 1]
ax.axis('off')

# Create summary text
summary_text = """
╔══════════════════════════════════════════════════════════════════╗
║           PERFORMANCE SUMMARY: SIFT vs OOD                       ║
╠══════════════════════════════════════════════════════════════════╣
║ Algorithm   │ SIFT Recall │ OOD Recall │ SIFT Thru │ OOD Thru    ║
╠═════════════╪═════════════╪════════════╪═══════════╪═════════════╣
║ MN-RU       │    0.980    │   0.987    │   1841    │   2730      ║
║ Wolverine   │    0.976    │   0.924    │   7629    │   3436      ║
║ HNSW        │    0.980    │   0.987    │   1830    │   2719      ║
║ DiskANN     │    0.999    │   0.989    │   2206    │   1002      ║
║ CleANN      │    0.999    │   0.989    │   3648    │    986      ║
╠══════════════════════════════════════════════════════════════════╣
║ KEY FINDINGS:                                                    ║
║ • Wolverine: Biggest recall drop on OOD (-5.2%), still fastest   ║
║ • MN-RU/HNSW: Better recall on OOD (+0.7%)                       ║
║ • DiskANN/CleANN: Highest recall on both, but slowest on OOD     ║
║ • OOD (MIPS) is harder: delete consolidation takes ~10s          ║
╚══════════════════════════════════════════════════════════════════╝
"""
ax.text(0.5, 0.5, summary_text, transform=ax.transAxes, fontsize=10,
        verticalalignment='center', horizontalalignment='center',
        fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.suptitle('SIFT1M vs Text2Image OOD - Performance Delta Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/sift_vs_ood_delta.png', 
            dpi=150, bbox_inches='tight', facecolor='white')
print("Saved: results/sift_vs_ood_delta.png")

# ==================== Figure 4: Comprehensive heatmap ====================
fig4, ax = plt.subplots(figsize=(14, 8))

# Metrics to compare
metrics = ['Build Time', 'Throughput', 'Recall@10', 'Delete Time', 'Insert Time', 'Search Time', 'Memory']

# Create data matrix (normalized to show relative performance)
# For time/memory: lower is better, so we invert
# For throughput/recall: higher is better
data_matrix = []
labels = []

for i, alg in enumerate(algorithms):
    # SIFT row
    sift_row = [
        sift_build_times[i],
        sift_throughputs[i],
        sift_avg_recalls[i] * 100,  # Convert to percentage
        sift_avg_delete[i],
        sift_avg_insert[i] / 1000,  # Convert to seconds
        sift_avg_search[i],
        sift_avg_memory[i]
    ]
    data_matrix.append(sift_row)
    labels.append(f'{alg}\n(SIFT)')
    
    # OOD row
    ood_row = [
        ood_build_times[i],
        ood_throughputs[i],
        ood_avg_recalls[i] * 100,
        ood_avg_delete[i],
        ood_avg_insert[i] / 1000,
        ood_avg_search[i],
        ood_avg_memory[i]
    ]
    data_matrix.append(ood_row)
    labels.append(f'{alg}\n(OOD)')

data_matrix = np.array(data_matrix)

# Normalize each column to 0-1 for visualization
normalized = np.zeros_like(data_matrix)
for j in range(data_matrix.shape[1]):
    col_min, col_max = data_matrix[:, j].min(), data_matrix[:, j].max()
    if col_max > col_min:
        normalized[:, j] = (data_matrix[:, j] - col_min) / (col_max - col_min)
    else:
        normalized[:, j] = 0.5

# For metrics where lower is better, invert
invert_cols = [0, 3, 4, 5, 6]  # Build time, delete, insert, search, memory
for col in invert_cols:
    normalized[:, col] = 1 - normalized[:, col]

# Create heatmap
im = ax.imshow(normalized, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)

# Set ticks
ax.set_xticks(np.arange(len(metrics)))
ax.set_yticks(np.arange(len(labels)))
ax.set_xticklabels(metrics, fontsize=11)
ax.set_yticklabels(labels, fontsize=9)

# Add text annotations with actual values
for i in range(len(labels)):
    for j in range(len(metrics)):
        val = data_matrix[i, j]
        if j == 0:  # Build time
            text = f'{val:.1f}s'
        elif j == 1:  # Throughput
            text = f'{int(val)}'
        elif j == 2:  # Recall
            text = f'{val:.1f}%'
        elif j == 3:  # Delete time
            text = f'{val:.0f}ms' if val < 1000 else f'{val/1000:.1f}s'
        elif j == 4:  # Insert time (already in seconds)
            text = f'{val:.1f}s'
        elif j == 5:  # Search time
            text = f'{val:.0f}ms'
        else:  # Memory
            text = f'{val:.0f}MB'
        
        ax.text(j, i, text, ha='center', va='center', fontsize=8,
                color='white' if normalized[i, j] < 0.3 or normalized[i, j] > 0.7 else 'black')

# Add colorbar
cbar = ax.figure.colorbar(im, ax=ax, shrink=0.8)
cbar.ax.set_ylabel('Performance (Green=Better)', rotation=-90, va='bottom', fontsize=11)

# Add grid lines to separate algorithms
for i in range(1, 5):
    ax.axhline(y=i*2-0.5, color='black', linewidth=2)

plt.title('Comprehensive Performance Heatmap\nSIFT1M (In-Distribution) vs Text2Image (Out-of-Distribution)', 
          fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/sift_vs_ood_heatmap.png', 
            dpi=150, bbox_inches='tight', facecolor='white')
print("Saved: results/sift_vs_ood_heatmap.png")

# ==================== Figure 5: Algorithm-wise comparison ====================
fig5, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

# For each algorithm, show side-by-side comparison
metrics_to_plot = [
    ('Recall@10', sift_avg_recalls, ood_avg_recalls, False),
    ('Throughput (ops/s)', sift_throughputs, ood_throughputs, False),
    ('Build Time (s)', sift_build_times, ood_build_times, True),
    ('Avg Search Time (ms)', sift_avg_search, ood_avg_search, True),
    ('Avg Memory (MB)', sift_avg_memory, ood_avg_memory, True),
]

for idx, (metric_name, sift_data, ood_data, lower_better) in enumerate(metrics_to_plot):
    ax = axes[idx]
    x = np.arange(len(algorithms))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, sift_data, width, label='SIFT1M', color='steelblue', edgecolor='black')
    bars2 = ax.bar(x + width/2, ood_data, width, label='Text2Image OOD', color='coral', edgecolor='black')
    
    ax.set_ylabel(metric_name, fontsize=10)
    ax.set_title(metric_name, fontsize=11, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(algorithms, fontsize=9, rotation=15)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add percentage change annotations
    for i, (s, o) in enumerate(zip(sift_data, ood_data)):
        if s != 0:
            pct_change = (o - s) / s * 100
            color = 'green' if (pct_change < 0 and lower_better) or (pct_change > 0 and not lower_better) else 'red'
            ypos = max(s, o) * 1.05
            ax.text(i, ypos, f'{pct_change:+.0f}%', ha='center', fontsize=8, color=color, fontweight='bold')

# Hide the last subplot
axes[5].axis('off')

# Add summary text in last subplot
summary = """
Key Observations:

1. Wolverine shows biggest performance 
   gap between SIFT and OOD datasets
   
2. DiskANN/CleANN maintain high recall
   but slower on OOD (MIPS distance)
   
3. MN-RU/HNSW actually perform better
   on OOD recall (surprising!)
   
4. Memory usage generally higher on OOD
   due to 200-dim vectors vs 128-dim

Dataset Differences:
• SIFT1M: 128-dim, L2 distance
• Text2Image: 200-dim, Inner Product
• OOD: Query/Base from different distributions
"""
axes[5].text(0.1, 0.5, summary, transform=axes[5].transAxes, fontsize=11,
             verticalalignment='center', fontfamily='sans-serif',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.suptitle('SIFT1M vs Text2Image OOD - Per-Metric Comparison\n(Percentages show change from SIFT to OOD)', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/sift_vs_ood_per_metric.png', 
            dpi=150, bbox_inches='tight', facecolor='white')
print("Saved: results/sift_vs_ood_per_metric.png")

print("\n" + "="*60)
print("All SIFT vs OOD comparison plots saved successfully!")
print("="*60)
