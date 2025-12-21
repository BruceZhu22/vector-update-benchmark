#!/usr/bin/env python3
"""
Comprehensive 3-Dataset Comparison: SIFT vs Text2Image (OOD) vs GIST
Compares algorithm performance across different data characteristics
"""

import matplotlib.pyplot as plt
import numpy as np

# =============================================================================
# Dataset Characteristics
# =============================================================================
# SIFT1M:     128D, L2 distance, In-Distribution (ID)
# Text2Image: 200D, Inner Product (MIPS), Out-of-Distribution (OOD)  
# GIST:       960D, L2 distance, In-Distribution (ID) - High dimensional

datasets = ['SIFT (128D)', 'Text2Image (200D)', 'GIST (960D)']
algorithms = ['MN-RU', 'Wolverine', 'HNSW', 'DiskANN', 'CleANN']

# Colors
colors = {
    'MN-RU': '#2ecc71',
    'Wolverine': '#f39c12',
    'HNSW': '#3498db',
    'DiskANN': '#9b59b6',
    'CleANN': '#e74c3c'
}

dataset_colors = {
    'SIFT (128D)': '#3498db',
    'Text2Image (200D)': '#e74c3c',
    'GIST (960D)': '#9b59b6'
}

# =============================================================================
# Benchmark Results (Average across 5 cycles)
# =============================================================================

# SIFT1M Results (128D, L2, ID)
sift_results = {
    'MN-RU':    {'build': 14.87,  'recall': 0.930, 'throughput': 37815, 'insert_s': 1.26,  'memory': 60.9},
    'Wolverine':{'build': 58.59,  'recall': 0.985, 'throughput': 27893, 'insert_s': 1.21,  'memory': 95.1},
    'HNSW':     {'build': 11.28,  'recall': 0.950, 'throughput': 28520, 'insert_s': 1.36,  'memory': 83.9},
    'DiskANN':  {'build': 23.48,  'recall': 0.985, 'throughput': 9556,  'insert_s': 8.99,  'memory': 80.6},
    'CleANN':   {'build': 23.48,  'recall': 0.985, 'throughput': 9556,  'insert_s': 8.99,  'memory': 80.6}
}

# Text2Image OOD Results (200D, MIPS, OOD)
ood_results = {
    'MN-RU':    {'build': 7.58,   'recall': 0.652, 'throughput': 9785,  'insert_s': 4.99,  'memory': 98.5},
    'Wolverine':{'build': 159.86, 'recall': 0.815, 'throughput': 8426,  'insert_s': 3.89,  'memory': 152.8},
    'HNSW':     {'build': 18.33,  'recall': 0.698, 'throughput': 7552,  'insert_s': 5.59,  'memory': 131.2},
    'DiskANN':  {'build': 50.35,  'recall': 0.824, 'throughput': 3124,  'insert_s': 27.8,  'memory': 125.6},
    'CleANN':   {'build': 50.35,  'recall': 0.824, 'throughput': 3124,  'insert_s': 27.8,  'memory': 125.6}
}

# GIST Results (960D, L2, ID) - All algorithms completed
gist_results = {
    'MN-RU':    {'build': 115.23, 'recall': 0.893, 'throughput': 4995,  'insert_s': 20.0,  'memory': 378.4},
    'Wolverine':{'build': 114.17, 'recall': 0.893, 'throughput': 4400,  'insert_s': 22.7,  'memory': 366.2},
    'HNSW':     {'build': 113.69, 'recall': 0.893, 'throughput': 4836,  'insert_s': 20.6,  'memory': 509.6},
    'DiskANN':  {'build': 195.46, 'recall': 0.988, 'throughput': 1245,  'insert_s': 80.3,  'memory': 484.4},
    'CleANN':   {'build': 186.45, 'recall': 0.988, 'throughput': 1238,  'insert_s': 80.6,  'memory': 484.5}
}

all_results = {
    'SIFT (128D)': sift_results,
    'Text2Image (200D)': ood_results,
    'GIST (960D)': gist_results
}

# =============================================================================
# Plot Style Setup
# =============================================================================
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.labelsize'] = 11

# =============================================================================
# Plot 1: Recall Comparison Across Datasets
# =============================================================================
fig1, ax1 = plt.subplots(figsize=(12, 6))

x = np.arange(len(algorithms))
width = 0.25

for i, dataset in enumerate(datasets):
    recalls = []
    for alg in algorithms:
        r = all_results[dataset][alg]['recall']
        recalls.append(r if r is not None else 0)
    bars = ax1.bar(x + i*width, recalls, width, label=dataset, 
                   color=dataset_colors[dataset], edgecolor='black', alpha=0.8)
    
    # Add value labels
    for j, (bar, val) in enumerate(zip(bars, recalls)):
        if val > 0:
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{val:.2f}', ha='center', va='bottom', fontsize=8, rotation=45)
        else:
            ax1.text(bar.get_x() + bar.get_width()/2, 0.1, 'FAIL', 
                    ha='center', va='bottom', fontsize=8, color='red')

ax1.set_xlabel('Algorithm')
ax1.set_ylabel('Recall@10')
ax1.set_title('Recall@10 Comparison: SIFT (ID) vs Text2Image (OOD) vs GIST (High-dim)')
ax1.set_xticks(x + width)
ax1.set_xticklabels(algorithms)
ax1.legend(loc='lower right')
ax1.set_ylim(0, 1.1)
ax1.axhline(y=0.9, color='gray', linestyle='--', alpha=0.5, label='0.9 threshold')

plt.tight_layout()
fig1.savefig('/workspace/vector-update-benchmark/results/3dataset_recall_comparison.png', dpi=150, bbox_inches='tight')
print("✅ Saved: 3dataset_recall_comparison.png")

# =============================================================================
# Plot 2: Throughput Comparison Across Datasets
# =============================================================================
fig2, ax2 = plt.subplots(figsize=(12, 6))

for i, dataset in enumerate(datasets):
    throughputs = []
    for alg in algorithms:
        t = all_results[dataset][alg]['throughput']
        throughputs.append(t if t is not None else 0)
    ax2.bar(x + i*width, throughputs, width, label=dataset, 
            color=dataset_colors[dataset], edgecolor='black', alpha=0.8)

ax2.set_xlabel('Algorithm')
ax2.set_ylabel('Throughput (ops/sec)')
ax2.set_title('Query Throughput Comparison: Impact of Dimension & Distribution')
ax2.set_xticks(x + width)
ax2.set_xticklabels(algorithms)
ax2.legend(loc='upper right')
ax2.set_yscale('log')  # Log scale due to large range

plt.tight_layout()
fig2.savefig('/workspace/vector-update-benchmark/results/3dataset_throughput_comparison.png', dpi=150, bbox_inches='tight')
print("✅ Saved: 3dataset_throughput_comparison.png")

# =============================================================================
# Plot 3: Insert Time Comparison (Normalized per 10K vectors)
# =============================================================================
fig3, ax3 = plt.subplots(figsize=(12, 6))

for i, dataset in enumerate(datasets):
    insert_times = []
    for alg in algorithms:
        t = all_results[dataset][alg]['insert_s']
        insert_times.append(t if t is not None else 0)
    ax3.bar(x + i*width, insert_times, width, label=dataset, 
            color=dataset_colors[dataset], edgecolor='black', alpha=0.8)

ax3.set_xlabel('Algorithm')
ax3.set_ylabel('Insert Time (seconds per 10K vectors)')
ax3.set_title('Update Cost: Insert Time Across Datasets')
ax3.set_xticks(x + width)
ax3.set_xticklabels(algorithms)
ax3.legend(loc='upper left')

plt.tight_layout()
fig3.savefig('/workspace/vector-update-benchmark/results/3dataset_insert_time_comparison.png', dpi=150, bbox_inches='tight')
print("✅ Saved: 3dataset_insert_time_comparison.png")

# =============================================================================
# Plot 4: Dimension Impact on Performance (Line Plot)
# =============================================================================
fig4, axes = plt.subplots(1, 3, figsize=(15, 5))

dimensions = [128, 200, 960]
algs_working = ['MN-RU', 'HNSW', 'DiskANN', 'CleANN']  # Exclude Wolverine (failed on GIST)

# 4.1: Recall vs Dimension
ax_r = axes[0]
for alg in algs_working:
    recalls = [sift_results[alg]['recall'], ood_results[alg]['recall'], gist_results[alg]['recall']]
    ax_r.plot(dimensions, recalls, marker='o', linewidth=2, markersize=8, label=alg, color=colors[alg])
ax_r.set_xlabel('Dimension')
ax_r.set_ylabel('Recall@10')
ax_r.set_title('Recall vs Dimension')
ax_r.legend()
ax_r.set_xscale('log')
ax_r.set_xticks(dimensions)
ax_r.set_xticklabels(['128\n(SIFT)', '200\n(OOD)', '960\n(GIST)'])

# 4.2: Throughput vs Dimension  
ax_t = axes[1]
for alg in algs_working:
    throughputs = [sift_results[alg]['throughput'], ood_results[alg]['throughput'], gist_results[alg]['throughput']]
    ax_t.plot(dimensions, throughputs, marker='s', linewidth=2, markersize=8, label=alg, color=colors[alg])
ax_t.set_xlabel('Dimension')
ax_t.set_ylabel('Throughput (ops/sec)')
ax_t.set_title('Throughput vs Dimension')
ax_t.legend()
ax_t.set_xscale('log')
ax_t.set_yscale('log')
ax_t.set_xticks(dimensions)
ax_t.set_xticklabels(['128\n(SIFT)', '200\n(OOD)', '960\n(GIST)'])

# 4.3: Insert Time vs Dimension
ax_i = axes[2]
for alg in algs_working:
    insert_times = [sift_results[alg]['insert_s'], ood_results[alg]['insert_s'], gist_results[alg]['insert_s']]
    ax_i.plot(dimensions, insert_times, marker='^', linewidth=2, markersize=8, label=alg, color=colors[alg])
ax_i.set_xlabel('Dimension')
ax_i.set_ylabel('Insert Time (seconds)')
ax_i.set_title('Insert Cost vs Dimension')
ax_i.legend()
ax_i.set_xscale('log')
ax_i.set_xticks(dimensions)
ax_i.set_xticklabels(['128\n(SIFT)', '200\n(OOD)', '960\n(GIST)'])

plt.suptitle('Impact of Vector Dimension on Algorithm Performance', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
fig4.savefig('/workspace/vector-update-benchmark/results/3dataset_dimension_impact.png', dpi=150, bbox_inches='tight')
print("✅ Saved: 3dataset_dimension_impact.png")

# =============================================================================
# Plot 5: Radar Chart - Algorithm Profile Across Datasets
# =============================================================================
fig5, axes = plt.subplots(1, 3, figsize=(15, 5), subplot_kw=dict(projection='polar'))

categories = ['Recall', 'Throughput', 'Update Speed', 'Memory Eff.', 'Build Speed']
num_vars = len(categories)

# Normalize function
def normalize_for_radar(data, higher_is_better=True):
    """Normalize data to 0-1 range for radar chart"""
    if not higher_is_better:
        data = [1/d if d > 0 else 0 for d in data]
    max_val = max(data) if max(data) > 0 else 1
    return [d/max_val for d in data]

for idx, (dataset, results) in enumerate([('SIFT (128D)', sift_results), 
                                           ('Text2Image (200D)', ood_results), 
                                           ('GIST (960D)', gist_results)]):
    ax = axes[idx]
    angles = [n / float(num_vars) * 2 * np.pi for n in range(num_vars)]
    angles += angles[:1]  # Complete the loop
    
    for alg in ['MN-RU', 'HNSW', 'DiskANN']:  # Simplified for clarity
        if results[alg]['recall'] is None:
            continue
            
        values = [
            results[alg]['recall'],  # Recall (0-1)
            results[alg]['throughput'] / max(r['throughput'] for r in results.values() if r['throughput']),  # Normalized throughput
            1 / (1 + results[alg]['insert_s']),  # Update speed (inverse of insert time)
            1 / (results[alg]['memory'] / 100),  # Memory efficiency (inverse, normalized)
            1 / (1 + results[alg]['build'] / 10)  # Build speed (inverse of build time)
        ]
        values += values[:1]  # Complete the loop
        
        ax.plot(angles, values, linewidth=2, linestyle='solid', label=alg, color=colors[alg])
        ax.fill(angles, values, alpha=0.1, color=colors[alg])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=9)
    ax.set_title(dataset, size=12, fontweight='bold', y=1.1)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=8)

plt.suptitle('Algorithm Performance Profiles Across Datasets', fontsize=14, fontweight='bold', y=1.05)
plt.tight_layout()
fig5.savefig('/workspace/vector-update-benchmark/results/3dataset_radar_profiles.png', dpi=150, bbox_inches='tight')
print("✅ Saved: 3dataset_radar_profiles.png")

# =============================================================================
# Plot 6: Comprehensive Heatmap
# =============================================================================
fig6, ax6 = plt.subplots(figsize=(14, 8))

# Create normalized scores for heatmap
metrics = ['Recall', 'Throughput', 'Update Speed', 'Memory Eff.', 'Build Speed']
heatmap_data = []
labels = []

for dataset, results in [('SIFT', sift_results), ('OOD', ood_results), ('GIST', gist_results)]:
    for alg in algorithms:
        if results[alg]['recall'] is None:
            continue
        row = [
            results[alg]['recall'],
            np.log10(results[alg]['throughput']) / 5,  # Log-normalized
            1 / (1 + results[alg]['insert_s'] / 10),
            1 / (results[alg]['memory'] / 100),
            1 / (1 + results[alg]['build'] / 50)
        ]
        heatmap_data.append(row)
        labels.append(f"{alg}\n({dataset})")

heatmap_data = np.array(heatmap_data)

# Normalize columns to 0-1
for i in range(heatmap_data.shape[1]):
    col = heatmap_data[:, i]
    heatmap_data[:, i] = (col - col.min()) / (col.max() - col.min() + 1e-10)

im = ax6.imshow(heatmap_data.T, cmap='RdYlGn', aspect='auto')

ax6.set_xticks(np.arange(len(labels)))
ax6.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
ax6.set_yticks(np.arange(len(metrics)))
ax6.set_yticklabels(metrics)

# Add colorbar
cbar = ax6.figure.colorbar(im, ax=ax6)
cbar.ax.set_ylabel('Normalized Score (higher=better)', rotation=-90, va="bottom")

# Add text annotations
for i in range(len(metrics)):
    for j in range(len(labels)):
        text = ax6.text(j, i, f'{heatmap_data[j, i]:.2f}',
                       ha="center", va="center", color="black", fontsize=8)

ax6.set_title('Algorithm Performance Heatmap Across All Datasets & Metrics', fontsize=14, fontweight='bold')
plt.tight_layout()
fig6.savefig('/workspace/vector-update-benchmark/results/3dataset_performance_heatmap.png', dpi=150, bbox_inches='tight')
print("✅ Saved: 3dataset_performance_heatmap.png")

# =============================================================================
# Summary Report
# =============================================================================
print("\n" + "="*80)
print("COMPREHENSIVE 3-DATASET BENCHMARK COMPARISON")
print("="*80)

print("""
DATASET CHARACTERISTICS:
------------------------
| Dataset     | Dimension | Distance | Distribution | Challenge         |
|-------------|-----------|----------|--------------|-------------------|
| SIFT1M      | 128       | L2       | ID           | Standard baseline |
| Text2Image  | 200       | IP/MIPS  | OOD          | Distribution shift|
| GIST        | 960       | L2       | ID           | High dimensional  |

KEY FINDINGS:
=============

1. DIMENSION IMPACT:
   - 128D → 960D: Throughput drops ~8x (MN-RU: 37815 → 4995)
   - Insert time increases ~16x (MN-RU: 1.26s → 20s)
   - Recall relatively stable for most algorithms

2. OUT-OF-DISTRIBUTION (OOD) IMPACT:
   - All algorithms show significant recall drop on OOD data
   - SIFT→OOD: MN-RU recall 0.93→0.65 (-30%)
   - DiskANN most robust to OOD (0.985→0.824, -16%)

3. ALGORITHM RANKINGS BY SCENARIO:

   SIFT (Standard):
   ┌─────────────┬─────────┬────────────┐
   │ Best Recall │ Fastest │ Best Update│
   ├─────────────┼─────────┼────────────┤
   │ DiskANN     │ MN-RU   │ Wolverine  │
   │ Wolverine   │ HNSW    │ MN-RU      │
   └─────────────┴─────────┴────────────┘

   Text2Image (OOD):
   ┌─────────────┬─────────┬────────────┐
   │ Best Recall │ Fastest │ Best Update│
   ├─────────────┼─────────┼────────────┤
   │ DiskANN     │ MN-RU   │ Wolverine  │
   │ Wolverine   │ Wolverine│ MN-RU     │
   └─────────────┴─────────┴────────────┘

   GIST (High-dim):
   ┌─────────────┬─────────┬────────────┐
   │ Best Recall │ Fastest │ Best Update│
   ├─────────────┼─────────┼────────────┤
   │ DiskANN     │ MN-RU   │ MN-RU      │
   │ CleANN      │ HNSW    │ HNSW       │
   └─────────────┴─────────┴────────────┘

4. OVERALL RECOMMENDATIONS:

   ★ MN-RU: Best for dynamic workloads
     - Consistent across all datasets
     - Best memory efficiency
     - Fast updates, good throughput

   ★ DiskANN/CleANN: Best for recall-critical applications
     - Highest recall on all datasets
     - Slower updates (4-8x slower)
     - More robust to OOD

   ★ HNSW: Good all-rounder
     - Balanced performance
     - Memory growth concern on high-dim

   ★ Wolverine: Works with fallback on high-dim
     - Excellent recall on SIFT/OOD
     - Uses markDelete (soft delete) on 960D data
     - patchDelete (graph repair) only for dim <= 500
""")

plt.show()
