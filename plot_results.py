#!/usr/bin/env python3
"""
Generate benchmark result charts from LAION-400M benchmark
"""

import matplotlib.pyplot as plt
import numpy as np

# Data from laion_1m_all_v3.txt

# T2I (OOD - Text to Image) Scenario
t2i_data = {
    'Algorithm': ['MN-RU', 'Wolverine', 'HNSW', 'DiskANN', 'CleANN'],
    'Init Recall': [0.950, 0.950, 0.950, 0.609, 0.603],
    'Final Recall': [0.932, 0.953, 0.953, 0.645, 0.646],
    'Init QPS': [393, 396, 398, 1803, 1917],
    'Final QPS': [409, 229, 250, 1185, 1105],
    'Avg Del(ms)': [75.8, 47.2, 52.4, 17132.4, 17092.4],
    'Avg Ins(ms)': [321967.2, 153537.4, 154310.4, 54891.0, 53429.2],
    'Avg Dist/Ins': [4378, 5740, 5740, 548, 548],  # From log: 4392->4407, 4938->6965
}

# I2I (In-distribution) Scenario
i2i_data = {
    'Algorithm': ['MN-RU', 'Wolverine', 'HNSW', 'DiskANN', 'CleANN'],
    'Init Recall': [0.951, 0.951, 0.951, 0.874, 0.876],
    'Final Recall': [0.902, 0.940, 0.938, 0.846, 0.852],
    'Init QPS': [4878, 4978, 4246, 2593, 2779],
    'Final QPS': [1706, 1178, 617, 1930, 1132],
    'Avg Del(ms)': [85.0, 52.6, 73.2, 16109.6, 15795.4],
    'Avg Ins(ms)': [35974.0, 34226.6, 29909.0, 13078.8, 12921.6],
    'Avg Dist/Ins': [4376, 5745, 5749, 433, 433],  # From log
}

# Calculate estimated Dist/Del based on time ratio
# For DiskANN/CleANN, delete involves consolidate which has different characteristics
# For HNSW-based (mnru, wolverine, hnsw), delete is just mark (no distance computation)
def calc_dist_del(del_ms, ins_ms, dist_ins, algo):
    if algo in ['DiskANN', 'CleANN']:
        # consolidate_deletes does traverse the graph, estimate based on time ratio
        ratio = del_ms / ins_ms if ins_ms > 0 else 0
        return int(dist_ins * ratio)
    else:
        # Mark delete doesn't compute distances
        return 0

for data in [t2i_data, i2i_data]:
    data['Est Dist/Del'] = [
        calc_dist_del(data['Avg Del(ms)'][i], data['Avg Ins(ms)'][i], 
                      data['Avg Dist/Ins'][i], data['Algorithm'][i])
        for i in range(len(data['Algorithm']))
    ]

# Colors for algorithms
colors = {
    'MN-RU': '#2ecc71',      # Green
    'Wolverine': '#3498db',  # Blue
    'HNSW': '#9b59b6',       # Purple
    'DiskANN': '#e74c3c',    # Red
    'CleANN': '#f39c12',     # Orange
}

fig = plt.figure(figsize=(20, 16))

# ============================================================================
# Plot 1: Recall Comparison (T2I vs I2I)
# ============================================================================
ax1 = fig.add_subplot(2, 3, 1)
x = np.arange(len(t2i_data['Algorithm']))
width = 0.35

bars1 = ax1.bar(x - width/2, t2i_data['Final Recall'], width, label='T2I (OOD)', 
                color=[colors[a] for a in t2i_data['Algorithm']], alpha=0.7, edgecolor='black')
bars2 = ax1.bar(x + width/2, i2i_data['Final Recall'], width, label='I2I (In-dist)', 
                color=[colors[a] for a in i2i_data['Algorithm']], alpha=1.0, edgecolor='black')

ax1.set_ylabel('Final Recall', fontsize=12)
ax1.set_title('Final Recall by Algorithm', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(t2i_data['Algorithm'], fontsize=11)
ax1.legend(loc='lower right')
ax1.set_ylim(0.5, 1.0)
ax1.axhline(y=0.95, color='red', linestyle='--', alpha=0.5, label='95% target')
ax1.grid(axis='y', alpha=0.3)

# Add value labels
for bar in bars1:
    height = bar.get_height()
    ax1.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
for bar in bars2:
    height = bar.get_height()
    ax1.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)

# ============================================================================
# Plot 2: QPS Comparison
# ============================================================================
ax2 = fig.add_subplot(2, 3, 2)
bars1 = ax2.bar(x - width/2, t2i_data['Final QPS'], width, label='T2I (OOD)', 
                color=[colors[a] for a in t2i_data['Algorithm']], alpha=0.7, edgecolor='black')
bars2 = ax2.bar(x + width/2, i2i_data['Final QPS'], width, label='I2I (In-dist)', 
                color=[colors[a] for a in i2i_data['Algorithm']], alpha=1.0, edgecolor='black')

ax2.set_ylabel('Final QPS', fontsize=12)
ax2.set_title('Final Query Performance (QPS)', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(t2i_data['Algorithm'], fontsize=11)
ax2.legend(loc='upper right')
ax2.grid(axis='y', alpha=0.3)

for bar in bars1:
    height = bar.get_height()
    ax2.annotate(f'{int(height)}', xy=(bar.get_x() + bar.get_width()/2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
for bar in bars2:
    height = bar.get_height()
    ax2.annotate(f'{int(height)}', xy=(bar.get_x() + bar.get_width()/2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)

# ============================================================================
# Plot 3: Insert Time (log scale)
# ============================================================================
ax3 = fig.add_subplot(2, 3, 3)
bars1 = ax3.bar(x - width/2, t2i_data['Avg Ins(ms)'], width, label='T2I (OOD)', 
                color=[colors[a] for a in t2i_data['Algorithm']], alpha=0.7, edgecolor='black')
bars2 = ax3.bar(x + width/2, i2i_data['Avg Ins(ms)'], width, label='I2I (In-dist)', 
                color=[colors[a] for a in i2i_data['Algorithm']], alpha=1.0, edgecolor='black')

ax3.set_ylabel('Avg Insert Time (ms) - Log Scale', fontsize=12)
ax3.set_title('Average Insert Time per Cycle (100K vectors)', fontsize=14, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(t2i_data['Algorithm'], fontsize=11)
ax3.legend(loc='upper right')
ax3.set_yscale('log')
ax3.grid(axis='y', alpha=0.3)

# ============================================================================
# Plot 4: Delete Time (log scale)
# ============================================================================
ax4 = fig.add_subplot(2, 3, 4)
bars1 = ax4.bar(x - width/2, t2i_data['Avg Del(ms)'], width, label='T2I (OOD)', 
                color=[colors[a] for a in t2i_data['Algorithm']], alpha=0.7, edgecolor='black')
bars2 = ax4.bar(x + width/2, i2i_data['Avg Del(ms)'], width, label='I2I (In-dist)', 
                color=[colors[a] for a in i2i_data['Algorithm']], alpha=1.0, edgecolor='black')

ax4.set_ylabel('Avg Delete Time (ms) - Log Scale', fontsize=12)
ax4.set_title('Average Delete Time per Cycle (100K vectors)', fontsize=14, fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(t2i_data['Algorithm'], fontsize=11)
ax4.legend(loc='upper left')
ax4.set_yscale('log')
ax4.grid(axis='y', alpha=0.3)

# ============================================================================
# Plot 5: Distance Computations per Insert
# ============================================================================
ax5 = fig.add_subplot(2, 3, 5)
bars1 = ax5.bar(x - width/2, t2i_data['Avg Dist/Ins'], width, label='T2I (OOD)', 
                color=[colors[a] for a in t2i_data['Algorithm']], alpha=0.7, edgecolor='black')
bars2 = ax5.bar(x + width/2, i2i_data['Avg Dist/Ins'], width, label='I2I (In-dist)', 
                color=[colors[a] for a in i2i_data['Algorithm']], alpha=1.0, edgecolor='black')

ax5.set_ylabel('Avg Distance Computations / Insert', fontsize=12)
ax5.set_title('Distance Computations per Insert Operation', fontsize=14, fontweight='bold')
ax5.set_xticks(x)
ax5.set_xticklabels(t2i_data['Algorithm'], fontsize=11)
ax5.legend(loc='upper right')
ax5.grid(axis='y', alpha=0.3)

for bar in bars1:
    height = bar.get_height()
    ax5.annotate(f'{int(height)}', xy=(bar.get_x() + bar.get_width()/2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
for bar in bars2:
    height = bar.get_height()
    ax5.annotate(f'{int(height)}', xy=(bar.get_x() + bar.get_width()/2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)

# ============================================================================
# Plot 6: Estimated Distance Computations per Delete
# ============================================================================
ax6 = fig.add_subplot(2, 3, 6)
bars1 = ax6.bar(x - width/2, t2i_data['Est Dist/Del'], width, label='T2I (OOD)', 
                color=[colors[a] for a in t2i_data['Algorithm']], alpha=0.7, edgecolor='black')
bars2 = ax6.bar(x + width/2, i2i_data['Est Dist/Del'], width, label='I2I (In-dist)', 
                color=[colors[a] for a in i2i_data['Algorithm']], alpha=1.0, edgecolor='black')

ax6.set_ylabel('Est. Distance Computations / Delete', fontsize=12)
ax6.set_title('Estimated Distance Computations per Delete\n(DiskANN/CleANN: time-ratio based)', fontsize=14, fontweight='bold')
ax6.set_xticks(x)
ax6.set_xticklabels(t2i_data['Algorithm'], fontsize=11)
ax6.legend(loc='upper right')
ax6.grid(axis='y', alpha=0.3)

for bar in bars1:
    height = bar.get_height()
    if height > 0:
        ax6.annotate(f'{int(height)}', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
for bar in bars2:
    height = bar.get_height()
    if height > 0:
        ax6.annotate(f'{int(height)}', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.suptitle('LAION-400M Dynamic Update Benchmark Results\n(1M initial vectors, 100K updates/cycle, 5 cycles)', 
             fontsize=16, fontweight='bold', y=1.02)
plt.savefig('/workspace/vector-update-benchmark/laion_benchmark_results.png', dpi=150, bbox_inches='tight')
print("Chart saved to: /workspace/vector-update-benchmark/laion_benchmark_results.png")

# ============================================================================
# Create Summary Table
# ============================================================================
print("\n" + "="*100)
print("LAION-400M BENCHMARK SUMMARY (1M vectors, 100K updates/cycle, 5 cycles)")
print("="*100)

print("\n📊 T2I Scenario (OOD - Text queries on Image index)")
print("-"*100)
print(f"{'Algorithm':<12} {'Init Recall':>12} {'Final Recall':>13} {'Init QPS':>10} {'Final QPS':>10} {'Del(ms)':>12} {'Ins(ms)':>12} {'Dist/Ins':>10} {'Est Dist/Del':>12}")
print("-"*100)
for i, algo in enumerate(t2i_data['Algorithm']):
    print(f"{algo:<12} {t2i_data['Init Recall'][i]:>12.3f} {t2i_data['Final Recall'][i]:>13.3f} "
          f"{t2i_data['Init QPS'][i]:>10} {t2i_data['Final QPS'][i]:>10} "
          f"{t2i_data['Avg Del(ms)'][i]:>12.1f} {t2i_data['Avg Ins(ms)'][i]:>12.1f} "
          f"{t2i_data['Avg Dist/Ins'][i]:>10} {t2i_data['Est Dist/Del'][i]:>12}")

print("\n📊 I2I Scenario (In-distribution - Image queries on Image index)")
print("-"*100)
print(f"{'Algorithm':<12} {'Init Recall':>12} {'Final Recall':>13} {'Init QPS':>10} {'Final QPS':>10} {'Del(ms)':>12} {'Ins(ms)':>12} {'Dist/Ins':>10} {'Est Dist/Del':>12}")
print("-"*100)
for i, algo in enumerate(i2i_data['Algorithm']):
    print(f"{algo:<12} {i2i_data['Init Recall'][i]:>12.3f} {i2i_data['Final Recall'][i]:>13.3f} "
          f"{i2i_data['Init QPS'][i]:>10} {i2i_data['Final QPS'][i]:>10} "
          f"{i2i_data['Avg Del(ms)'][i]:>12.1f} {i2i_data['Avg Ins(ms)'][i]:>12.1f} "
          f"{i2i_data['Avg Dist/Ins'][i]:>10} {i2i_data['Est Dist/Del'][i]:>12}")

print("\n" + "="*100)
print("Key Observations:")
print("="*100)
print("""
1. Recall Performance:
   - T2I (OOD): HNSW/Wolverine maintain ~95% recall; DiskANN/CleANN struggle at ~65%
   - I2I (In-dist): All algorithms achieve higher recall; Wolverine/HNSW best at ~94%

2. Insert Performance:
   - DiskANN/CleANN: Fastest insert (~54s T2I, ~13s I2I) but with consolidate overhead
   - MN-RU: Slowest insert (~322s T2I, ~36s I2I)
   - HNSW/Wolverine: Middle ground (~154s T2I, ~30s I2I)

3. Delete Performance:
   - HNSW-based (MN-RU, Wolverine, HNSW): Very fast mark-delete (~50-85ms)
   - DiskANN/CleANN: Slow due to consolidate_deletes (~15-17s)

4. Distance Computations:
   - HNSW/Wolverine: ~5700-5900 dist/insert (graph traversal)
   - MN-RU: ~4400 dist/insert (optimized)
   - DiskANN/CleANN: ~430-550 dist/insert (different algorithm)
""")
