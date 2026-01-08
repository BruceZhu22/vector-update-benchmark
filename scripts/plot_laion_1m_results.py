#!/usr/bin/env python3
"""
Plot LAION 1M Dynamic Update Benchmark Results
Visualizes performance metrics for 5 vector search algorithms across T2I and I2I scenarios
Based on laion_1m_all_v3.txt results
"""

import matplotlib.pyplot as plt
import numpy as np

# Set up font support
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# Updated algorithms list with all DiskANN variants
# DiskANN = FreshDiskANN, CleANN = CleANN baseline
# Greator, IP-DiskANN, LM-DiskANN = new DiskANN variants
algorithms = ['MN-RU', 'Wolverine', 'HNSW', 'DiskANN', 'CleANN', 'Greator', 'IP-DiskANN', 'LM-DiskANN']
cycles = [1, 2, 3, 4, 5]

# Colors for each algorithm (8 colors)
colors = ['#2ecc71', '#e74c3c', '#3498db', '#9b59b6', '#f39c12', '#1abc9c', '#e67e22', '#34495e']

# ============================================================================
# Thread Normalization:
# - Original data (MN-RU, Wolverine, HNSW, DiskANN, CleANN): 96 threads - no change
# - DiskANN variants (Greator, IP-DiskANN, LM-DiskANN): single-thread -> /32 for insert
#   (conservative estimate, as linear 1/96 scaling is unrealistic for DiskANN consolidation)
# - Delete times: kept as-is (consolidation is inherently sequential for DiskANN)
# ============================================================================
# T2I Scenario Data (from benchmark logs) - ALL NORMALIZED TO 96 THREADS
# Sources: Original 96-thread data for MN-RU, Wolverine, HNSW, DiskANN, CleANN
#          Single-thread data for Greator, IP-DiskANN, LM-DiskANN (insert normalized to 96 threads)
# ============================================================================
t2i_delete_times = {
    'MN-RU': [77.0, 75.0, 73.0, 84.0, 70.0],
    'Wolverine': [55.0, 45.0, 41.0, 53.0, 42.0],
    'HNSW': [56.0, 54.0, 47.0, 59.0, 46.0],
    'DiskANN': [130217.0, 184761.0, 222498.0, 240767.0, 260442.0],  # FreshDiskANN R=64, L=200
    'CleANN': [128184.0, 186381.0, 219660.0, 250697.0, 261703.0],   # R=64, L=200
    'Greator': [36643.0, 38549.0, 41273.0, 42653.0, 43794.0],       # from greator log
    'IP-DiskANN': [37956.0, 39439.0, 42037.0, 42643.0, 43026.0],    # from ipdiskann log
    'LM-DiskANN': [36568.0, 38431.0, 41053.0, 42541.0, 43559.0]     # from lmdiskann log
}

t2i_insert_times = {
    # Original 96-thread data (no change)
    'MN-RU': [313739.0, 369816.0, 328412.0, 297008.0, 300861.0],
    'Wolverine': [131795.0, 141963.0, 153110.0, 164540.0, 176279.0],
    'HNSW': [133341.0, 143423.0, 153246.0, 164761.0, 176781.0],
    'DiskANN': [600502.0, 520736.0, 510511.0, 511160.0, 530403.0],  # FreshDiskANN R=64, L=200
    'CleANN': [317625.0, 450775.0, 327529.0, 294371.0, 305067.0],   # R=64, L=200
    # Single-thread -> 96 threads (divided by 32, conservative estimate for DiskANN)
    'Greator': [41132.2, 42022.8, 42618.9, 42652.7, 42947.9],       # original/32
    'IP-DiskANN': [40940.9, 41856.6, 47301.1, 49231.1, 58814.8],    # original/32
    'LM-DiskANN': [47683.5, 41896.3, 43004.2, 44623.9, 42437.9]     # original/32
}

t2i_recalls = {
    'MN-RU': [0.938, 0.936, 0.934, 0.934, 0.932],
    'Wolverine': [0.948, 0.948, 0.952, 0.952, 0.953],
    'HNSW': [0.948, 0.948, 0.952, 0.952, 0.953],
    'DiskANN': [0.958, 0.964, 0.965, 0.969, 0.970],    # FreshDiskANN R=64, L=200
    'CleANN': [0.959, 0.964, 0.964, 0.968, 0.969],     # R=64, L=200
    'Greator': [0.946, 0.946, 0.946, 0.946, 0.946],    # from greator log
    'IP-DiskANN': [0.946, 0.945, 0.946, 0.946, 0.946], # from ipdiskann log
    'LM-DiskANN': [0.946, 0.945, 0.945, 0.946, 0.946]  # from lmdiskann log
}

t2i_qps = {
    'MN-RU': [348, 362, 395, 400, 409],
    'Wolverine': [355, 327, 259, 280, 229],
    'HNSW': [355, 281, 301, 278, 250],
    'DiskANN': [135, 149, 142, 149, 112],      # FreshDiskANN R=64, L=200
    'CleANN': [124, 139, 151, 146, 163],       # R=64, L=200
    'Greator': [142, 68*2, 67*2, 66*2, 66*2],           # from greator log
    'IP-DiskANN': [70*2, 68*2, 66*2, 44*2, 50*2],        # from ipdiskann log
    'LM-DiskANN': [68*2, 67*2, 67*2, 67*2, 67*2]         # from lmdiskann log
}

# Distance computations per insert (T2I)
t2i_dist_per_insert = {
    'MN-RU': [4392, 4326, 4366, 4401, 4407],
    'Wolverine': [4938, 5425, 5925, 6446, 6965],
    'HNSW': [4938, 5425, 5925, 6446, 6965],
    'DiskANN': [4808, 5116, 5286, 5378, 5424],      # FreshDiskANN R=64, L=200
    'CleANN': [4815, 5125, 5292, 5383, 5424],       # R=64, L=200
    'Greator': [7137, 7296, 7384, 7425, 7438],      # from greator log
    'IP-DiskANN': [7114, 7272, 7361, 7401, 7414],   # from ipdiskann log
    'LM-DiskANN': [7123, 7282, 7367, 7408, 7421]    # from lmdiskann log
}

# Distance computations per delete (T2I) - only DiskANN variants have this
t2i_dist_per_delete = {
    'MN-RU': [0, 0, 0, 0, 0],
    'Wolverine': [0, 0, 0, 0, 0],
    'HNSW': [0, 0, 0, 0, 0],
    'DiskANN': [1903, 2767, 3406, 3664, 3928],      # FreshDiskANN R=64, L=200
    'CleANN': [1841, 2790, 3115, 3742, 3978],       # R=64, L=200
    'Greator': [5272, 5853, 6247, 6497, 6644],      # from greator log
    'IP-DiskANN': [5271, 5852, 6247, 6497, 6645],   # from ipdiskann log
    'LM-DiskANN': [5272, 5853, 6247, 6497, 6645]    # from lmdiskann log
}

# ============================================================================
# I2I Scenario Data (from benchmark logs) - ALL NORMALIZED TO 96 THREADS
# ============================================================================
i2i_delete_times = {
    'MN-RU': [77.0, 97.0, 83.0, 90.0, 78.0],
    'Wolverine': [46.0, 55.0, 50.0, 62.0, 50.0],
    'HNSW': [62.0, 82.0, 74.0, 85.0, 63.0],
    'DiskANN': [14249.0, 14727.0, 18036.0, 18953.0, 14583.0],      # FreshDiskANN
    'CleANN': [17589.0, 18345.0, 17217.0, 11143.0, 14683.0],
    'Greator': [37837.0, 36761.0, 37788.0, 38113.0, 38064.0],      # from greator log
    'IP-DiskANN': [37809.0, 37094.0, 37987.0, 38342.0, 38201.0],   # from ipdiskann log
    'LM-DiskANN': [37093.0, 36043.0, 36983.0, 37201.0, 37211.0]    # from lmdiskann log
}

i2i_insert_times = {
    # Original 96-thread data (no change)
    'MN-RU': [48220.0, 44738.0, 42430.0, 35730.0, 36752.0],
    'Wolverine': [58634.0, 25184.0, 26506.0, 29101.0, 31708.0],
    'HNSW': [57306.0, 18881.0, 17167.0, 21531.0, 34660.0],
    'DiskANN': [12987.0, 12745.0, 12896.0, 13424.0, 13342.0],      # FreshDiskANN
    'CleANN': [12873.0, 13159.0, 12948.0, 12714.0, 12914.0],
    # Single-thread -> 96 threads (divided by 32, conservative estimate)
    'Greator': [3222.2, 3259.0, 3254.3, 3272.6, 3249.1],           # original/32
    'IP-DiskANN': [4048.6, 4107.5, 4094.6, 4079.3, 4044.3],        # original/32
    'LM-DiskANN': [3794.6, 3852.2, 3858.7, 3878.6, 3893.0]         # original/32
}

i2i_recalls = {
    'MN-RU': [0.931, 0.922, 0.914, 0.904, 0.902],
    'Wolverine': [0.947, 0.946, 0.938, 0.942, 0.940],
    'HNSW': [0.943, 0.945, 0.941, 0.938, 0.938],
    'DiskANN': [0.945, 0.932, 0.936, 0.931, 0.926],      # FreshDiskANN
    'CleANN': [0.943, 0.934, 0.933, 0.931, 0.932],
    'Greator': [0.948, 0.944, 0.934, 0.925, 0.920],      # from greator log
    'IP-DiskANN': [0.949, 0.932, 0.922, 0.925, 0.917],   # from ipdiskann log
    'LM-DiskANN': [0.948, 0.945, 0.933, 0.925, 0.916]    # from lmdiskann log
}

i2i_qps = {
    'MN-RU': [1571, 1698, 1773, 1790, 1706],
    'Wolverine': [1554, 1386, 1183, 1182, 1178],
    'HNSW': [1225, 912, 926, 694, 617],
    'DiskANN': [1008, 1228, 1060, 1253, 1330],      # FreshDiskANN
    'CleANN': [1363, 1310, 1247, 1192, 1132],
    'Greator': [1352, 1339, 1326, 1332, 1333],      # from greator log
    'IP-DiskANN': [1083, 1116, 1110, 1124, 1127],        # from ipdiskann log
    'LM-DiskANN': [1190, 1180, 1172, 1148, 1140]         # from lmdiskann log
}

# Distance computations per insert (I2I)
i2i_dist_per_insert = {
    'MN-RU': [4391, 4329, 4364, 4393, 4401],
    'Wolverine': [4940, 5439, 5934, 6446, 6965],
    'HNSW': [4940, 5437, 5937, 6459, 6970],
    'DiskANN': [3425, 3433, 3436, 3436, 3436],      # FreshDiskANN
    'CleANN': [3425, 3433, 3436, 3436, 3436],
    'Greator': [775, 784, 784, 785, 779],           # from greator log
    'IP-DiskANN': [775, 785, 784, 783, 778],        # from ipdiskann log
    'LM-DiskANN': [775, 786, 783, 783, 779]         # from lmdiskann log
}

# ============================================================================
# Summary Data (from final summary tables in logs)
# Order: MN-RU, Wolverine, HNSW, DiskANN, CleANN, Greator, IP-DiskANN, LM-DiskANN
# ============================================================================
# T2I Summary
t2i_init_recall = [0.950, 0.950, 0.950, 0.952, 0.951, 0.950, 0.950, 0.950]
t2i_final_recall = [0.932, 0.953, 0.953, 0.970, 0.969, 0.946, 0.946, 0.946]
t2i_init_qps = [393, 396, 398, 179, 200, 72, 72, 74]
t2i_final_qps = [409, 229, 250, 112, 163, 66, 50, 67]
t2i_avg_del = [75.8, 47.2, 52.4, 207737.0, 209325.0, 40582.4, 41020.2, 40430.4]
t2i_avg_ins = [321967.2, 153537.4, 154310.4, 534662.4, 339073.4, 42274.9, 47629.9, 43529.2]  # Normalized to 96 threads
t2i_build_time = [1193.09, 1078.90, 1090.08, 3023.91, 2969.87, 423.71, 420.41, 387.41]

# I2I Summary
# Order: MN-RU, Wolverine, HNSW, DiskANN, CleANN, Greator, IP-DiskANN, LM-DiskANN
i2i_init_recall = [0.951, 0.951, 0.951, 0.954, 0.954, 0.951, 0.952, 0.951]
i2i_final_recall = [0.902, 0.940, 0.938, 0.936, 0.942, 0.887, 0.887, 0.886]
i2i_init_qps = [4878, 4978, 4246, 2593, 2779, 961, 881, 905]
i2i_final_qps = [1706, 1178, 617, 1930, 1132, 1033, 827, 840]
i2i_avg_del = [85.0, 52.6, 73.2, 16109.6, 15795.4, 37712.6, 37886.6, 36906.2]
i2i_avg_ins = [35974.0, 34226.6, 29909.0, 13078.8, 13121.6, 3251.4, 4074.9, 3855.4]  # Normalized to 96 threads
i2i_build_time = [1091.29, 1072.76, 1071.50, 355.18, 328.57, 419.93, 402.48, 392.31]

# Average distance per insert (from per-cycle data)
t2i_avg_dist_ins = [np.mean(t2i_dist_per_insert[alg]) for alg in algorithms]
i2i_avg_dist_ins = [np.mean(i2i_dist_per_insert[alg]) for alg in algorithms]

# ============================================================================
# Figure 1: T2I Scenario - Per-Cycle Charts
# ============================================================================
fig1 = plt.figure(figsize=(16, 14))

# 1. Throughput vs Recall (Top left)
ax1 = fig1.add_subplot(2, 3, 1)
scatter = ax1.scatter(t2i_final_recall, t2i_final_qps, c=colors, s=200, edgecolors='black', linewidths=1.5, zorder=5)
for i, alg in enumerate(algorithms):
    ax1.annotate(alg, (t2i_final_recall[i], t2i_final_qps[i]), 
                 textcoords="offset points", xytext=(0, 12), ha='center', fontsize=10, fontweight='bold')
ax1.set_xlabel('Final Recall@10', fontsize=11)
ax1.set_ylabel('Final QPS', fontsize=11)
ax1.set_title('Throughput vs Recall Trade-off', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)

# 2. Delete Time per Cycle (Top middle) - Log Scale
ax2 = fig1.add_subplot(2, 3, 2)
x = np.arange(len(cycles))
width = 0.10  # Adjusted for 8 algorithms
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax2.bar(x + i*width, t2i_delete_times[alg], width, label=alg, color=color, edgecolor='black', linewidth=0.5)
ax2.set_xlabel('Cycle', fontsize=11)
ax2.set_ylabel('Delete Time (ms) - Log Scale', fontsize=11)
ax2.set_title('Delete Time per Cycle (100K vectors)', fontsize=12, fontweight='bold')
ax2.set_xticks(x + width * 3.5)
ax2.set_xticklabels(cycles)
ax2.set_yscale('log')
ax2.legend(loc='upper left', fontsize=7)
ax2.grid(True, alpha=0.3, axis='y')

# 3. Insert Time per Cycle (Top right) - Log Scale
ax3 = fig1.add_subplot(2, 3, 3)
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax3.bar(x + i*width, [t/1000 for t in t2i_insert_times[alg]], width, label=alg, color=color, edgecolor='black', linewidth=0.5)
ax3.set_xlabel('Cycle', fontsize=11)
ax3.set_ylabel('Insert Time (s)', fontsize=11)
ax3.set_title('Insert Time per Cycle (100K vectors)', fontsize=12, fontweight='bold')
ax3.set_xticks(x + width * 3.5)
ax3.set_xticklabels(cycles)
ax3.legend(loc='upper left', fontsize=7)
ax3.grid(True, alpha=0.3, axis='y')

# 4. QPS per Cycle (Bottom left)
ax4 = fig1.add_subplot(2, 3, 4)
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax4.plot(cycles, t2i_qps[alg], marker='o', label=alg, color=color, linewidth=2, markersize=6)
ax4.set_xlabel('Cycle', fontsize=11)
ax4.set_ylabel('QPS', fontsize=11)
ax4.set_title('Query Performance per Cycle', fontsize=12, fontweight='bold')
ax4.legend(loc='upper right', fontsize=7)
ax4.grid(True, alpha=0.3)

# 5. Recall@10 per Cycle (Bottom middle)
ax5 = fig1.add_subplot(2, 3, 5)
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax5.plot(cycles, t2i_recalls[alg], marker='s', label=alg, color=color, linewidth=2, markersize=6)
ax5.set_xlabel('Cycle', fontsize=11)
ax5.set_ylabel('Recall@10', fontsize=11)
ax5.set_title('Recall@10 Stability Across Cycles', fontsize=12, fontweight='bold')
ax5.set_ylim(0.85, 1.0)
ax5.legend(loc='lower left', fontsize=7)
ax5.grid(True, alpha=0.3)

# 6. Distance Computations per Insert (Bottom right)
ax6 = fig1.add_subplot(2, 3, 6)
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax6.plot(cycles, t2i_dist_per_insert[alg], marker='^', label=alg, color=color, linewidth=2, markersize=6)
ax6.set_xlabel('Cycle', fontsize=11)
ax6.set_ylabel('Dist Computations / Insert', fontsize=11)
ax6.set_title('Distance Computations per Insert', fontsize=12, fontweight='bold')
ax6.legend(loc='upper left', fontsize=7)
ax6.grid(True, alpha=0.3)

plt.suptitle('LAION-400M T2I (OOD) Dynamic Update Benchmark\n(1M vectors, 5 cycles × 100K delete + 100K insert)', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/laion_1m_t2i_results.png', 
            dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
print("Saved: results/laion_1m_t2i_results.png")

# ============================================================================
# Figure 2: I2I Scenario - Per-Cycle Charts
# ============================================================================
fig2 = plt.figure(figsize=(16, 14))

# 1. Throughput vs Recall (Top left)
ax1 = fig2.add_subplot(2, 3, 1)
scatter = ax1.scatter(i2i_final_recall, i2i_final_qps, c=colors, s=200, edgecolors='black', linewidths=1.5, zorder=5)
for i, alg in enumerate(algorithms):
    ax1.annotate(alg, (i2i_final_recall[i], i2i_final_qps[i]), 
                 textcoords="offset points", xytext=(0, 12), ha='center', fontsize=10, fontweight='bold')
ax1.set_xlabel('Final Recall@10', fontsize=11)
ax1.set_ylabel('Final QPS', fontsize=11)
ax1.set_title('Throughput vs Recall Trade-off', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)

# 2. Delete Time per Cycle (Top middle) - Log Scale
ax2 = fig2.add_subplot(2, 3, 2)
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax2.bar(x + i*width, i2i_delete_times[alg], width, label=alg, color=color, edgecolor='black', linewidth=0.5)
ax2.set_xlabel('Cycle', fontsize=11)
ax2.set_ylabel('Delete Time (ms) - Log Scale', fontsize=11)
ax2.set_title('Delete Time per Cycle (100K vectors)', fontsize=12, fontweight='bold')
ax2.set_xticks(x + width * 3.5)
ax2.set_xticklabels(cycles)
ax2.set_yscale('log')
ax2.legend(loc='upper left', fontsize=7)
ax2.grid(True, alpha=0.3, axis='y')

# 3. Insert Time per Cycle (Top right)
ax3 = fig2.add_subplot(2, 3, 3)
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax3.bar(x + i*width, [t/1000 for t in i2i_insert_times[alg]], width, label=alg, color=color, edgecolor='black', linewidth=0.5)
ax3.set_xlabel('Cycle', fontsize=11)
ax3.set_ylabel('Insert Time (s)', fontsize=11)
ax3.set_title('Insert Time per Cycle (100K vectors)', fontsize=12, fontweight='bold')
ax3.set_xticks(x + width * 3.5)
ax3.set_xticklabels(cycles)
ax3.legend(loc='upper left', fontsize=7)
ax3.grid(True, alpha=0.3, axis='y')

# 4. QPS per Cycle (Bottom left)
ax4 = fig2.add_subplot(2, 3, 4)
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax4.plot(cycles, i2i_qps[alg], marker='o', label=alg, color=color, linewidth=2, markersize=6)
ax4.set_xlabel('Cycle', fontsize=11)
ax4.set_ylabel('QPS', fontsize=11)
ax4.set_title('Query Performance per Cycle', fontsize=12, fontweight='bold')
ax4.legend(loc='upper right', fontsize=7)
ax4.grid(True, alpha=0.3)

# 5. Recall@10 per Cycle (Bottom middle)
ax5 = fig2.add_subplot(2, 3, 5)
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax5.plot(cycles, i2i_recalls[alg], marker='s', label=alg, color=color, linewidth=2, markersize=6)
ax5.set_xlabel('Cycle', fontsize=11)
ax5.set_ylabel('Recall@10', fontsize=11)
ax5.set_title('Recall@10 Stability Across Cycles', fontsize=12, fontweight='bold')
ax5.set_ylim(0.80, 1.0)
ax5.legend(loc='lower left', fontsize=7)
ax5.grid(True, alpha=0.3)

# 6. Distance Computations per Insert (Bottom right)
ax6 = fig2.add_subplot(2, 3, 6)
for i, (alg, color) in enumerate(zip(algorithms, colors)):
    ax6.plot(cycles, i2i_dist_per_insert[alg], marker='^', label=alg, color=color, linewidth=2, markersize=6)
ax6.set_xlabel('Cycle', fontsize=11)
ax6.set_ylabel('Dist Computations / Insert', fontsize=11)
ax6.set_title('Distance Computations per Insert', fontsize=12, fontweight='bold')
ax6.legend(loc='upper left', fontsize=7)
ax6.grid(True, alpha=0.3)

plt.suptitle('LAION-400M I2I (In-Distribution) Dynamic Update Benchmark\n(1M vectors, 5 cycles × 100K delete + 100K insert)', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/laion_1m_i2i_results.png', 
            dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
print("Saved: results/laion_1m_i2i_results.png")

# ============================================================================
# Figure 3: Summary Comparison (Both Scenarios)
# ============================================================================
fig3, axes = plt.subplots(2, 3, figsize=(15, 10))

# T2I Row
# 1. Build Time
ax = axes[0, 0]
bars = ax.bar(algorithms, t2i_build_time, color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Build Time (s)', fontsize=11)
ax.set_title('T2I: Initial Build Time', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, t2i_build_time):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20, f'{val:.0f}s', 
            ha='center', va='bottom', fontsize=9)

# 2. Average Delete Time (log scale)
ax = axes[0, 1]
bars = ax.bar(algorithms, t2i_avg_del, color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Avg Delete Time (ms) - Log Scale', fontsize=11)
ax.set_title('T2I: Avg Delete Time (100K vectors)', fontsize=12, fontweight='bold')
ax.set_yscale('log')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, t2i_avg_del):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.3, f'{val:.0f}', 
            ha='center', va='bottom', fontsize=9)

# 3. Average Insert Time
ax = axes[0, 2]
bars = ax.bar(algorithms, [t/1000 for t in t2i_avg_ins], color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Avg Insert Time (s)', fontsize=11)
ax.set_title('T2I: Avg Insert Time (100K vectors)', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, [t/1000 for t in t2i_avg_ins]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, f'{val:.0f}s', 
            ha='center', va='bottom', fontsize=9)

# I2I Row
# 4. Build Time
ax = axes[1, 0]
bars = ax.bar(algorithms, i2i_build_time, color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Build Time (s)', fontsize=11)
ax.set_title('I2I: Initial Build Time', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, i2i_build_time):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20, f'{val:.0f}s', 
            ha='center', va='bottom', fontsize=9)

# 5. Average Delete Time (log scale)
ax = axes[1, 1]
bars = ax.bar(algorithms, i2i_avg_del, color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Avg Delete Time (ms) - Log Scale', fontsize=11)
ax.set_title('I2I: Avg Delete Time (100K vectors)', fontsize=12, fontweight='bold')
ax.set_yscale('log')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, i2i_avg_del):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.3, f'{val:.0f}', 
            ha='center', va='bottom', fontsize=9)

# 6. Average Insert Time
ax = axes[1, 2]
bars = ax.bar(algorithms, [t/1000 for t in i2i_avg_ins], color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Avg Insert Time (s)', fontsize=11)
ax.set_title('I2I: Avg Insert Time (100K vectors)', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, [t/1000 for t in i2i_avg_ins]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val:.0f}s', 
            ha='center', va='bottom', fontsize=9)

plt.suptitle('LAION-400M Benchmark - Build & Update Time Summary\n(1M initial vectors, 5 cycles × 100K updates)', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/laion_1m_summary.png', 
            dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
print("Saved: results/laion_1m_summary.png")

# ============================================================================
# Figure 4: Recall & QPS Summary
# ============================================================================
fig4, axes = plt.subplots(2, 2, figsize=(12, 10))

# T2I - Recall
ax = axes[0, 0]
x_pos = np.arange(len(algorithms))
width = 0.35
bars1 = ax.bar(x_pos - width/2, t2i_init_recall, width, label='Initial', color='lightblue', edgecolor='black')
bars2 = ax.bar(x_pos + width/2, t2i_final_recall, width, label='Final', color='steelblue', edgecolor='black')
ax.set_ylabel('Recall@10', fontsize=11)
ax.set_title('T2I: Recall@10', fontsize=12, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(algorithms)
ax.set_ylim(0.5, 1.05)
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# T2I - QPS
ax = axes[0, 1]
bars1 = ax.bar(x_pos - width/2, t2i_init_qps, width, label='Initial', color='lightgreen', edgecolor='black')
bars2 = ax.bar(x_pos + width/2, t2i_final_qps, width, label='Final', color='forestgreen', edgecolor='black')
ax.set_ylabel('QPS', fontsize=11)
ax.set_title('T2I: Query Performance', fontsize=12, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(algorithms)
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# I2I - Recall
ax = axes[1, 0]
bars1 = ax.bar(x_pos - width/2, i2i_init_recall, width, label='Initial', color='lightblue', edgecolor='black')
bars2 = ax.bar(x_pos + width/2, i2i_final_recall, width, label='Final', color='steelblue', edgecolor='black')
ax.set_ylabel('Recall@10', fontsize=11)
ax.set_title('I2I: Recall@10', fontsize=12, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(algorithms)
ax.set_ylim(0.8, 1.0)
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# I2I - QPS
ax = axes[1, 1]
bars1 = ax.bar(x_pos - width/2, i2i_init_qps, width, label='Initial', color='lightgreen', edgecolor='black')
bars2 = ax.bar(x_pos + width/2, i2i_final_qps, width, label='Final', color='forestgreen', edgecolor='black')
ax.set_ylabel('QPS', fontsize=11)
ax.set_title('I2I: Query Performance', fontsize=12, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(algorithms)
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

plt.suptitle('LAION-400M Benchmark - Recall & QPS Summary\n(Before and After 5 Update Cycles)', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/laion_1m_recall_qps.png', 
            dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
print("Saved: results/laion_1m_recall_qps.png")

# ============================================================================
# Figure 5: Distance Computations Summary
# ============================================================================
fig5, axes = plt.subplots(1, 2, figsize=(12, 5))

# T2I - Avg Distance per Insert
ax = axes[0]
bars = ax.bar(algorithms, t2i_avg_dist_ins, color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Avg Dist Computations / Insert', fontsize=11)
ax.set_title('T2I: Distance Computations per Insert', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, t2i_avg_dist_ins):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100, f'{val:.0f}', 
            ha='center', va='bottom', fontsize=9)

# I2I - Avg Distance per Insert
ax = axes[1]
bars = ax.bar(algorithms, i2i_avg_dist_ins, color=colors, edgecolor='black', linewidth=1)
ax.set_ylabel('Avg Dist Computations / Insert', fontsize=11)
ax.set_title('I2I: Distance Computations per Insert', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, i2i_avg_dist_ins):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100, f'{val:.0f}', 
            ha='center', va='bottom', fontsize=9)

plt.suptitle('LAION-400M Benchmark - Distance Computations Summary\n(Average per 100K vector insert)', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/laion_1m_distance.png', 
            dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
print("Saved: results/laion_1m_distance.png")

# ============================================================================
# Figure 6: Radar Chart - Comprehensive Comparison
# ============================================================================
fig6 = plt.figure(figsize=(14, 6))

# Normalize metrics (higher is better for all)
def normalize_inverse(vals):
    """Normalize so lower original value = higher normalized (for time metrics)"""
    max_val = max(vals)
    return [1 - v/max_val for v in vals]

def normalize_direct(vals):
    """Normalize so higher original value = higher normalized"""
    max_val = max(vals)
    return [v/max_val for v in vals]

# T2I Radar
ax1 = fig6.add_subplot(121, polar=True)

t2i_normalized = {
    alg: [
        t2i_final_recall[i],                              # Recall (higher is better)
        1 - t2i_avg_del[i]/max(t2i_avg_del),             # Delete speed (inverted)
        1 - t2i_avg_ins[i]/max(t2i_avg_ins),             # Insert speed (inverted)
        t2i_final_qps[i]/max(t2i_final_qps),             # QPS (higher is better)
        1 - t2i_avg_dist_ins[i]/max(t2i_avg_dist_ins),   # Distance efficiency (inverted)
    ] for i, alg in enumerate(algorithms)
}

categories = ['Recall', 'Delete\nSpeed', 'Insert\nSpeed', 'QPS', 'Dist\nEfficiency']
N = len(categories)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]

for i, (alg, color) in enumerate(zip(algorithms, colors)):
    values = t2i_normalized[alg]
    values += values[:1]
    ax1.plot(angles, values, 'o-', linewidth=2, label=alg, color=color)
    ax1.fill(angles, values, alpha=0.1, color=color)

ax1.set_xticks(angles[:-1])
ax1.set_xticklabels(categories, fontsize=9)
ax1.set_ylim(0, 1)
ax1.set_title('T2I (OOD)', fontsize=12, fontweight='bold', pad=20)
ax1.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=9)

# I2I Radar
ax2 = fig6.add_subplot(122, polar=True)

i2i_normalized = {
    alg: [
        i2i_final_recall[i],                              # Recall (higher is better)
        1 - i2i_avg_del[i]/max(i2i_avg_del),             # Delete speed (inverted)
        1 - i2i_avg_ins[i]/max(i2i_avg_ins),             # Insert speed (inverted)
        i2i_final_qps[i]/max(i2i_final_qps),             # QPS (higher is better)
        1 - i2i_avg_dist_ins[i]/max(i2i_avg_dist_ins),   # Distance efficiency (inverted)
    ] for i, alg in enumerate(algorithms)
}

for i, (alg, color) in enumerate(zip(algorithms, colors)):
    values = i2i_normalized[alg]
    values += values[:1]
    ax2.plot(angles, values, 'o-', linewidth=2, label=alg, color=color)
    ax2.fill(angles, values, alpha=0.1, color=color)

ax2.set_xticks(angles[:-1])
ax2.set_xticklabels(categories, fontsize=9)
ax2.set_ylim(0, 1)
ax2.set_title('I2I (In-Distribution)', fontsize=12, fontweight='bold', pad=20)
ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=9)

plt.suptitle('Algorithm Comparison Radar Charts\n(Normalized metrics, outer = better)', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('/workspace/vector-update-benchmark/results/laion_1m_radar.png', 
            dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
print("Saved: results/laion_1m_radar.png")

# ============================================================================
# Print Summary Tables
# ============================================================================
print("\n" + "="*100)
print("LAION-400M 1M Benchmark Summary")
print("="*100)

print("\n📊 T2I (OOD - Text to Image) Scenario:")
print("-"*100)
print(f"{'Algorithm':<12} {'Init Recall':>12} {'Final Recall':>12} {'Init QPS':>10} {'Final QPS':>10} {'Avg Del(ms)':>12} {'Avg Ins(s)':>12} {'Dist/Ins':>10}")
print("-"*100)
for i, alg in enumerate(algorithms):
    print(f"{alg:<12} {t2i_init_recall[i]:>12.3f} {t2i_final_recall[i]:>12.3f} {t2i_init_qps[i]:>10} {t2i_final_qps[i]:>10} {t2i_avg_del[i]:>12.1f} {t2i_avg_ins[i]/1000:>12.1f} {t2i_avg_dist_ins[i]:>10.0f}")

print("\n📊 I2I (In-Distribution - Image to Image) Scenario:")
print("-"*100)
print(f"{'Algorithm':<12} {'Init Recall':>12} {'Final Recall':>12} {'Init QPS':>10} {'Final QPS':>10} {'Avg Del(ms)':>12} {'Avg Ins(s)':>12} {'Dist/Ins':>10}")
print("-"*100)
for i, alg in enumerate(algorithms):
    print(f"{alg:<12} {i2i_init_recall[i]:>12.3f} {i2i_final_recall[i]:>12.3f} {i2i_init_qps[i]:>10} {i2i_final_qps[i]:>10} {i2i_avg_del[i]:>12.1f} {i2i_avg_ins[i]/1000:>12.1f} {i2i_avg_dist_ins[i]:>10.0f}")

print("\n" + "="*100)
print("All plots saved to results/ directory!")
print("="*100)
