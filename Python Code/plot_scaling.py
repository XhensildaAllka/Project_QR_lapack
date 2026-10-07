import os
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

# Data collected from your cluster runs
processors = [1, 2, 4, 8]
time_10k_tsqr   = [0.0344297,  0.0095959, 0.00653376, 0.00506354]
time_100k_tsqr  = [1.87871, 1.20445, 0.263001, 0.167597]

time_10k_tsqrHr   = [0.0613801, 0.0243415,  0.0169821, 0.0104284]
time_100k_tsqrHr  = [2.964, 1.44029, 0.459333,  0.289252]

time_10k_pylom   = [0.007462, 0.005229, 0.033165,0.040926]
time_100k_pylom  = [0.175775, 0.083468, 0.074831,  0.066098]

#time_10k   = [0.0330957, 0.00976733, 0.0082714, 0.00689602]
#time_100k  = [1.68129,   0.814593,   0.246123,  0.144057]
# Set up the figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5), dpi=150)
fig.suptitle("Strong Scaling of Parallel TSQR Implementation (Columns $b=21$, mean of 100 runs)",
             fontsize=13, fontweight='bold')
 
# Left: 10k rows, linear scale
ax1.plot(processors, time_10k_tsqr, color="blue", marker="o", linestyle="-", linewidth=2, markersize=8)
ax1.plot(processors, time_10k_tsqrHr, color="blue", marker="^", linestyle="-.", linewidth=2, markersize=8)

ax1.set_title("Global Size: 10,000 rows", fontsize=12, fontweight='bold')
ax1.set_xlabel("Number of Processes ($P$)", fontsize=11, fontweight='bold')
ax1.set_ylabel("Execution Time (seconds)", fontsize=11, fontweight='bold')
ax1.set_xticks(processors)
ax1.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
ax1.annotate("6.80x Speedup", xy=(8, time_10k_tsqr[-1]), xytext=(4, 0.02),
             arrowprops=dict(facecolor='black', arrowstyle="->"),
             fontsize=10, color="blue", fontweight="bold")
 
# Right: 100k rows, linear scale
ax2.plot(processors, time_100k_tsqr, color="red", marker="s", linestyle="-", linewidth=2, markersize=8)
ax2.plot(processors, time_100k_tsqrHr, color="red", marker="^", linestyle="-.", linewidth=2, markersize=8)
ax2.set_title("Global Size: 100,000 rows", fontsize=12, fontweight='bold')
ax2.set_xlabel("Number of Processes ($P$)", fontsize=11, fontweight='bold')
ax2.set_ylabel("Execution Time (seconds)", fontsize=11, fontweight='bold')
ax2.set_xticks(processors)
ax2.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
ax2.annotate("11.21x Speedup", xy=(8, time_100k_tsqr[-1]), xytext=(4, 0.9),
             arrowprops=dict(facecolor='black', arrowstyle="->"),
             fontsize=10, color="red", fontweight="bold")
 
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("tsqr_strong_scaling_split.png", bbox_inches='tight')
print("Saved split version.")
