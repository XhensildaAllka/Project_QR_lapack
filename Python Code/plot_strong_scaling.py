import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# RBK+TSQR strong scaling, loaded from the CSVs produced by
# sweep_strong_scaling.sh
# ============================================================
df_10k  = pd.read_csv("../strong_scaling_n10000_Blas.csv").sort_values("processes")
df_100k = pd.read_csv("../strong_scaling_n100000_Blas.csv").sort_values("processes")

# ============================================================
# Figure: strong scaling of RBK+TSQR
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5), dpi=150)
fig.suptitle("Strong Scaling of RBK+TSQR on StencilOperator (mean of 100 runs)",
             fontsize=13, fontweight='bold')

# --- Left panel: 10,000 rows ---
ax1.plot(df_10k["processes"], df_10k["total"], color="blue", marker="o",
         linestyle="-", linewidth=2, markersize=8)
ax1.set_title("Global Size: 10,000 rows", fontsize=12, fontweight='bold')
ax1.set_xlabel("Number of Processes ($P$)", fontsize=11, fontweight='bold')
ax1.set_ylabel("Execution Time (seconds)", fontsize=11, fontweight='bold')
ax1.set_xticks(df_10k["processes"])
ax1.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)

speedup_10k = df_10k["total"].iloc[0] / df_10k["total"].iloc[-1]
ax1.annotate(f"{speedup_10k:.2f}x Speedup",
             xy=(df_10k["processes"].iloc[-1], df_10k["total"].iloc[-1]),
             xytext=(df_10k["processes"].iloc[len(df_10k)//2], df_10k["total"].max()*0.5),
             arrowprops=dict(facecolor='black', arrowstyle="->"),
             fontsize=10, color="blue", fontweight="bold")

# --- Right panel: 100,000 rows ---
ax2.plot(df_100k["processes"], df_100k["total"], color="red", marker="s",
         linestyle="-", linewidth=2, markersize=8)
ax2.set_title("Global Size: 100,000 rows", fontsize=12, fontweight='bold')
ax2.set_xlabel("Number of Processes ($P$)", fontsize=11, fontweight='bold')
ax2.set_ylabel("Execution Time (seconds)", fontsize=11, fontweight='bold')
ax2.set_xticks(df_100k["processes"])
ax2.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)

speedup_100k = df_100k["total"].iloc[0] / df_100k["total"].iloc[-1]
ax2.annotate(f"{speedup_100k:.2f}x Speedup",
             xy=(df_100k["processes"].iloc[-1], df_100k["total"].iloc[-1]),
             xytext=(df_100k["processes"].iloc[len(df_100k)//2], df_100k["total"].max()*0.5),
             arrowprops=dict(facecolor='black', arrowstyle="->"),
             fontsize=10, color="red", fontweight="bold")

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("rbk_tsqr_strong_scaling_blas.png", bbox_inches='tight')
print("Saved rbk_tsqr_strong_scaling_blas.png")