import pandas as pd
import matplotlib.pyplot as plt

df_10k  = pd.read_csv("../strong_scaling_n10000_Blas.csv").sort_values("processes")
df_100k = pd.read_csv("../strong_scaling_n100000_Blas.csv").sort_values("processes")

# ============================================================
# 1. Summary table (printed + saved as CSV for your report)
# ============================================================
df_10k["n"] = 10000
df_100k["n"] = 100000
summary = pd.concat([df_10k, df_100k], ignore_index=True)
summary = summary[["n", "processes", "total", "matvec", "gramSchmidt",
                    "orthogonalize", "rayleighRitz", "relError", "orthogonalityError"]]

print(summary.to_string(index=False))
summary.to_csv("summary_table.csv", index=False)
print("\nSaved summary_table.csv")

# ============================================================
# 2. Stage breakdown: stacked bar, time per stage vs processes
# ============================================================
fig, (bx1, bx2) = plt.subplots(1, 2, figsize=(11, 5), dpi=150)
fig.suptitle("RBK+TSQR: Time per Stage vs Number of Processes", fontsize=13, fontweight='bold')

stages = ["matvec", "gramSchmidt", "orthogonalize", "rayleighRitz"]
colors = ["#264653", "#2A9D8F", "#8AB17D", "#E9C46A"]

for ax, df, title in [(bx1, df_10k, "N=10k"), (bx2, df_100k, "N=100k")]:
    bottom = None
    for stage, color in zip(stages, colors):
        ax.bar(df["processes"].astype(str), df[stage], bottom=bottom, label=stage, color=color)
        bottom = df[stage] if bottom is None else bottom + df[stage]
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel("Number of Processes ($P$)", fontsize=11, fontweight='bold')
    ax.set_ylabel("Time (seconds)", fontsize=11, fontweight='bold')
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, axis='y')

bx1.legend(fontsize=8)
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("rbk_tsqr_stage_breakdown_blas.png", bbox_inches='tight')
print("Saved rbk_tsqr_stage_breakdown_blas.png")