import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("../block_size_sweep_blas.csv")

N_VALUES = [10000, 100000]
COLORS = {10000: "#264653", 100000: "#D97746"}  # slate, terracotta

# ===================== PLOT 1: relError vs l (mean ± std over seeds) =====================
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)

for ax, n in zip(axes, N_VALUES):
    sub = df[df["n"] == n]
    color = COLORS[n]

    grouped = sub.groupby("blockSize")["relError"]
    means = grouped.mean()
    stds = grouped.std()

    ax.plot(means.index, means.values, color=color, linewidth=2.5, marker="o", label="mean over seeds")
    ax.fill_between(means.index, means.values - stds.values, means.values + stds.values,
                     color=color, alpha=0.2, label="±1 std over seeds")

    ax.set_title(f"n = {n:,}")
    ax.set_xlabel("block size l")
    ax.set_ylabel("relative eigenvalue error")
    ax.set_xticks(sorted(sub["blockSize"].unique()))
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle("Impact of block size l on convergence (mean ± std over seeds)")
fig.tight_layout()
fig.savefig("block_size_vs_error_blas.png", dpi=150)
print("Saved block_size_vs_error_blas.png")

# ===================== PLOT 2: total time vs l =====================
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5), sharey=False)

for ax, n in zip(axes2, N_VALUES):
    sub = df[df["n"] == n]
    color = COLORS[n]

    means = sub.groupby("blockSize")["total"].mean()
    ax.plot(means.index, means.values, color=color, linewidth=2.5, marker="o")

    ax.set_title(f"n = {n:,}")
    ax.set_xlabel("block size l")
    ax.set_ylabel("total time (s)")
    ax.set_xticks(sorted(sub["blockSize"].unique()))
    ax.grid(alpha=0.3)

fig2.suptitle("Impact of block size l on total time (P=8, mean over seeds)")
fig2.tight_layout()
fig2.savefig("block_size_vs_time_blas.png", dpi=150)
print("Saved block_size_vs_time_blas.png")