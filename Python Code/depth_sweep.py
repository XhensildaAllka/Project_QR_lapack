import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("../depth_sweep_blas.csv")

N_VALUES = [10000, 100000]
L_VALUES = [1, 6]
L_COLORS = {1: "#264653", 6: "#D97746"}  # slate for l=1, terracotta for l=6

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=False)

for ax, n in zip(axes, N_VALUES):
    sub_n = df[df["n"] == n]

    for l in L_VALUES:
        sub = sub_n[sub_n["blockSize"] == l]
        color = L_COLORS[l]

        grouped = sub.groupby("depth")["relError"]
        means = grouped.mean()
        stds = grouped.std()

        ax.plot(means.index, means.values, color=color, linewidth=2.5, marker="o",
                 label=f"l = {l}")
        ax.fill_between(means.index, means.values - stds.values, means.values + stds.values,
                         color=color, alpha=0.2)

    ax.set_yscale("log")
    ax.set_title(f"n = {n:,}")
    ax.set_xlabel("depth q")
    ax.set_ylabel("relative eigenvalue error (log scale)")
    ax.set_xticks(sorted(df["depth"].unique()))
    ax.legend()
    ax.grid(alpha=0.3, which="both")

fig.suptitle("Convergence vs depth q, for l = 1 and l = 6 (mean ± std over seeds)")
fig.tight_layout()
fig.savefig("depth_vs_error_blas.png", dpi=150)
print("Saved depth_vs_error_blas.png")


fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5.5), sharey=False)

for ax, n in zip(axes2, N_VALUES):
    sub_n = df[df["n"] == n]

    for l in L_VALUES:
        sub = sub_n[sub_n["blockSize"] == l]
        color = L_COLORS[l]

        means = sub.groupby("depth")["total"].mean()
        ax.plot(means.index, means.values, color=color, linewidth=2.5, marker="o",
                 label=f"l = {l}")

    ax.set_title(f"n = {n:,}")
    ax.set_xlabel("depth q")
    ax.set_ylabel("total time (s)")
    ax.set_xticks(sorted(df["depth"].unique()))
    ax.legend()
    ax.grid(alpha=0.3)

fig2.suptitle("Total time vs depth q, for l = 1 and l = 6 (mean over seeds)")
fig2.tight_layout()
fig2.savefig("depth_vs_time_blas.png", dpi=150)
print("Saved depth_vs_time_blas.png")
