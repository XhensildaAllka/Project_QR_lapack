"""
Plot TSQR (Q + R) time vs number of processes for:
  original C++ (loops), BLAS/LAPACK C++, and pyLOM.

Reads  ../results_tsqr/tsqr_compare.csv   (written by scripts/sweep_tsqr_compare.sh)
Writes tsqr_compare.png and prints a table with the ratios.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = "/home/xallka/Escritorio/BSC-2/Project_QR_lapack/tsqr_compare.csv"

df = pd.read_csv(CSV)
bad = df[df["check"] != "pass"]
if len(bad):
    print("WARNING: these runs did not pass the R check:\n", bad, "\n")

STYLE = {
    "original": dict(label="Original C++ (loops)", color="#264653", marker="o"),
    "blas":     dict(label="C++ with BLAS/LAPACK", color="#D97746", marker="s"),
    "pylom":    dict(label="pyLOM",                color="#2A9D8F", marker="^"),
}

n_values = sorted(df["n"].unique())
fig, axes = plt.subplots(1, len(n_values), figsize=(6 * len(n_values), 5), dpi=150)
if len(n_values) == 1:
    axes = [axes]

for ax, n in zip(axes, n_values):
    sub = df[df["n"] == n]
    for version, st in STYLE.items():
        s = sub[sub["version"] == version].sort_values("processes")
        if s.empty:
            continue
        ax.plot(s["processes"], s["avg"], linewidth=2, markersize=7, **st)
    procs = sorted(sub["processes"].unique())
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(procs)
    ax.set_xticklabels([str(p) for p in procs])
    ax.xaxis.set_minor_locator(plt.NullLocator())   # keep only P = 1, 2, 4, 8 on x
    ax.set_title(f"n = {n:,} rows × 21 columns", fontweight="bold")
    ax.set_xlabel("Number of processes (P)")
    ax.set_ylabel("Time per TSQR, Q + R (s, log scale)")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()

fig.suptitle("TSQR strong scaling: original vs BLAS/LAPACK vs pyLOM (mean of 100 runs)",
             fontweight="bold")
fig.tight_layout()
out = os.path.join(HERE, "tsqr_compare.png")
fig.savefig(out, bbox_inches="tight")      # save BEFORE show, otherwise the file is blank
print("Saved", out)

# ---- table: times and ratios -------------------------------------------
wide = df.pivot_table(index=["n", "processes"], columns="version", values="avg")
if {"original", "pylom"} <= set(wide.columns):
    wide["original / pylom"] = wide["original"] / wide["pylom"]
if {"blas", "pylom"} <= set(wide.columns):
    wide["blas / pylom"] = wide["blas"] / wide["pylom"]
if {"original", "blas"} <= set(wide.columns):
    wide["original / blas"] = wide["original"] / wide["blas"]
pd.set_option("display.width", 200)
print(wide.round(4).to_string())
print("\nA ratio > 1 means the second version is faster.")

plt.show()