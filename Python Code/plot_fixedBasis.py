"""Plots for the fixed-basis experiment: N = (q+1)*l fixed, vary l (q = N/l - 1), P = 1.

Usage (from the project root):
    python3 "Python Code/plot_fixed_basis.py"  results/fixed_basis/fixed_basis_sweep_P1.csv

Makes two figures next to the CSV file:
    fixed_basis_time_error.png   time vs l and error vs l (mean over seeds, band = +-1 std)
    fixed_basis_stages.png       time per stage vs l (stacked bars), for the largest N and each n
"""
import sys
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

csv = sys.argv[1] if len(sys.argv) > 1 else "results/fixed_basis/fixed_basis_sweep_P1.csv"
outdir = os.path.dirname(os.path.abspath(csv))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})
COLOR = {10000: "#3b5998", 100000: "#df5a42"}          # one colour per n (same as the other slides)
STYLE = {48: ("o", "-"), 44: ("s", "--")}              # marker and line style per basis size N
STAGES = [("matvec", "matvec (A·x)", "#c9ced6"), ("gramSchmidt", "Gram–Schmidt", "#3b5998"),
          ("orthogonalize", "TSQR", "#df5a42"), ("rayleighRitz", "Rayleigh–Ritz + checks", "#e9b44c")]

d = pd.read_csv(csv)
# mean and standard deviation over the seeds, for every (n, N, l)
keys = ["n", "basisSize", "blockSize", "depth"]
cols = ["total", "relError"] + [s for s, _, _ in STAGES]
m = d.groupby(keys)[cols].mean().reset_index()
s = d.groupby(keys)[cols].std().reset_index()

# ---------------------------------------------------------------- figure 1: time and error vs l
fig, (axT, axE) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=200)
for (n, NB), g in m.groupby(["n", "basisSize"]):
    g = g.sort_values("blockSize")
    gs = s[(s.n == n) & (s.basisSize == NB)].sort_values("blockSize")
    mk, ls = STYLE.get(NB, ("^", ":"))
    lab = f"n = {n:,}, N = {NB}"
    for ax, col, scale in ((axT, "total", 1e3), (axE, "relError", 1)):
        y, e = g[col].values * scale, gs[col].values * scale
        ax.plot(g.blockSize, y, marker=mk, ls=ls, color=COLOR.get(n, "k"), lw=2, label=lab)
        ax.fill_between(g.blockSize, y - e, y + e, color=COLOR.get(n, "k"), alpha=0.15, lw=0)

for ax, ttl, ylab in ((axT, "Time vs l  (fixed basis size N)", "time per RBK run (ms, log)"),
                      (axE, "Error vs l  (fixed basis size N)", "relative eigenvalue error (log)")):
    ax.set_xscale("log", base=2)
    # label only the l values of the largest N (otherwise 11/12 and 22/24 overlap)
    ls_ = sorted(m[m.basisSize == m.basisSize.max()].blockSize.unique())
    ax.set_xticks(ls_)
    ax.set_xticklabels([str(v) for v in ls_])
    ax.minorticks_off()
    ax.set_yscale("log")
    ax.set_xlabel("block size l   (q = N/l − 1)")
    ax.set_ylabel(ylab)
    ax.set_title(ttl, fontweight="bold")
    ax.grid(True, which="both", ls="--", alpha=0.3)
axT.legend(frameon=False, fontsize=9)

# q values of the largest N on top of the error panel, so the audience sees q change too
NBmax = m.basisSize.max()
gq = m[m.basisSize == NBmax].drop_duplicates("blockSize").sort_values("blockSize")
top = axE.secondary_xaxis("top")
top.set_xscale("log", base=2)
top.set_xticks(gq.blockSize)
top.set_xticklabels([str(q) for q in gq.depth])
top.set_xlabel(f"depth q  (for N = {NBmax})")
fig.tight_layout()
f1 = os.path.join(outdir, "fixed_basis_time_error.png")
fig.savefig(f1, facecolor="white")
print("saved", f1)

# ---------------------------------------------------------------- figure 2: time per stage, largest N
ns = sorted(m.n.unique())
fig, axes = plt.subplots(1, len(ns), figsize=(6 * len(ns), 4.6), dpi=200, squeeze=False)
for ax, n in zip(axes[0], ns):
    g = m[(m.n == n) & (m.basisSize == NBmax)].sort_values("blockSize")
    x = range(len(g))
    bottom = [0.0] * len(g)
    for col, lab, c in STAGES:
        v = g[col].values * 1e3
        ax.bar(x, v, 0.65, bottom=bottom, color=c, edgecolor="white", label=lab)
        bottom = [b + vi for b, vi in zip(bottom, v)]
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"l={l}\nq={q}" for l, q in zip(g.blockSize, g.depth)], fontsize=8)
    ax.set_ylabel("time per RBK run (ms)")
    ax.set_title(f"n = {n:,}, N = {NBmax}, P = 1", fontweight="bold")
    ax.grid(True, axis="y", ls="--", alpha=0.3)
axes[0][-1].legend(frameon=False, fontsize=9)
fig.tight_layout()
f2 = os.path.join(outdir, "fixed_basis_stages.png")
fig.savefig(f2, facecolor="white")
print("saved", f2)