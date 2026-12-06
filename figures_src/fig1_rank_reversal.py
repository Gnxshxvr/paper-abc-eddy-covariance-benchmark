"""F1: Rank-reversal heatmap and rank shift (S1 vs S2/S3/S4, 18 methods)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
df = pd.read_csv(os.path.join(ROOT, "data", "rank_reversal_table.csv"))
rc = pd.read_csv(os.path.join(ROOT, "data", "rank_correlations.csv"))
pooled = rc[rc["scope"] == "Pooled"].set_index("pair")

# Sort by S1 rank
df = df.sort_values("S1_rank").reset_index(drop=True)
rank_mat = df[["S1_rank", "S2_rank", "S3_rank", "S4_rank"]].values
nrmse_mat = df[["S1", "S2", "S3", "S4"]].values

plt.rcParams.update({"font.size": 10.0, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(6.8, 5.4))

im = ax.imshow(rank_mat, cmap="cividis_r", aspect="auto", vmin=1, vmax=18)
ax.set_xticks(range(4))
labels = [
    "S1 (MCAR)\n(Baseline)",
    f"S2 (Block)\n$\\tau$={pooled.loc['S1_vs_S2','kendall_tau']:.3f}",
    f"S3 (Sensor)\n$\\tau$={pooled.loc['S1_vs_S3','kendall_tau']:.3f}",
    f"S4 (Multi-Var)\n$\\tau$={pooled.loc['S1_vs_S4','kendall_tau']:.3f}",
]
ax.set_xticklabels(labels, fontweight="bold")
ax.set_yticks(range(len(df)))
ax.set_yticklabels(df["method"])

for i in range(len(df)):
    for j in range(4):
        rk = int(rank_mat[i, j])
        val = nrmse_mat[i, j]
        txt_col = "white" if rk >= 11 else "black"
        v_str = f"{val:.1f}" if val >= 10 else f"{val:.3f}"
        ax.text(j, i, f"#{rk} ({v_str})", ha="center", va="center", color=txt_col, fontsize=8.5)

cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
cbar.set_label("Rank (1 = Best, 18 = Worst)")
ax.set_title("Method Rank Reversal: Random Masking (S1) vs. Structured Outages (S2–S4)", fontsize=10, pad=10)
plt.tight_layout()
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
plt.savefig(os.path.join(ROOT, "figures", "F1_rank_reversal.pdf"), bbox_inches="tight")
plt.close(fig)
print("Saved F1_rank_reversal.pdf")
