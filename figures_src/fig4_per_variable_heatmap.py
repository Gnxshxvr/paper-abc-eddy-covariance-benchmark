"""F4: Per-variable heatmap of (Climatology minus ODA-GAIN A4) by scenario."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
df = pd.read_csv(os.path.join(ROOT, "data", "per_variable.csv"))
vars_order = ["TA", "RH", "P", "SW_IN", "SWC", "TS", "WS"]
scens = ["S1", "S2", "S3", "S4"]

diff_mat = np.zeros((len(vars_order), len(scens)))
for j, s in enumerate(scens):
    sub = df[df["scenario"] == s].set_index("variable")
    for i, v in enumerate(vars_order):
        diff_mat[i, j] = sub.loc[v, "Climatology"] - sub.loc[v, "ODA-GAIN A4"]

plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(5.6, 4.2))
vmax = np.max(np.abs(diff_mat))
im = ax.imshow(diff_mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")

ax.set_xticks(range(len(scens)))
ax.set_xticklabels(scens, fontweight="bold")
ax.set_yticks(range(len(vars_order)))
ax.set_yticklabels(vars_order, fontweight="bold")

for i in range(len(vars_order)):
    for j in range(len(scens)):
        val = diff_mat[i, j]
        col = "white" if abs(val) > 0.55 * vmax else "black"
        ax.text(j, i, f"{val:+.4f}", ha="center", va="center", color=col, fontsize=8.0)

cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
cbar.set_label("Climatology - A4 (+ = A4 better; - = Clim better)")
ax.set_title("Per-Variable NRMSE Contrast (Climatology minus A4)", fontsize=9.5)
plt.tight_layout()
plt.savefig(os.path.join(ROOT, "figures", "F4_per_variable_heatmap.pdf"), bbox_inches="tight")
plt.close(fig)
print("Saved F4_per_variable_heatmap.pdf")
