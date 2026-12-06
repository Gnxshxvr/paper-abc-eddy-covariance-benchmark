"""F5: 7-site per-site paired differences (A0-BCE - A4 and Climatology - A4)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
df7 = pd.read_csv(os.path.join(ROOT, "data", "seven_site_means.csv"))
piv = df7.pivot(index=["site", "scenario"], columns="method", values="mean").reset_index()
piv["d_a0"] = piv["A0-BCE"] - piv["A4"]
piv["d_cl"] = piv["Climatology"] - piv["A4"]

sites = ["CA-LP1", "US-Me6", "US-UMB", "US-GLE", "US-NR1", "US-ARM", "US-ICs"]
labels = ["CA-LP1", "US-Me6", "US-UMB", "US-GLE", "US-NR1", "US-ARM*\n(n=4)", "US-ICs*\n(n=5)"]
scens = ["S1", "S2", "S3", "S4"]
colors = ["#0072B2", "#E69F00", "#009E73", "#D55E00"]

plt.rcParams.update({"font.size": 9.8, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=False)
x = np.arange(len(sites))
w = 0.19

for ax, col_key, title in [
    (axes[0], "d_a0", "A0-BCE minus A4 (+ = A4 Better)"),
    (axes[1], "d_cl", "Climatology minus A4 (+ = A4 Better)"),
]:
    for idx, s in enumerate(scens):
        vals = [piv[(piv["site"] == st) & (piv["scenario"] == s)][col_key].iloc[0] for st in sites]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, label=s, color=colors[idx], alpha=0.9)
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.axvline(4.5, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.0)
    ax.set_title(title, fontsize=9.0)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

axes[0].set_ylabel("Macro-NRMSE Difference")
axes[1].legend(loc="upper right", ncol=2, fontsize=9.0)
fig.suptitle("7-Site Per-Site Paired Contrasts (* = Small Test-Window Subset)", fontsize=10, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(ROOT, "figures", "F5_seven_site_contrasts.pdf"), bbox_inches="tight")
plt.close(fig)
print("Saved F5_seven_site_contrasts.pdf")
