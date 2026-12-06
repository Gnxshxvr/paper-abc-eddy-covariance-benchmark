"""F7: LOSO zero-shot vs in-site A4 NRMSE per site on Scenario S4."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
df = pd.read_csv(os.path.join(ROOT, "data", "loso_vs_insite.csv"))
order = ["CA-LP1", "US-UMB", "US-GLE", "US-Me6", "US-NR1", "US-ARM", "US-ICs"]
df = df.set_index("site").loc[order].reset_index()

labels = [
    f"{r['site']}*" if r["n_test_windows"] <= 5 else r["site"]
    for _, r in df.iterrows()
]
labels = [f"{lbl}\n(n={int(r['n_test_windows'])})" for lbl, (_, r) in zip(labels, df.iterrows())]

plt.rcParams.update({"font.size": 10.0, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(7.2, 3.8))
x = np.arange(len(df))

for i in range(len(df)):
    ax.plot([x[i], x[i]], [df.loc[i, "insite_mean"], df.loc[i, "loso_mean"]], color="gray", linewidth=1.3, zorder=1)

ax.errorbar(x - 0.08, df["insite_mean"], yerr=df["insite_sd"], fmt="s", color="#0072B2", capsize=3, markersize=6, label="In-Site Trained A4 (Mean ± SD)", zorder=3)
ax.errorbar(x + 0.08, df["loso_mean"], yerr=df["loso_sd"], fmt="o", color="#D55E00", capsize=3, markersize=6, label="Zero-Shot LOSO A4 (Mean ± SD)", zorder=3)

ax.axvline(2.5, color="black", linestyle="--", linewidth=0.9)
ax.axvline(4.5, color="gray", linestyle=":", linewidth=0.9)
ax.text(1.0, 1.48, "LOSO Lower NRMSE (3/7)", ha="center", fontsize=8.0, fontweight="bold")
ax.text(3.5, 1.48, "In-Site Better (2/7)", ha="center", fontsize=8.0, fontweight="bold")
ax.text(5.5, 1.48, "Small-n* (2/7)", ha="center", fontsize=8.0, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9.0)
ax.set_ylabel("Scenario S4 Macro-NRMSE")
ax.set_ylim(0.2, 1.58)
ax.set_title("Leave-One-Site-Out Zero-Shot vs. In-Site ODA-GAIN A4 (Scenario S4, n=5 Seeds)", fontsize=9.2)
ax.legend(loc="upper left", fontsize=9.0)
ax.grid(axis="y", linestyle=":", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(ROOT, "figures", "F7_loso_vs_insite.pdf"), bbox_inches="tight")
plt.close(fig)
print("Saved F7_loso_vs_insite.pdf")
