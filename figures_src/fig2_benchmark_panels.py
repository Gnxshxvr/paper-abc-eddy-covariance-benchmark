"""F2: Main benchmark by scenario grouped by information-access panel (Tier-1, 50ep, n=15)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
df = pd.read_csv(os.path.join(ROOT, "data", "benchmark_tier1.csv"))
piv = df.pivot(index="method", columns="scenario", values="mean")

panel_a = ["LOCF", "GRU-D", "GRUI-GAN", "ODA-GAIN A4", "ODA-GAIN A1", "Climatology", "Median"]
panel_b = ["Linear", "BRITS", "CWGAIN-GP", "MDS", "MICE", "kNN", "SAITS", "CSDI"]  # Spline omitted due to 23.5 scale, noted in title
methods = panel_a + panel_b
display_names = [m + "*" if m in ("SAITS", "CSDI") else m for m in methods]

plt.rcParams.update({"font.size": 8.0, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(7.2, 5.2))
y = np.arange(len(methods))
h = 0.19
colors = ["#0072B2", "#E69F00", "#009E73", "#D55E00"]  # Okabe-Ito
for idx, scen in enumerate(["S1", "S2", "S3", "S4"]):
    vals = [piv.loc[m, scen] for m in methods]
    ax.barh(y + (idx - 1.5) * h, vals, height=h, label=scen, color=colors[idx], alpha=0.9)

ax.axhline(len(panel_a) - 0.5, color="black", linestyle="--", linewidth=1.0)
ax.text(1.01, len(panel_a) - 0.7, "Panel A: Forward-Causal", va="bottom", ha="right", fontsize=7.5, fontweight="bold")
ax.text(1.01, len(panel_a) - 0.25, "Panel B: Retrospective / Lookahead", va="top", ha="right", fontsize=7.5, fontweight="bold")

ax.set_yticks(y)
ax.set_yticklabels(display_names)
ax.invert_yaxis()
ax.set_xlim(0, 1.05)
ax.set_xlabel("Macro-NRMSE (Lower is Better; Spline off-scale: S2=23.50, S3=19.29, S4=3.63)")
ax.set_title("Tier-1 Primary Benchmark by Information-Access Panel (50 Epochs, n=15)", fontsize=9.5)
ax.legend(loc="lower right", ncol=4, frameon=True)
ax.grid(axis="x", linestyle=":", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(ROOT, "figures", "F2_benchmark_panels.pdf"), bbox_inches="tight")
plt.close(fig)
print("Saved F2_benchmark_panels.pdf")
