"""F3: Ablation trajectory A0 -> A0+tau -> A1 -> A2/A3/A4 (50ep, Tier-1)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
df = pd.read_csv(os.path.join(ROOT, "data", "ablation_50_15.csv"))
arms = ["A0-BCE", "A0-WGAN", "A0+tau-BCE", "A0+tau-WGAN", "A1", "A2", "A3", "A4"]
df = df.set_index("arm").loc[arms]

plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(6.8, 3.8))
x = np.arange(len(arms))
colors = {"S1": "#0072B2", "S2": "#E69F00", "S3": "#009E73", "S4": "#D55E00"}
markers = {"S1": "o", "S2": "s", "S3": "^", "S4": "D"}

for s in ["S1", "S2", "S3", "S4"]:
    y = df[f"50ep_{s}_mean"].values
    ax.plot(x, y, marker=markers[s], color=colors[s], linewidth=1.8, markersize=5.5, label=s)

ax.axvspan(3.5, 4.5, color="#F0E442", alpha=0.22, label="Recurrent GRU jump")
ax.set_xticks(x)
ax.set_xticklabels(["A0\nBCE", "A0\nWGAN", "A0+τ\nBCE", "A0+τ\nWGAN", "A1\n(GRU)", "A2\n(+r)", "A3\n(+c)", "A4\n(+r+c)"])
ax.set_ylabel("Macro-NRMSE (50 Epochs, n=15)")
ax.set_title("ODA-GAIN Ablation Trajectory: Gains Derive from Harmonic Context and GRU", fontsize=9.5)
ax.set_ylim(0.38, 0.84)
ax.grid(True, linestyle=":", alpha=0.5)
ax.legend(loc="lower left", ncol=5, fontsize=7.5)
plt.tight_layout()
plt.savefig(os.path.join(ROOT, "figures", "F3_ablation_trajectory.pdf"), bbox_inches="tight")
plt.close(fig)
print("Saved F3_ablation_trajectory.pdf")
