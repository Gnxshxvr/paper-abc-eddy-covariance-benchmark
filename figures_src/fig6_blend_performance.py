"""F6: Validation-tuned blend vs ODA-GAIN A4 vs Climatology per scenario (with 95% CIs)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
df = pd.read_csv(os.path.join(ROOT, "data", "blend_test_bootstrap.csv"))

plt.rcParams.update({"font.size": 8.2, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6))
x = np.arange(len(df))
w = 0.25

# Left panel: Cell-mean NRMSE
ax = axes[0]
ax.bar(x - w, df["ODA_A4_cell"], width=w, label="ODA-GAIN A4", color="#0072B2")
ax.bar(x, df["Clim_cell"], width=w, label="Climatology", color="#E69F00")
ax.bar(x + w, df["Blend_cell"], width=w, label="Val-Tuned Blend", color="#009E73")
ax.set_xticks(x)
ax.set_xticklabels([f"{r['scenario']}\n(w={r['w']:.2f})" for _, r in df.iterrows()])
ax.set_ylabel("Test Macro-NRMSE (Lower is Better)")
ax.set_title("Standalone vs. Validation-Tuned Blend", fontsize=9.2)
ax.set_ylim(0.35, 0.74)
ax.legend(loc="upper left", fontsize=7.5)
ax.grid(axis="y", linestyle=":", alpha=0.5)

# Right panel: Window-level paired diff (Clim - Blend) with 95% bootstrap CI
ax2 = axes[1]
diffs = df["Clim_minus_Blend_win"].values
yerr_lo = diffs - df["Clim_minus_Blend_ci_lo"].values
yerr_hi = df["Clim_minus_Blend_ci_hi"].values - diffs
ax2.errorbar(x, diffs, yerr=[yerr_lo, yerr_hi], fmt="o", color="#009E73", capsize=4, markersize=6, linewidth=1.6, label="Clim - Blend (+ = Blend Better)")
ax2.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
ax2.set_xticks(x)
ax2.set_xticklabels(df["scenario"])
ax2.set_ylabel("Window-Level Macro-NRMSE Gain Over Climatology")
ax2.set_title("Paired Bootstrap 95% CI (252 Windows)", fontsize=9.2)
ax2.grid(True, linestyle=":", alpha=0.5)
for i, v in enumerate(diffs):
    ax2.annotate(f"+{v:.4f}", (x[i], v), textcoords="offset points", xytext=(6, 4), fontsize=7.5)

plt.tight_layout()
plt.savefig(os.path.join(ROOT, "figures", "F6_blend_performance.pdf"), bbox_inches="tight")
plt.close(fig)
print("Saved F6_blend_performance.pdf")
