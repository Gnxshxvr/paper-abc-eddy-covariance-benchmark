"""Builds paper_ABC/results_provenance.csv mapping every number in tables/text to its exact source."""
import csv
import json
import os
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")

rows = []

def add(loc, metric, val, src, script):
    rows.append({"location": loc, "metric": metric, "value": val, "source_file": src, "script_or_key": script})

# 1. Benchmark Tier-1
df_b = pd.read_csv(os.path.join(DATA, "benchmark_tier1.csv"))
for _, r in df_b.iterrows():
    add("Table 2 / Fig 2", f"{r['method']} {r['scenario']} mean±sd", f"{r['mean']:.4f} ± {r['std']:.4f}",
        "paper_ABC/data/benchmark_tier1.csv", "paper_ABC/compute_all.py -> benchmark_tier1")

# 2. Rank correlations
df_rc = pd.read_csv(os.path.join(DATA, "rank_correlations.csv"))
for _, r in df_rc.iterrows():
    add("Table 3 / Fig 1 / Abstract", f"{r['scope']} {r['pair']} tau (p) / rho (p)",
        f"{r['kendall_tau']:.4f} ({r['kendall_p']:.4f}) / {r['spearman_rho']:.4f} ({r['spearman_p']:.4f})",
        "paper_ABC/data/rank_correlations.csv", "paper_ABC/compute_all.py -> scipy.stats.kendalltau, spearmanr")

# 3. Ablation 50ep & 15ep
df_ab = pd.read_csv(os.path.join(DATA, "ablation_50_15.csv"))
for _, r in df_ab.iterrows():
    for s in ["S1", "S2", "S3", "S4"]:
        add("Table 4 / Fig 3", f"{r['arm']} 50ep {s} mean", f"{r[f'50ep_{s}_mean']:.4f}", "paper_ABC/data/ablation_50_15.csv", "compute_all.py")
        add("Table 4", f"{r['arm']} 15ep {s} mean", f"{r[f'15ep_{s}_mean']:.4f}", "paper_ABC/data/ablation_50_15.csv", "compute_all.py")

# 4. Per-variable
df_pv = pd.read_csv(os.path.join(DATA, "per_variable.csv"))
for _, r in df_pv.iterrows():
    for m in ["ODA-GAIN A4", "ODA-GAIN A1", "Climatology", "BRITS", "MDS"]:
        add("Table 5 / Fig 4", f"{r['scenario']} {r['variable']} {m}", f"{r[m]:.4f}", "paper_ABC/data/per_variable.csv", "compute_all.py")

# 5. Duration stratified
df_du = pd.read_csv(os.path.join(DATA, "duration_stratified.csv"))
for _, r in df_du.iterrows():
    add("Table 6 / Sec 5.4", f"{r['scenario']} {r['duration_bin']} A1 vs Clim (diff)",
        f"{r['A1']:.4f} vs {r['Climatology']:.4f} ({r['Clim_minus_A1']:+.4f})",
        "results/a1_vs_climatology_by_duration.csv", "paper_ABC/data/duration_stratified.csv")

# 6. 7-site contrasts
df_7c = pd.read_csv(os.path.join(DATA, "seven_site_contrasts.csv"))
for _, r in df_7c.iterrows():
    add("Table 7 / Fig 5", f"{r['subset']} {r['contrast']} {r['scenario']} diff [CI]",
        f"{r['mean_diff']:+.4f} [{r['ci_95_low']:+.4f}, {r['ci_95_high']:+.4f}]",
        "paper_ABC/data/seven_site_contrasts.csv", "compute_all.py -> site_clustered_bootstrap(seed=42, B=10000)")

# 7. Blend validation & test bootstrap
df_bl = pd.read_csv(os.path.join(DATA, "blend_test_bootstrap.csv"))
for _, r in df_bl.iterrows():
    add("Table 8 / Fig 6", f"{r['scenario']} (w={r['w']:.2f}) A4/Clim/Blend/Thresh + Clim-Blend CI",
        f"{r['ODA_A4_cell']:.4f} / {r['Clim_cell']:.4f} / {r['Blend_cell']:.4f} / {r['Thresh_cell']:.4f} | {r['Clim_minus_Blend_win']:+.4f} [{r['Clim_minus_Blend_ci_lo']:+.4f}, {r['Clim_minus_Blend_ci_hi']:+.4f}]",
        "paper_ABC/data/blend_test_bootstrap.csv", "compute_all.py + blend_validation.json")

# 8. LOSO vs In-site + Supp mixed
df_lo = pd.read_csv(os.path.join(DATA, "loso_vs_insite.csv"))
for _, r in df_lo.iterrows():
    add("Table 9 / Fig 7 / Table A1", f"{r['site']} (n={int(r['n_test_windows'])}) LOSO vs In-Site / raw R2",
        f"{r['loso_mean']:.4f}±{r['loso_sd']:.4f} vs {r['insite_mean']:.4f}±{r['insite_sd']:.4f} / R2={r['raw_r2_mean']:.4f}",
        "paper_ABC/data/loso_vs_insite.csv", "results/loso/loso_*.json & results/experiments/*_S4_A4_*.json")

# 9. Cross-scenario 50e
df_cs = pd.read_csv(os.path.join(DATA, "cross_scenario_50e.csv"))
for _, r in df_cs.iterrows():
    add("Table 10 / Sec 5.6", f"Train {r['train_scenario']} -> Test {r['test_scenario']}",
        f"{r['mean']:.4f} ± {r['std']:.4f}", "paper_ABC/data/cross_scenario_50e.csv", "FINAL_AUDIT_OUTPUT/cross_scenario_corrected/*.csv")

# 10. MDS S2 coverage + S1 missing rate
df_mds = pd.read_csv(os.path.join(DATA, "mds_s2_coverage.csv"))
for _, r in df_mds.iterrows():
    add("Sec 5.1", f"MDS S2 unresolved {r['site']}", f"{int(r['unresolved_cells'])}/{int(r['total_missing_cells'])} ({r['unresolved_pct']:.2f}%)",
        "paper_ABC/data/mds_s2_coverage.csv", "results/mds_results.csv")
add("Abstract / Sec 3.2", "S1 realized missing fraction (15 Tier-1 masks)", "11.57% (11.21%–11.73%)",
    "data_cache/masks/*_S1_seed*.npz", "M_batch.mean()")

out_p = os.path.join(ROOT, "results_provenance.csv")
with open(out_p, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["location", "metric", "value", "source_file", "script_or_key"])
    w.writeheader()
    w.writerows(rows)
print(f"Wrote {len(rows)} provenance rows to {out_p}")
