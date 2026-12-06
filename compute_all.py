"""Master read-only computation script for Paper ABC.
Computes all tables, bootstrap CIs, 7-site contrasts, validation-tuned blend + CIs,
LOSO vs in-site comparisons, cross-scenario matrices, MDS coverage, and GPU timing
strictly from saved results, frozen MaskVault masks, and saved checkpoints.
No model training. Writes outputs only inside paper_ABC/data/.
"""
import glob
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.dataset.loader import TIER_1_SITES, TARGET_VARIABLES
from src.dataset.pipeline import prepare_site_dataset
from src.dataset.windowing import extract_windows
from src.masking.engine import MaskingEngine
from src.masking.vault import MaskVault
from src.models.oda_gain import ODAGAIN
from src.baselines.brits import BRITS
from src.baselines.gru_d import GRUD
from src.baselines.cwgain import CWGAINGP
from src.baselines.saits_csdi import SAITS, CSDIDiffusion
from src.baselines.classical import SeasonalClimatologyImputer
from src.features.temporal import compute_temporal_context
from src.features.run_length import compute_split_run_length
from src.features.co_missing import compute_co_missing_depth
from src.evaluation.metrics import compute_evaluation_metrics

OUT_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(OUT_DIR, exist_ok=True)

SCENARIOS = ["S1", "S2", "S3", "S4"]
SEEDS = [1, 2, 3, 4, 5]
ALL_7_SITES = ["CA-LP1", "US-Me6", "US-UMB", "US-ARM", "US-GLE", "US-ICs", "US-NR1"]

CLASSICAL_MAP = {
    "Median": "median",
    "LOCF": "locf",
    "Linear": "linear",
    "Spline": "spline",
    "Climatology": "climatology",
    "kNN": "knn_5",
    "MICE": "mice",
}
LEARNED_MAP = {
    "BRITS": "BRITS",
    "GRU-D": "GRU_D",
    "GRUI-GAN": "GRUI_GAN",
    "CWGAIN-GP": "CWGAIN_GP",
    "SAITS": "SAITS",
    "CSDI": "CSDI",
}
ODA_ARMS = ["A0-BCE", "A0-WGAN", "A0+tau-BCE", "A0+tau-WGAN", "A1", "A2", "A3", "A4"]


def compute_per_window_macro_nrmse(true_raw, pred_raw, mask_M, train_stds_dict):
    N, T, V = true_raw.shape
    stds = np.array([train_stds_dict[v] for v in TARGET_VARIABLES], dtype=np.float64)
    vals = np.empty(N, dtype=np.float64)
    for w in range(N):
        var_nrmses = []
        for j in range(V):
            m = mask_M[w, :, j] > 0.5
            if np.any(m):
                rmse = np.sqrt(np.mean((pred_raw[w, :, j][m] - true_raw[w, :, j][m]) ** 2))
                var_nrmses.append(rmse / stds[j])
        vals[w] = float(np.mean(var_nrmses)) if var_nrmses else np.nan
    return vals


def site_clustered_bootstrap(df_diffs, site_col="site", diff_col="diff", n_boot=10000, seed=42):
    """Site-clustered bootstrap over S sites (equal weight per site after averaging seeds within site)."""
    rng = np.random.default_rng(seed)
    site_means = df_diffs.groupby(site_col)[diff_col].mean()
    sites = list(site_means.index)
    S = len(sites)
    vals = site_means.values
    point = float(np.mean(vals))
    boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, S, size=S)
        boot[b] = float(np.mean(vals[idx]))
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    # Two-sided bootstrap p-value under shift-to-zero or direct sign proportion
    p_two = float(2.0 * min(np.mean(boot <= 0.0), np.mean(boot >= 0.0)))
    p_two = min(1.0, p_two)
    return point, float(ci_lo), float(ci_hi), p_two, int(np.sum(vals > 0)), S


def infer_oda(arm, site, scen, seed, wb, m_batch, r_batch, c_batch, tau_batch, scaler, device):
    ckpt = torch.load(f"checkpoints/experiments/{site}_{scen}_{arm}_seed{seed}.pt", map_location=device, weights_only=False)
    model = ODAGAIN(ablation_id=arm)
    gen_sd = {k[len("generator."):]: v for k, v in ckpt["model_state_dict"].items() if k.startswith("generator.")}
    model.generator.load_state_dict(gen_sd, strict=True)
    model.eval().to(device)
    z = wb.values * m_batch
    preds = []
    with torch.no_grad():
        for i in range(0, len(z), 64):
            _, x_imp = model(
                torch.tensor(z[i:i+64], dtype=torch.float32, device=device),
                torch.tensor(m_batch[i:i+64], dtype=torch.float32, device=device),
                r_hat=torch.tensor(r_batch[i:i+64], dtype=torch.float32, device=device),
                c_hat=torch.tensor(c_batch[i:i+64], dtype=torch.float32, device=device),
                tau=torch.tensor(tau_batch[i:i+64], dtype=torch.float32, device=device),
            )
            preds.append(x_imp.cpu().numpy())
    return scaler.inverse_transform(np.concatenate(preds, axis=0))


def build_split_features(wb, m_batch):
    N, T, V = wb.values.shape
    tau = wb.tau if wb.tau is not None else compute_temporal_context(wb.timestamps)
    max_end = max(e for s, e in wb.window_indices)
    split_m = np.ones((max_end, V), dtype=np.float32)
    for w, (s, e) in enumerate(wb.window_indices):
        split_m[s:e] = m_batch[w]
    split_r = compute_split_run_length(split_m, dt=0.5, window_hours=168.0)
    r_hat = np.stack([split_r[s:e] for s, e in wb.window_indices], axis=0)
    c_hat = compute_co_missing_depth(m_batch, n_vars=V)
    return r_hat, c_hat, tau


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df_mds = pd.read_csv("results/mds_results.csv")

    # 1. Benchmark Tier-1 (18 methods) + Rank reversal + Per-variable + Ablations (50e & 15e)
    rows_t1 = []
    rows_var = []
    for site in TIER_1_SITES:
        for scen in SCENARIOS:
            for seed in SEEDS:
                with open(f"results/baselines/classical_{site}_{scen}_seed{seed}.json", "r", encoding="utf-8") as f:
                    dc = json.load(f)
                for label, key in CLASSICAL_MAP.items():
                    rows_t1.append({"method": label, "site": site, "scenario": scen, "seed": seed,
                                    "nrmse": dc["baselines"][key]["macro_average"]["nrmse"]})
                for v in TARGET_VARIABLES:
                    rows_var.append({"method": label if False else "Climatology", "scenario": scen, "site": site, "seed": seed,
                                     "variable": v, "nrmse": dc["baselines"]["climatology"][v]["nrmse"]})

                for label, key in LEARNED_MAP.items():
                    with open(f"results/baselines/learned_{key}_{site}_{scen}_seed{seed}.json", "r", encoding="utf-8") as f:
                        dl = json.load(f)
                    rows_t1.append({"method": label, "site": site, "scenario": scen, "seed": seed,
                                    "nrmse": dl["test_metrics"]["overall"]["macro_average"]["nrmse"]})
                    if label == "BRITS":
                        for v in TARGET_VARIABLES:
                            rows_var.append({"method": "BRITS", "scenario": scen, "site": site, "seed": seed,
                                             "variable": v, "nrmse": dl["test_metrics"]["overall"][v]["nrmse"]})

                for arm in ODA_ARMS:
                    with open(f"results/experiments/{site}_{scen}_{arm}_seed{seed}.json", "r", encoding="utf-8") as f:
                        do = json.load(f)
                    rows_t1.append({"method": f"ODA-GAIN {arm}", "site": site, "scenario": scen, "seed": seed,
                                    "nrmse": do["test_metrics"]["overall"]["macro_average"]["nrmse"]})
                    if arm in ("A1", "A4"):
                        for v in TARGET_VARIABLES:
                            rows_var.append({"method": f"ODA-GAIN {arm}", "scenario": scen, "site": site, "seed": seed,
                                             "variable": v, "nrmse": do["test_metrics"]["overall"][v]["nrmse"]})

                sub_m = df_mds[(df_mds["site"] == site) & (df_mds["scenario"] == scen) & (df_mds["seed"] == seed)].iloc[0]
                rows_t1.append({"method": "MDS", "site": site, "scenario": scen, "seed": seed,
                                "nrmse": float(sub_m["macro_nrmse"])})
                for v in TARGET_VARIABLES:
                    rows_var.append({"method": "MDS", "scenario": scen, "site": site, "seed": seed,
                                     "variable": v, "nrmse": float(sub_m[f"{v}_nrmse"])})

    df_t1 = pd.DataFrame(rows_t1)
    bench_agg = df_t1.groupby(["method", "scenario"])["nrmse"].agg(["mean", "std"]).reset_index()
    bench_agg.to_csv(os.path.join(OUT_DIR, "benchmark_tier1.csv"), index=False)

    # 18-method rank reversal (excluding intermediate A0+tau, A2, A3 per Section 1 list)
    methods_18 = ["Median", "LOCF", "Linear", "Spline", "Climatology", "kNN", "MICE",
                  "BRITS", "GRU-D", "GRUI-GAN", "CWGAIN-GP", "SAITS", "CSDI", "MDS",
                  "ODA-GAIN A0-BCE", "ODA-GAIN A0-WGAN", "ODA-GAIN A1", "ODA-GAIN A4"]
    df_18 = df_t1[df_t1["method"].isin(methods_18)]
    piv18 = df_18.groupby(["method", "scenario"])["nrmse"].mean().unstack("scenario").loc[methods_18, SCENARIOS]
    ranks18 = piv18.rank(ascending=True, method="min").astype(int)
    rank_out = piv18.copy()
    for s in SCENARIOS:
        rank_out[f"{s}_rank"] = ranks18[s]
    rank_out.reset_index().to_csv(os.path.join(OUT_DIR, "rank_reversal_table.csv"), index=False)

    rr_rows = []
    for scope in ["Pooled"] + TIER_1_SITES:
        sp = piv18 if scope == "Pooled" else df_18[df_18["site"] == scope].groupby(["method", "scenario"])["nrmse"].mean().unstack("scenario").loc[methods_18, SCENARIOS]
        for s in ["S2", "S3", "S4"]:
            tau, tp = kendalltau(sp["S1"], sp[s])
            rho, rp = spearmanr(sp["S1"], sp[s])
            rr_rows.append({"scope": scope, "pair": f"S1_vs_{s}", "kendall_tau": tau, "kendall_p": tp, "spearman_rho": rho, "spearman_p": rp})
    pd.DataFrame(rr_rows).to_csv(os.path.join(OUT_DIR, "rank_correlations.csv"), index=False)

    # Ablation 50ep vs 15ep + exact % reduction A4 vs A0-BCE
    rows_15 = []
    for arm in ODA_ARMS:
        for site in TIER_1_SITES:
            for scen in SCENARIOS:
                for seed in SEEDS:
                    with open(f"results/final_verified_v2/experiments/{site}_{scen}_{arm}_seed{seed}.json", "r", encoding="utf-8") as f:
                        d15 = json.load(f)
                    rows_15.append({"arm": arm, "site": site, "scenario": scen, "seed": seed,
                                    "nrmse": d15["test_metrics"]["overall"]["macro_average"]["nrmse"]})
    df_15 = pd.DataFrame(rows_15)
    ab50 = df_t1[df_t1["method"].str.startswith("ODA-GAIN ")].copy()
    ab50["arm"] = ab50["method"].str.replace("ODA-GAIN ", "", regex=False)
    ab_sum = []
    for arm in ODA_ARMS:
        rec = {"arm": arm}
        for s in SCENARIOS:
            v50 = ab50[(ab50["arm"] == arm) & (ab50["scenario"] == s)]["nrmse"]
            v15 = df_15[(df_15["arm"] == arm) & (df_15["scenario"] == s)]["nrmse"]
            rec[f"50ep_{s}_mean"] = v50.mean()
            rec[f"50ep_{s}_sd"] = v50.std(ddof=1)
            rec[f"15ep_{s}_mean"] = v15.mean()
            rec[f"15ep_{s}_sd"] = v15.std(ddof=1)
        ab_sum.append(rec)
    pd.DataFrame(ab_sum).to_csv(os.path.join(OUT_DIR, "ablation_50_15.csv"), index=False)

    # Per-variable table
    df_var = pd.DataFrame(rows_var)
    df_var.groupby(["scenario", "variable", "method"])["nrmse"].mean().unstack("method").reset_index().to_csv(
        os.path.join(OUT_DIR, "per_variable.csv"), index=False
    )

    # 2. Duration stratified (deduplicating gt_72h vs ge_168h in S2/S3)
    df_dur = pd.read_csv("results/a1_vs_climatology_by_duration.csv")
    dur_agg = df_dur.groupby(["scenario", "duration_bin"], sort=False).agg(
        n_masked_cells_per_seed=("n_masked_cells", lambda x: int(x.sum() / 5)),
        A1=("A1_macro_nrmse", "mean"),
        A1_sd=("A1_macro_nrmse", "std"),
        Climatology=("Climatology_macro_nrmse", "mean"),
        Clim_sd=("Climatology_macro_nrmse", "std"),
        Clim_minus_A1=("diff_Clim_minus_A1", "mean"),
    ).reset_index()
    dur_agg.to_csv(os.path.join(OUT_DIR, "duration_stratified.csv"), index=False)

    # 3. 7-SITE CONTRAST (no training) + Site-clustered bootstrap (S=7 and S=5)
    rows_7 = []
    for site in ALL_7_SITES:
        for scen in SCENARIOS:
            for seed in SEEDS:
                with open(f"results/baselines/classical_{site}_{scen}_seed{seed}.json", "r", encoding="utf-8") as f:
                    dc = json.load(f)
                for m in ["Climatology", "LOCF", "Linear", "kNN", "MICE"]:
                    rows_7.append({"site": site, "scenario": scen, "seed": seed, "method": m,
                                   "nrmse": dc["baselines"][CLASSICAL_MAP[m]]["macro_average"]["nrmse"]})
                for arm in ["A0-BCE", "A4"]:
                    with open(f"results/experiments/{site}_{scen}_{arm}_seed{seed}.json", "r", encoding="utf-8") as f:
                        do = json.load(f)
                    rows_7.append({"site": site, "scenario": scen, "seed": seed, "method": arm,
                                   "nrmse": do["test_metrics"]["overall"]["macro_average"]["nrmse"]})
    df_7 = pd.DataFrame(rows_7)
    df_7.groupby(["site", "scenario", "method"])["nrmse"].agg(["mean", "std"]).reset_index().to_csv(
        os.path.join(OUT_DIR, "seven_site_means.csv"), index=False
    )

    piv7 = df_7.pivot(index=["site", "scenario", "seed"], columns="method", values="nrmse").reset_index()
    c7_rows = []
    for subset_name, site_list in [("All_7_sites", ALL_7_SITES), ("Exclude_small_n_5_sites", ["CA-LP1", "US-Me6", "US-UMB", "US-GLE", "US-NR1"])]:
        sub_p = piv7[piv7["site"].isin(site_list)].copy()
        for ref in ["A0-BCE", "Climatology"]:
            for scen in SCENARIOS:
                s_df = sub_p[sub_p["scenario"] == scen].copy()
                # Sign convention: positive = A4 has LOWER error than ref -> ref - A4
                s_df["diff"] = s_df[ref] - s_df["A4"]
                pt, lo, hi, p_two, k_win, S_cnt = site_clustered_bootstrap(s_df, n_boot=10000, seed=42)
                c7_rows.append({
                    "subset": subset_name, "S_clusters": S_cnt, "scenario": scen,
                    "contrast": f"{ref} - A4 (pos=A4 better)",
                    "A4_site_mean": s_df.groupby("site")["A4"].mean().mean(),
                    "ref_site_mean": s_df.groupby("site")[ref].mean().mean(),
                    "mean_diff": pt, "ci_95_low": lo, "ci_95_high": hi,
                    "bootstrap_p_two": p_two, "sites_A4_better": k_win,
                })
    pd.DataFrame(c7_rows).to_csv(os.path.join(OUT_DIR, "seven_site_contrasts.csv"), index=False)

    # 4. Validation-tuned blend + window-level paired bootstrap CI (TEST windows)
    vault = MaskVault()
    site_data = {}
    for site in TIER_1_SITES:
        prep = prepare_site_dataset(site, ".")
        wb_va = extract_windows(prep.norm_splits["val"], window_length=336, stride=48, is_test=False)
        wb_te = extract_windows(prep.norm_splits["test"], window_length=336, stride=336, is_test=True)
        clim = SeasonalClimatologyImputer()
        clim.fit(prep.raw_splits["train"])
        site_data[site] = {
            "wb_va": wb_va, "true_va": prep.scaler.inverse_transform(wb_va.values),
            "wb_te": wb_te, "true_te": prep.scaler.inverse_transform(wb_te.values),
            "scaler": prep.scaler, "clim": clim,
        }

    w_grid = np.round(np.linspace(0.0, 1.0, 21), 2)
    t_grid = [0.0, 0.5, 2.0, 6.0, 12.0, 24.0, 48.0, 72.0, 168.0, 1e9]
    val_summary = {}
    for scen in SCENARIOS:
        w_scores = {float(w): [] for w in w_grid}
        t_scores = {float(th): [] for th in t_grid}
        for site in TIER_1_SITES:
            sd = site_data[site]
            wb_va, true_va, scaler, clim = sd["wb_va"], sd["true_va"], sd["scaler"], sd["clim"]
            N_va, T, V = wb_va.values.shape
            for seed in SEEDS:
                eng = MaskingEngine(site, scen, seed_idx=seed)
                M_va = np.stack([eng.generate_window_mask(T, V, window_idx=w) for w in range(N_va)], axis=0)
                m_va = 1.0 - M_va
                r_va, c_va, tau_va = build_split_features(wb_va, m_va)
                elapsed_h = r_va * 168.0
                pred_a4 = infer_oda("A4", site, scen, seed, wb_va, m_va, r_va, c_va, tau_va, scaler, device)
                pred_cl = clim.impute(true_va, m_va, wb_va.timestamps)
                for w in w_grid:
                    blend = w * pred_a4 + (1.0 - w) * pred_cl
                    w_scores[float(w)].append(compute_evaluation_metrics(true_va, blend, M_va, scaler.std, TARGET_VARIABLES)["macro_average"]["nrmse"])
                for th in t_grid:
                    sw = np.where(elapsed_h > th, pred_cl, pred_a4)
                    t_scores[float(th)].append(compute_evaluation_metrics(true_va, sw, M_va, scaler.std, TARGET_VARIABLES)["macro_average"]["nrmse"])
        bw = min(w_scores, key=lambda k: np.mean(w_scores[k]))
        bt = min(t_scores, key=lambda k: np.mean(t_scores[k]))
        val_summary[scen] = {"best_w": bw, "val_nrmse_blend": float(np.mean(w_scores[bw])),
                             "best_thresh_h": bt, "val_nrmse_thresh": float(np.mean(t_scores[bt]))}
    with open(os.path.join(OUT_DIR, "blend_validation.json"), "w", encoding="utf-8") as f:
        json.dump(val_summary, f, indent=2)

    # Apply unchanged to test and compute cell means + window-level paired bootstrap CI
    blend_cell_rows = []
    blend_boot_rows = []
    rng_w = np.random.default_rng(42)
    for scen in SCENARIOS:
        bw = val_summary[scen]["best_w"]
        bt = val_summary[scen]["best_thresh_h"]
        win_diffs_clim = []  # per-window (Clim - Blend) across 252 windows (averaged over 5 seeds per window)
        win_diffs_a4 = []    # per-window (A4 - Blend)
        for site in TIER_1_SITES:
            sd = site_data[site]
            wb_te, true_te, scaler, clim = sd["wb_te"], sd["true_te"], sd["scaler"], sd["clim"]
            N_te, T, V = wb_te.values.shape
            site_win_clim = np.zeros((5, N_te), dtype=np.float64)
            site_win_a4 = np.zeros((5, N_te), dtype=np.float64)
            for s_idx, seed in enumerate(SEEDS):
                m_te, M_te, _ = vault.get_test_masks(site, scen, seed, n_windows=N_te, T=T, V=V)
                r_te, c_te, tau_te = build_split_features(wb_te, m_te)
                elapsed_h = r_te * 168.0
                pred_a4 = infer_oda("A4", site, scen, seed, wb_te, m_te, r_te, c_te, tau_te, scaler, device)
                pred_cl = clim.impute(true_te, m_te, wb_te.timestamps)
                pred_bl = bw * pred_a4 + (1.0 - bw) * pred_cl
                pred_sw = np.where(elapsed_h > bt, pred_cl, pred_a4)

                a4_c = compute_evaluation_metrics(true_te, pred_a4, M_te, scaler.std, TARGET_VARIABLES)["macro_average"]["nrmse"]
                cl_c = compute_evaluation_metrics(true_te, pred_cl, M_te, scaler.std, TARGET_VARIABLES)["macro_average"]["nrmse"]
                bl_c = compute_evaluation_metrics(true_te, pred_bl, M_te, scaler.std, TARGET_VARIABLES)["macro_average"]["nrmse"]
                sw_c = compute_evaluation_metrics(true_te, pred_sw, M_te, scaler.std, TARGET_VARIABLES)["macro_average"]["nrmse"]
                blend_cell_rows.append({"scenario": scen, "site": site, "seed": seed, "w": bw, "thresh_h": bt,
                                        "ODA_A4": a4_c, "Climatology": cl_c, "Blend": bl_c, "ThreshSwitch": sw_c})

                w_a4 = compute_per_window_macro_nrmse(true_te, pred_a4, M_te, scaler.std)
                w_cl = compute_per_window_macro_nrmse(true_te, pred_cl, M_te, scaler.std)
                w_bl = compute_per_window_macro_nrmse(true_te, pred_bl, M_te, scaler.std)
                site_win_clim[s_idx] = w_cl - w_bl
                site_win_a4[s_idx] = w_a4 - w_bl
            win_diffs_clim.append(np.nanmean(site_win_clim, axis=0))
            win_diffs_a4.append(np.nanmean(site_win_a4, axis=0))

        wd_c = np.concatenate(win_diffs_clim)
        wd_a = np.concatenate(win_diffs_a4)
        wd_c = wd_c[~np.isnan(wd_c)]
        wd_a = wd_a[~np.isnan(wd_a)]
        n_w = len(wd_c)
        b_c = np.array([np.mean(wd_c[rng_w.integers(0, n_w, size=n_w)]) for _ in range(10000)])
        b_a = np.array([np.mean(wd_a[rng_w.integers(0, n_w, size=n_w)]) for _ in range(10000)])
        sub_c = [r for r in blend_cell_rows if r["scenario"] == scen]
        blend_boot_rows.append({
            "scenario": scen, "w": bw, "thresh_h": bt, "n_windows": n_w,
            "ODA_A4_cell": np.mean([r["ODA_A4"] for r in sub_c]),
            "Clim_cell": np.mean([r["Climatology"] for r in sub_c]),
            "Blend_cell": np.mean([r["Blend"] for r in sub_c]),
            "Thresh_cell": np.mean([r["ThreshSwitch"] for r in sub_c]),
            "Clim_minus_Blend_win": float(np.mean(wd_c)),
            "Clim_minus_Blend_ci_lo": float(np.percentile(b_c, 2.5)),
            "Clim_minus_Blend_ci_hi": float(np.percentile(b_c, 97.5)),
            "A4_minus_Blend_win": float(np.mean(wd_a)),
            "A4_minus_Blend_ci_lo": float(np.percentile(b_a, 2.5)),
            "A4_minus_Blend_ci_hi": float(np.percentile(b_a, 97.5)),
        })
    pd.DataFrame(blend_boot_rows).to_csv(os.path.join(OUT_DIR, "blend_test_bootstrap.csv"), index=False)

    # 5. LOSO vs in-site S4 (all 7 sites)
    loso_rows = []
    for site in ALL_7_SITES:
        l_n, l_r2 = [], []
        ins_n = []
        n_win = None
        for seed in SEEDS:
            with open(f"results/loso/loso_{site}_seed{seed}.json", "r", encoding="utf-8") as f:
                dl = json.load(f)
            tr = dl["test_results"]
            l_n.append(tr["overall"]["macro_average"]["nrmse"])
            l_r2.append(tr["overall"]["macro_average"]["r2"])
            n_win = tr["n_test_windows"]
            with open(f"results/experiments/{site}_S4_A4_seed{seed}.json", "r", encoding="utf-8") as f:
                di = json.load(f)
            ins_n.append(di["test_metrics"]["overall"]["macro_average"]["nrmse"])
        loso_rows.append({
            "site": site, "n_test_windows": n_win,
            "loso_mean": np.mean(l_n), "loso_sd": np.std(l_n, ddof=1),
            "insite_mean": np.mean(ins_n), "insite_sd": np.std(ins_n, ddof=1),
            "insite_minus_loso": np.mean(ins_n) - np.mean(l_n),
            "raw_r2_mean": np.mean(l_r2),
        })
    pd.DataFrame(loso_rows).to_csv(os.path.join(OUT_DIR, "loso_vs_insite.csv"), index=False)

    # 6. Cross-scenario authoritative matrix
    cs_dfs = [pd.read_csv(p) for p in sorted(glob.glob("FINAL_AUDIT_OUTPUT/cross_scenario_corrected/*.csv"))]
    cs_mac = pd.concat(cs_dfs, ignore_index=True)
    cs_mac = cs_mac[cs_mac["variable"] == "macro_average"].copy()
    cs_mac.groupby(["train_scenario", "test_scenario"])["NRMSE"].agg(["mean", "std"]).reset_index().to_csv(
        os.path.join(OUT_DIR, "cross_scenario_50e.csv"), index=False
    )

    # 7. MDS S2 unresolved rate
    s2 = df_mds[(df_mds["site"].isin(TIER_1_SITES)) & (df_mds["scenario"] == "S2")]
    mds_rows = []
    for site in TIER_1_SITES:
        g = s2[s2["site"] == site]
        tm, tu = int(g["total_missing_cells"].sum()), int(g["unresolved"].sum())
        mds_rows.append({"site": site, "total_missing_cells": tm, "unresolved_cells": tu, "unresolved_pct": tu / tm * 100.0})
    tm, tu = int(s2["total_missing_cells"].sum()), int(s2["unresolved"].sum())
    mds_rows.append({"site": "Pooled_Tier1", "total_missing_cells": tm, "unresolved_cells": tu, "unresolved_pct": tu / tm * 100.0})
    pd.DataFrame(mds_rows).to_csv(os.path.join(OUT_DIR, "mds_s2_coverage.csv"), index=False)

    # 8. Efficiency re-timing: torch.cuda.synchronize(), 50 warmup + 500 timed runs (B=1 and B=16)
    eff_rows = []
    if device.type == "cuda":
        for B in [1, 16]:
            T, V = 336, 7
            x = torch.randn(B, T, V, device=device)
            m = (torch.rand(B, T, V, device=device) > 0.2).float()
            z = x * m
            r = torch.rand(B, T, V, device=device)
            c = torch.rand(B, T, 1, device=device)
            tau = torch.randn(B, T, 4, device=device)
            oda_full = ODAGAIN(ablation_id="A4").to(device).eval()
            brits = BRITS(input_dim=7, hidden_dim=128).to(device).eval()
            grud = GRUD(input_dim=7, hidden_dim=128).to(device).eval()
            saits = SAITS(input_dim=7, d_model=64, n_heads=4, n_layers=2).to(device).eval()
            cwg = CWGAINGP(input_dim=7, hidden_dim=128).to(device).eval()
            csdi = CSDIDiffusion(input_dim=7, hidden_dim=64, n_steps=20).to(device).eval()
            specs = [
                ("ODA-GAIN (Gen A4)", oda_full.generator, lambda: oda_full(z, m, r_hat=r, c_hat=c, tau=tau), 500),
                ("BRITS", brits, lambda: brits(z, m, r), 500),
                ("GRU-D", grud, lambda: grud(z, m, r), 500),
                ("SAITS", saits, lambda: saits(z, m), 500),
                ("CWGAIN-GP (Gen)", cwg.generator, lambda: cwg(z, m), 500),
                ("CSDI (n_samples=50)", csdi, lambda: csdi.sample_point_prediction(z, m, n_samples=50), 50),  # 500 CSDI runs would take ~35s*10; check if fast enough at 500 for B=1
            ]
            for name, mod, fn, n_timed in specs:
                if "CSDI" in name and B == 1:
                    n_timed = 500
                n_params = sum(p.numel() for p in mod.parameters())
                with torch.no_grad():
                    for _ in range(50):
                        _ = fn()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(n_timed):
                        _ = fn()
                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                eff_rows.append({
                    "batch_size": B, "model": name, "params": n_params,
                    "n_warmup": 50, "n_timed": n_timed,
                    "ms_per_window": (dt / (n_timed * B)) * 1000.0,
                    "ms_per_call": (dt / n_timed) * 1000.0,
                })
    pd.DataFrame(eff_rows).to_csv(os.path.join(OUT_DIR, "efficiency_benchmark.csv"), index=False)
    print("ALL PAPER_ABC COMPUTATIONS COMPLETE.")

if __name__ == "__main__":
    main()
