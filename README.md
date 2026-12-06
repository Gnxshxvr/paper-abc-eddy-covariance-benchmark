# Beyond Random Masks: A Hash-Verified Benchmark for Meteorological Gap Filling Under Structured Sensor Outages at Eddy-Covariance Towers

**Authors:** Ganeshvar K S, Nithin S, Abishek Arumugam, Dr. Ayesha SK  
**Affiliation:** School of Computer Science and Engineering, Vellore Institute of Technology, Chennai, India

## About
This repository contains the final submission package, LaTeX sources, compiled PDFs (`main.pdf`, `main_anonymous.pdf`), vector figures, tables, provenance audit, and read-only analysis scripts for **Paper ABC**.

The study benchmarks 18 classical, statistical, and deep-learning imputation methods across 7 AmeriFlux eddy-covariance towers under random MCAR masking (`S1`) versus structured sensor outages (`S2`–`S4`) using SHA-256 hash-verified test masks (`MaskVault`).

## Pipeline Flowchart

```mermaid
flowchart TD
    A["7 AmeriFlux BASE-BADM ZIPs (30-min, 7 Meteorological Drivers)"] --> B["In-Memory QC & Chronological Split (70% Train / 10% Val / 20% Test)"]
    B --> C["Train-Only Z-Score Scaler & Seasonal Climatology Fit"]
    C --> D["336-Step (7-Day) Windowing + MaskVault SHA-256 Frozen Masks (S1-S4)"]
    D --> E1["Panel A: Forward-Causal (LOCF, Climatology, GRU-D, GRUI-GAN, ODA-GAIN A0-A4)"]
    D --> E2["Panel B: Retrospective / Lookahead (Linear, Spline, kNN, MICE, MDS, BRITS, CWGAIN-GP, SAITS*, CSDI*)"]
    E1 --> F["Evaluation on Masked Cells Only (Dimensionless Macro-NRMSE)"]
    E2 --> F
    F --> G1["Claim A: Rank Divergence (S1 vs S2-S4)"]
    F --> G2["Claim B: Ablation & 7-Site Bootstrap (A0 -> A1 -> A4)"]
    F --> G3["Claim C: Decision Guide & Val-Tuned Blend"]
```

## Repository Contents
- `main.pdf` / `main.tex` — Named 12-page IEEEtran manuscript
- `main_anonymous.pdf` / `main_anonymous.tex` — Double-blind anonymized manuscript
- `submission_package.zip` — Self-contained submission archive
- `src/` & `experiments/` — Core pipeline, models, baselines, masking (`MaskVault`), and experiment scripts
- `tables/` — 11 LaTeX tables (`tab01`–`tab10`, `tabA1`)
- `figures/` & `figures_src/` — 7 vector PDF figures (`F1`–`F7`) and Python plotting scripts
- `data/` & `results_provenance.csv` — Derived CSVs and full number-to-source provenance
- `compute_all.py`, `build_tables.py`, `build_provenance.py`, `check_numbers.py`, `check_overlap.py` — Read-only verification and build scripts
- `BUILD.md`, `CLAIMS_CHECKLIST.md`, `VERIFICATION_LOG.md`, `NUMBER_AUDIT.md`, `OVERLAP_REPORT.md`, `SUBMISSION_CHECKLIST.md`

## Dataset Links (AmeriFlux BASE-BADM, CC-BY-4.0)
All raw half-hourly meteorological data originate from the public AmeriFlux portal:
- **CA-LP1** (Lodgepole Pine Stand, v6-5): https://doi.org/10.17190/AMF/1832155 | https://ameriflux.lbl.gov/sites/siteinfo/CA-LP1
- **US-Me6** (Metolius Young Pine Burn, v21-5): https://doi.org/10.17190/AMF/1246128 | https://ameriflux.lbl.gov/sites/siteinfo/US-Me6
- **US-UMB** (Univ. of Mich. Biological Station, v25-5): https://doi.org/10.17190/AMF/1246107 | https://ameriflux.lbl.gov/sites/siteinfo/US-UMB
- **US-ARM** (ARM Southern Great Plains site-Lamont, v15-5): https://doi.org/10.17190/AMF/1246027 | https://ameriflux.lbl.gov/sites/siteinfo/US-ARM
- **US-GLE** (GLEES, v9-5): https://doi.org/10.17190/AMF/1246056 | https://ameriflux.lbl.gov/sites/siteinfo/US-GLE
- **US-ICs** (Imnavait Creek Watershed Wet Sedge Tundra, v13-5): https://doi.org/10.17190/AMF/1246130 | https://ameriflux.lbl.gov/sites/siteinfo/US-ICs
- **US-NR1** (Niwot Ridge Forest LTER NWT1, v26-5): https://doi.org/10.17190/AMF/1246088 | https://ameriflux.lbl.gov/sites/siteinfo/US-NR1
