# TODOs, Gaps, and Methodological Risks

## Open TODOs Requiring Author Action Before Submission
1. **Compile LaTeX PDF (`main.pdf`):** Neither `pdflatex` nor `bibtex` is installed in this Windows environment (`shutil.which("pdflatex") is None`). Run in Overleaf or a local TeXLive/MiKTeX installation inside `paper_ABC/`:
   ```bash
   pdflatex main.tex
   bibtex main
   pdflatex main.tex
   pdflatex main.tex
   ```
   Target length: 12–16 IEEEtran double-column pages (verify exact page count and float placement after compiling).
2. **Author Metadata & `[AUTHOR TO CHECK]` Markers:** Fill in author names, affiliations, emails, and ORCIDs in `main.tex`, and review all `% [AUTHOR TO CHECK]` margin comments next to judgment sentences.
3. **AmeriFlux Tower DOIs (`Data and Code Availability`):** Look up and insert the exact AmeriFlux dataset DOIs and tower PI citations for `CA-LP1`, `US-Me6`, `US-UMB`, `US-ARM`, `US-GLE`, `US-ICs`, and `US-NR1` (`main.tex` includes a visible `% TODO` marker).
4. **Fix `wang2024cwgain` Author Names in `refs.bib`:** Existing bibliography lists `Wang, Yang and Xu, Xiaoyu and Hu, Ling and Fan, Jianping and Han, Min`, whereas publisher metadata shows `Yunsheng Wang, Xinghan Xu, Lei Hu, Jianchao Fan, and Min Han` (`10.1016/j.knosys.2023.111215`).

## Untested / Unavailable Items & Risks
1. **Non-Tier-1 Learned Baselines & MDS Missing:** `US-ARM`, `US-GLE`, `US-ICs`, and `US-NR1` have saved 50-epoch results only for `ODA-GAIN A0-BCE`, `ODA-GAIN A4`, and the seven classical methods (`Classical` JSONs); they have 0/20 runs for `ODA-GAIN A1`, `ODA-GAIN A0-WGAN`, `BRITS`, `GRU-D`, `GRUI-GAN`, `CWGAIN-GP`, `SAITS`, `CSDI`, and `MDS`. Full 7-site comparisons cannot be extended to those models without new training/runs.
2. **Inconclusive Baselines (`SAITS*`, `CSDI*`):** Under Tier-1 training, SAITS halted early at epochs 1–6 (under-converged) and CSDI lacked temporal diffusion conditioning; both are marked inconclusive (`*`).
3. **Heterogeneous Learning Rates:** Adversarial models (`ODA-GAIN`, `CWGAIN-GP`, `GRUI-GAN`) used `lr=1e-4` whereas `BRITS`, `GRU-D`, `SAITS`, and `CSDI` used `lr=1e-3`.
4. **Tiny Holdout Sets at `US-ARM` ($n=4$) and `US-ICs` ($n=5$):** High raw soil-sensor missingness shrinks contiguous 7-day test windows, causing extreme negative raw $R^2$ (`-14,728.15` and `-1,334.54`). Seven-site analyses report both $S=7$ and $S=5$ (excluding both towers) to mitigate this risk.
5. **LOSO Critic Divergence Confound:** WGAN-GP critic loss diverged negatively during multi-site LOSO training (selecting epoch 2 checkpoints), confounding pure domain-shift conclusions.
6. **Efficiency Re-Timing:** Synchronized single-window CUDA timing (`B=1`, 50 warm-up, 500 timed runs) yielded `~0.75 ms/window` for ODA-GAIN generator `A4` rather than the previously reported `0.054 ms/window` (which came from batched `B=16` runs divided by 16); per benchmark instructions, the suspicious `0.054 ms/window` speed claim is omitted from the manuscript.
7. **Similarity Report PDF Absence:** No external similarity/plagiarism report PDF was found in `FINAL_AUDIT_OUTPUT/` or elsewhere in the workspace; originality was instead enforced from scratch and verified via `paper_ABC/check_overlap.py` against all three legacy manuscripts (`DOUBLE_COLUMN_JOURNAL_PAPER`, `FINAL_MANUSCRIPT_DRAFT`, `FINAL_MANUSCRIPT_DRAFT_V2`).
8. **Downstream Flux Propagation Untested:** Errors are quantified strictly on meteorological drivers without propagating imputed values through ecosystem flux partitioning (`NEE`, `LE`, `H`).
