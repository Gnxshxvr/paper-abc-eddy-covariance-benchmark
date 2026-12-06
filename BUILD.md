# Build Instructions for Paper ABC (`paper_ABC/`)

## 1. Re-running Quantitative Tables & Figures (Optional; Read-Only)
All derived tables, CSVs, and vector PDF figures can be regenerated from saved results, frozen masks (`data_cache/masks/`), checkpoints (`checkpoints/experiments/`), and raw AmeriFlux ZIPs without any model training:

```powershell
cd C:\Users\varga\OneDrive\Desktop\new_gain
python paper_ABC\compute_all.py
python paper_ABC\build_tables.py
python paper_ABC\build_provenance.py
foreach ($f in (Get-ChildItem paper_ABC\figures_src\fig*.py | Sort-Object Name)) { python $f.FullName }
python paper_ABC\check_overlap.py
```

## 2. Compiling `main.tex` to `main.pdf`
`pdflatex` and `bibtex` are not installed on PATH in the current Windows environment (`pdflatex: None`, `bibtex: None`). To compile on Overleaf or any machine with TeX Live / MiKTeX installed:

```bash
cd paper_ABC
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

All required local assets (`IEEEtran.cls`, `IEEEtran.bst`, `refs.bib`, `tables/*.tex`, `figures/F1_*.pdf`–`F7_*.pdf`) are self-contained inside `paper_ABC/`.
