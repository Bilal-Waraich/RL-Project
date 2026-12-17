# Reproducibility Project Report

TMLR-style reproducibility report for Yu et al. (2022), *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games*.

## Regenerating Figures

From the repository root (`RL-Project/`), run the scripts with the repository's virtual environment (`.venv/` at the repository root, which has matplotlib, pandas, NumPy and SciPy):

```bash
PY=.venv/bin/python
$PY report/scripts/plot_core_and_activation.py
$PY report/scripts/plot_ablation_and_kl.py
$PY report/scripts/plot_benchmarl.py
$PY report/scripts/plot_simple_tag.py
```

All figure data is self-contained inside the repository (`reproduction_runs/`, `benchmarl_runs/`, `on-policy/onpolicy/scripts/results/spread_kl/`, `report/data/`, and `report/notes/paper_curves.json`).

## Compiling the Report Locally

```bash
cd report
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
