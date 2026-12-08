# Data & Script Inventory for Report Figures and Tables

- **Python environment for plotting**: `/home/matthi/Work/rl/RL-Project/on-policy/.venv/bin/python` (has `matplotlib 3.5.3`, `numpy 1.18.5`, `pandas`).
- **Source repo**: `/home/matthi/Work/rl/RL-Project` (do NOT put report files or beads inside `RL-Project` VCS).

## 1. Core Reproduction & Ablations (RQ1)
- **Summary**: `/home/matthi/Work/rl/RL-Project/reproduction_runs/results_all.md` and `reproduction_runs/README.md`
- **Per-run curves**: `/home/matthi/Work/rl/RL-Project/reproduction_runs/{spread,reference,comm/relu,comm/tanh}/`
  - Each run folder `<scenario>_<config>_seed<n>/` has `DONE.json`, `summary.json`, `train.log`.
  - Ablations (`5x2`, `15x2`, `15x4`) are in `<game>/ablation_epochs_x_minibatches/`.
  - All 10 seeds per config/scenario (290 runs total on Kaggle CPU, ~670 notebook-hours).
- **Cross-env / mechanism data** (also on `origin/simple-tag` under `on-policy/onpolicy/scripts/results/cross_env/`):
  - `analysis_stdout.txt`, `cells.csv`, `coop_per_seed.csv`, `per_seed.csv`, `profile_corr.csv`, `tests.txt` (includes `|ratio - 1|` and entropy correlations).

## 2. KL Early-Stopping Experiment (E4)
- **Location**: `/home/matthi/Work/rl/RL-Project/on-policy/onpolicy/scripts/results/spread_kl/`
- **Files**: `spr_{A,5x2,C,15x2}_ep*_mb*_seed{1,2,3}_{kllog,klstop00078}.csv` + `_kl.csv` + `_meta.json`
- **Summary script**: `make_summary.py` and `README.md` in `spread_kl/`

## 3. BenchMARL Comparison & Off-Policy Baselines (RQ2)
- **Location**: `/home/matthi/Work/rl/RL-Project/benchmarl_runs/MPE/`
  - `simple_spread/benchmarl_rmappo/` (note: README notes `simple_spread` runs stopped with an error and have no scalar CSVs)
  - `simple_reference/benchmarl_rmappo/` (configs A–E, 3 seeds)
  - `simple_speaker_listener/benchmarl_rmappo/` (Comm ReLU, A–E)
  - `simple_speaker_listener/benchmarl_rmappo_tanh/` (Comm Tanh, A–E, 3 seeds)
  - `simple_speaker_listener/benchmarl_rmappo_tanh_nonorm/` (Comm Tanh without value/advantage normalization)
  - `simple_speaker_listener/compare_tanh_same/` (QMIX, double-Q QMIX variants, MADDPG continuous & Gumbel)
- **Important scaling note** (from `benchmarl_runs/README.md`): BenchMARL logs the **mean** of agents' rewards; `on-policy` logs the **sum**. Multiply BenchMARL returns by `num_agents` (Spread ×3, Reference ×2, Comm ×2) before comparing.

## 4. Competitive Extension: IPPO on `simple_tag` (RQ3)
- **Branch**: `origin/simple-tag` in `/home/matthi/Work/rl/RL-Project` (read via `git show origin/simple-tag:<path>`)
- **Paths on `origin/simple-tag`**:
  - `on-policy/onpolicy/scripts/results/tag_sweep/` (`tag_ippo_{A..E}_ep*_mb*_seed*.csv`, `crossplay/crossplay_{stochastic,deterministic}*.csv`)
  - `on-policy/onpolicy/scripts/results/tagfixprey_sweep/` (predators vs. EPyMARL's frozen MADDPG prey)
  - `on-policy/onpolicy/envs/mpe/scenarios/simple_tag.py` (check `--standard_mpe` physics fix)

## Planned Figures to Regenerate (in `/home/matthi/Work/rl/report/figures/`)
1. `fig1_core_reproduction.pdf`: Learning curves for Spread, Reference, Comm (epochs A/B/C and mini-batches B/D/E), 10 seeds, mean ± std/95% CI, with paper reference values annotated.
2. `fig2_comm_activation.pdf`: Comm Tanh vs. ReLU comparison (configs A–E, highlighting convergence speed and non-converging Tanh seed).
3. `fig3_ablation_grid_mechanism.pdf`: Full 3×3 grid (epochs 5/10/15 × mini-batches 1/2/4) final return & convergence speed + `|ratio - 1|` / entropy mechanism plot.
4. `fig4_kl_stopping.pdf`: Spread KL early-stopping (`0.0078` threshold) vs. no-cap baseline across A (`5x1`), `5x2`, C (`15x1`), `15x2`.
5. `fig5_benchmarl_comparison.pdf`: Original MAPPO vs. BenchMARL (with/without value norm) + off-policy baselines (QMIX, MADDPG) on Comm.
6. `fig6_simple_tag_selfplay_crossplay.pdf`: `simple_tag` self-play learning curves + $25\times 25$ cross-play additive model (predator vs. prey strength effects).
7. `fig7_simple_tag_fixed_prey.pdf`: IPPO predators against EPyMARL's frozen MADDPG prey (configs A–E) with EPyMARL reference lines (per-agent vs. 3-predator sum) + self-play snapshot evaluation.
