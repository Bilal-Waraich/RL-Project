#!/usr/bin/env python
"""Do self-play predators ever learn to catch an outside prey?

Self-play runs (tagstd: predators and prey trained together) are scored over training
against EPyMARL's frozen prey, and compared with predators trained against that prey
from the start (tagfixprey) at the same number of steps.

Input:  eval_tag_crossplay.py --baseline tagstd     --standard_mpe --episodes 500 --independent_seeds
        eval_tag_crossplay.py --baseline tagfixprey --standard_mpe --episodes 100 --independent_seeds --skip_missing
        (every 500k-step snapshot of every run vs the frozen prey, sampled actions)
        ../results/tagstd_sweep/tagstd_ippo_sweep_merged.csv (self-play touches during training)

Run from this directory:  python analyse_tag_selfplay_vs_epymarl.py [stochastic|deterministic]
Writes ../results/tagstd_sweep/baseline/selfplay_vs_epymarl_<mode>.png and _summary.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

mode = sys.argv[1] if len(sys.argv) > 1 else "stochastic"
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
STD = os.path.join(RES, "tagstd_sweep", "baseline", "baseline_%s.csv" % mode)
FIX = os.path.join(RES, "tagfixprey_sweep", "baseline", "baseline_%s.csv" % mode)
MERGED = os.path.join(RES, "tagstd_sweep", "tagstd_ippo_sweep_merged.csv")
OUT = os.path.join(RES, "tagstd_sweep", "baseline")

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CFG_COLOR = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "D": "#eda100", "E": "#e87ba4"}
CFG_LABEL = {"A": "A  ep5 mb1", "B": "B  ep10 mb1", "C": "C  ep15 mb1", "D": "D  ep10 mb2", "E": "E  ep10 mb4"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})


def snapshot_curves(path):
    df = pd.read_csv(path)
    rand = df[df.pred_cfg == "random"].touches
    df = df[(df.pred_cfg != "random") & (df.pred_step >= 0)]
    out = {cfg: g.pivot(index="pred_step", columns="pred_seed", values="touches").sort_index().dropna()
           for cfg, g in df.groupby("pred_cfg")}
    return out, (rand.iloc[0] if len(rand) else np.nan), int(df.episodes.iloc[0])


std, rand_std, eps_std = snapshot_curves(STD)
fix, _, eps_fix = snapshot_curves(FIX) if os.path.exists(FIX) else ({}, np.nan, 0)
cfgs = sorted(std)
last_step = max(int(c.index.max()) for c in std.values())

rows = []
for cfg in cfgs:
    c = std[cfg]
    row = {"config": cfg, "seeds": c.shape[1]}
    for step in c.index:
        row["selfplay_pred_vs_epymarl_%dk" % (step // 1000)] = c.loc[step].mean()
    row["selfplay_best"] = c.mean(axis=1).max()
    row["selfplay_best_at_step"] = int(c.mean(axis=1).idxmax())
    row["selfplay_final_sd"] = c.iloc[-1].std(ddof=1)
    if cfg in fix:
        f = fix[cfg]
        f = f[f.index <= last_step + 1000]
        if not f.empty:
            row["fixprey_pred_vs_epymarl_at_%dk" % (f.index.max() // 1000)] = f.iloc[-1].mean()
            row["fixprey_seeds"] = f.shape[1]
    rows.append(row)
summary = pd.DataFrame(rows)
summary.to_csv(os.path.join(OUT, "selfplay_vs_epymarl_%s_summary.csv" % mode), index=False)

# ---- figure: two panels, shared y (touches per episode) ------------------------------
merged = pd.read_csv(MERGED) if os.path.exists(MERGED) else None
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
ax = axes[0]
if merged is not None:
    xcol = "env_steps" if "env_steps" in merged else merged.columns[0]
    for cfg in cfgs:
        g = merged[merged.config == cfg]
        m = g.groupby(xcol).touches_per_episode.mean().rolling(15, min_periods=1).mean()
        ax.plot(m.index, m.values, color=CFG_COLOR[cfg], lw=2, label=CFG_LABEL[cfg])
ax.set_title("Self-play: touches against their own co-trained prey", color=INK, fontsize=10)
ax.set_ylabel("Touches per episode")
ax.set_xlabel("Environment timesteps")
ax.grid(color=GRID)
ax.legend(frameon=False, fontsize=8)

ax = axes[1]
for cfg in cfgs:
    c = std[cfg]
    x = np.r_[0, c.index.values]
    m = np.r_[rand_std, c.mean(axis=1).values]
    sd = np.r_[0, c.std(axis=1, ddof=0).values]
    ax.plot(x, m, color=CFG_COLOR[cfg], lw=2, marker="o", ms=5, mec="white", mew=1.5,
            label="self-play " + CFG_LABEL[cfg])
    ax.fill_between(x, m - sd, m + sd, color=CFG_COLOR[cfg], alpha=0.12, lw=0)
for cfg in cfgs:
    if cfg in fix:
        f = fix[cfg]
        f = f[f.index <= last_step + 1000]
        if not f.empty:
            ax.plot(np.r_[0, f.index.values], np.r_[rand_std, f.mean(axis=1).values], color=CFG_COLOR[cfg],
                    lw=1.5, ls="--")
ax.plot([], [], color=INK2, lw=1.5, ls="--", label="dashed: trained against this prey (same config)")
ax.axhline(rand_std, color=GRID, lw=2, label="random predators: %.3f" % rand_std)
ax.set_title("Same predators against EPyMARL's frozen prey", color=INK, fontsize=10)
ax.set_xlabel("Environment timesteps (snapshots every 500k)")
ax.grid(color=GRID)
ax.legend(frameon=False, fontsize=7.5, loc="upper left", numpoints=1)
fig.suptitle("simple_tag, IPPO, original MPE physics\n(%s actions; self-play snapshots %d episodes, "
             "fixed-prey snapshots %d episodes; band = s.d. over seeds)" % (mode, eps_std, eps_fix),
             color=INK, fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "selfplay_vs_epymarl_%s.png" % mode), dpi=150)

pd.set_option("display.width", 220)
print(summary.round(3).to_string(index=False))
print("random predators vs EPyMARL prey: %.3f touches" % rand_std)
