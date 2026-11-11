#!/usr/bin/env python
"""Analyse the simple_tag cross-play matrix written by eval_tag_crossplay.py.

Touches per episode for (predator run i, prey run j) is decomposed additively,
    touches[i, j] = mu + a_i + b_j + residual,
which for this balanced 15 x 15 design is just row / column means:
    a_i = mean_j touches[i, j] - mu   (predator strength: + = catches more)
    b_j = mean_i touches[i, j] - mu   (prey weakness:     + = gets caught more)
Prey strength is reported as -b_j. Both are in touches per episode, so the
self-play gap between two configs splits into a predator part and a prey part.

Run from this directory:  python analyse_tag_crossplay.py [stochastic|deterministic]
Reads  ../results/tag_sweep/crossplay/crossplay_<mode>.csv
Writes ../results/tag_sweep/crossplay/crossplay_<mode>_matrix.png   (5x5 config matrix + random anchors)
       ../results/tag_sweep/crossplay/crossplay_<mode>_strength.png (predator / prey strength per config)
       ../results/tag_sweep/crossplay/crossplay_<mode>_summary.csv  (per config numbers)
       ../results/tag_sweep/crossplay/crossplay_<mode>_selfplay.csv (diagonal vs training final values)
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

mode = sys.argv[1] if len(sys.argv) > 1 else "stochastic"
HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "..", "results", "tag_sweep", "crossplay")
FINAL = os.path.join(HERE, "..", "results", "tag_sweep", "tag_ippo_sweep_final.csv")

CFGS = ["A", "B", "C", "D", "E"]
CFG_LABELS = {"A": "A  ep5 mb1", "B": "B  ep10 mb1", "C": "C  ep15 mb1",
              "D": "D  ep10 mb2", "E": "E  ep10 mb4", "random": "random"}
SEEDS = [1, 2, 3]
# reference palette: sequential blue 100 -> 650, ink, categorical slots 1 and 2
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#104281"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
PRED_COLOR, PREY_COLOR = "#2a78d6", "#eb6834"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})

df = pd.read_csv(os.path.join(DIR, "crossplay_%s.csv" % mode))
df["pred_run"] = df["pred_cfg"] + df["pred_seed"].astype(str)
df["prey_run"] = df["prey_cfg"] + df["prey_seed"].astype(str)

learned = df[(df.pred_cfg != "random") & (df.prey_cfg != "random")]
runs = [c + str(s) for c in CFGS for s in SEEDS]
M = learned.pivot(index="pred_run", columns="prey_run", values="touches").loc[runs, runs]
assert M.notna().all().all() and M.shape == (15, 15), "incomplete cross-play matrix"

mu = M.values.mean()
a = M.mean(axis=1) - mu          # predator strength per run
b = M.mean(axis=0) - mu          # prey weakness per run
resid = M.values - mu - a.values[:, None] - b.values[None, :]
ss_tot = ((M.values - mu) ** 2).sum()
var_expl = 1 - (resid ** 2).sum() / ss_tot

# random anchors: learned predators vs random prey, random predators vs learned prey
vs_rand_prey = df[(df.prey_cfg == "random") & (df.pred_cfg != "random")].set_index("pred_run")["touches"]
rand_pred_vs = df[(df.pred_cfg == "random") & (df.prey_cfg != "random")].set_index("prey_run")["touches"]
rand_rand = df[(df.pred_cfg == "random") & (df.prey_cfg == "random")]["touches"].iloc[0]

rows = []
for c in CFGS:
    rr = [c + str(s) for s in SEEDS]
    selfplay = [M.loc[r, r] for r in rr]
    rows.append({
        "config": c,
        "predator_strength": a[rr].mean(), "predator_strength_sd": a[rr].std(ddof=1),
        "prey_strength": -b[rr].mean(), "prey_strength_sd": b[rr].std(ddof=1),
        "selfplay_touches": np.mean(selfplay),
        "pred_vs_all_prey": M.loc[rr].values.mean(),       # predators of c vs every prey
        "prey_vs_all_pred": M[rr].values.mean(),           # every predator vs prey of c
        "pred_vs_random_prey": vs_rand_prey[rr].mean(),
        "random_pred_vs_prey": rand_pred_vs[rr].mean(),
    })
summary = pd.DataFrame(rows)
summary.to_csv(os.path.join(DIR, "crossplay_%s_summary.csv" % mode), index=False)

# self-play diagonal vs the training curve's final values (sanity check)
sp = pd.DataFrame({"run": runs, "crossplay_selfplay": [M.loc[r, r] for r in runs]})
if os.path.exists(FINAL):
    fin = pd.read_csv(FINAL)
    fin["run"] = fin["config"] + fin["seed"].astype(str)
    sp = sp.merge(fin[["run", "touches_per_episode"]].rename(
        columns={"touches_per_episode": "training_final"}), on="run")
    sp["diff"] = sp["crossplay_selfplay"] - sp["training_final"]
sp.to_csv(os.path.join(DIR, "crossplay_%s_selfplay.csv" % mode), index=False)

# ---- figure 1: config-level matrix with random anchors -------------------
labels = CFGS + ["random"]
C = np.full((6, 6), np.nan)
for i, pc in enumerate(labels):
    for j, yc in enumerate(labels):
        sub = df[(df.pred_cfg == pc) & (df.prey_cfg == yc)]
        C[i, j] = sub["touches"].mean()
cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ)
fig, ax = plt.subplots(figsize=(7.2, 6))
im = ax.imshow(C, cmap=cmap, vmin=0, vmax=np.nanmax(C))
for i in range(6):
    for j in range(6):
        v = C[i, j]
        ax.text(j, i, "%.2f" % v, ha="center", va="center", fontsize=9,
                color="white" if v > 0.55 * np.nanmax(C) else INK)
ax.set_xticks(range(6), [CFG_LABELS[l] for l in labels], rotation=30, ha="right")
ax.set_yticks(range(6), [CFG_LABELS[l] for l in labels])
ax.set_xlabel("Prey from config")
ax.set_ylabel("Predators from config")
ax.axhline(4.5, color="white", lw=3)
ax.axvline(4.5, color="white", lw=3)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, shrink=0.8)
cb.set_label("Touches per episode (higher = predators win)")
cb.outline.set_visible(False)
ax.set_title("simple_tag cross-play, IPPO 2M steps (%s actions)\n"
             "mean over 3x3 seed pairs, %d episodes each" % (mode, int(df.episodes.iloc[0])),
             color=INK, fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(DIR, "crossplay_%s_matrix.png" % mode), dpi=150)
plt.close(fig)

# ---- figure 2: predator and prey strength per config ---------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
x = np.arange(len(CFGS))
for ax, vec, sign, color, title in [
        (axes[0], a, 1, PRED_COLOR, "Predator strength (+ = catches more)"),
        (axes[1], b, -1, PREY_COLOR, "Prey strength (+ = caught less)")]:
    means = [sign * vec[[c + str(s) for s in SEEDS]].mean() for c in CFGS]
    ax.bar(x, means, width=0.55, color=color, zorder=2)
    for k, c in enumerate(CFGS):
        pts = [sign * vec[c + str(s)] for s in SEEDS]
        ax.scatter([k] * 3, pts, s=22, color=INK, zorder=3, edgecolor="white", linewidth=1)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, [CFG_LABELS[c] for c in CFGS], rotation=20)
    ax.set_title(title, color=INK, fontsize=10)
    ax.grid(axis="y", color=GRID, zorder=0)
axes[0].set_ylabel("Touches per episode vs. average opponent")
fig.suptitle("Who drives the self-play differences? (bars = mean, dots = seeds; %s actions)" % mode,
             color=INK, fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(DIR, "crossplay_%s_strength.png" % mode), dpi=150)
plt.close(fig)

# ---- console summary --------------------------------------------------------
pd.set_option("display.width", 160)
print("mode: %s, grand mean %.3f touches, additive model explains %.1f%% of variance"
      % (mode, mu, 100 * var_expl))
print("random predators vs random prey: %.3f touches" % rand_rand)
print(summary.round(3).to_string(index=False))
print("\nself-play diagonal vs training final (touches):")
print(sp.round(3).to_string(index=False))
if "diff" in sp:
    print("mean diff %.3f, mean |diff| %.3f" % (sp["diff"].mean(), sp["diff"].abs().mean()))
spread_a = summary.predator_strength.max() - summary.predator_strength.min()
spread_b = summary.prey_strength.max() - summary.prey_strength.min()
print("\nspread across configs: predator %.3f, prey %.3f touches" % (spread_a, spread_b))
