#!/usr/bin/env python
"""Merge the simple_tag sweep learning curves and plot both teams vs timesteps.

In a competitive game one averaged reward is meaningless (better predators and
worse prey look the same), so predators and prey are plotted separately, plus
touches per episode (MADDPG's predator-prey metric; predator return = 10 x touches).

Reads  <results>/tag_sweep/tag_<VARIANT>_<CFG>_ep<EPOCHS>_mb<MB>_seed<SEED>.csv
Writes <results>/tag_sweep/tag_<VARIANT>_sweep_merged.csv  (tidy: one row per run/step)
       <results>/tag_sweep/tag_<VARIANT>_sweep_final.csv   (final values per run)
       <results>/tag_sweep/tag_<VARIANT>_sweep_curves.png  (touches / predator / prey, all configs)
       <results>/tag_sweep/tag_<VARIANT>_sweep_epochs.png  (epochs sweep: 5/10/15 @ mb=1)
       <results>/tag_sweep/tag_<VARIANT>_sweep_minibatches.png (mini-batch sweep: 1/2/4 @ ep=10)

Run from this directory:  python plot_tag_sweep.py [ippo|mappo] [prefix]
(prefix defaults to "tag"; e.g. "tag10M" for the STEPS=10000000 runs in ../results/tag10M_sweep)
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

variant = sys.argv[1] if len(sys.argv) > 1 else "ippo"
prefix = sys.argv[2] if len(sys.argv) > 2 else "tag"
collect_dir = "../results/%s_sweep" % prefix

CFG_LABELS = {
    "A": "epochs=5,  mb=1",
    "B": "epochs=10, mb=1",
    "C": "epochs=15, mb=1",
    "D": "epochs=10, mb=2",
    "E": "epochs=10, mb=4",
}

# the paper's two separate sweeps
EPOCH_SWEEP = ["A", "B", "C"]      # PPO epochs {5, 10, 15} at mini-batches = 1
MINIBATCH_SWEEP = ["B", "D", "E"]  # mini-batches {1, 2, 4} at epochs = 10

METRICS = [("touches_per_episode", "Touches per episode"),
           ("predator_return", "Predator return"),
           ("prey_return", "Prey return")]

# same smoothing / final-value convention as the cooperative results
SMOOTH = 10        # rolling mean over PPO updates, for the plots only
FINAL_FRAC = 0.1   # final value = mean of the last 10% of updates

pattern = re.compile(r"%s_%s_([A-E])_ep(\d+)_mb(\d+)_seed(\d+)\.csv$" % (prefix, variant))

frames = []
for path in sorted(glob.glob(os.path.join(collect_dir, "%s_%s_*_seed*.csv" % (prefix, variant)))):
    m = pattern.search(path.replace(os.sep, "/"))
    if m is None:
        continue
    cfg, epochs, mb, seed = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
    df = pd.read_csv(path)
    df["config"] = cfg
    df["ppo_epoch"] = epochs
    df["mini_batches"] = mb
    df["seed"] = seed
    frames.append(df)

if not frames:
    raise SystemExit("no %s sweep CSVs found in %s" % (variant, collect_dir))

merged = pd.concat(frames, ignore_index=True)
merged = merged.sort_values(["config", "seed", "total_num_steps"]).reset_index(drop=True)
merged.to_csv(os.path.join(collect_dir, "%s_%s_sweep_merged.csv" % (prefix, variant)), index=False)


def final_values(run):
    tail = run.iloc[-max(1, int(len(run) * FINAL_FRAC)):]
    row = {name: tail[name].mean() for name, _ in METRICS}
    # how much the touches swing late in training (non-stationarity symptom)
    row["touches_tail_std"] = tail["touches_per_episode"].std()
    row["touches_peak"] = run["touches_per_episode"].rolling(SMOOTH, min_periods=1).mean().max()
    return pd.Series(row)


final = merged.groupby(["config", "seed"]).apply(final_values).reset_index()
final.to_csv(os.path.join(collect_dir, "%s_%s_sweep_final.csv" % (prefix, variant)), index=False)

smoothed = merged.copy()
for name, _ in METRICS:
    smoothed[name] = (smoothed.groupby(["config", "seed"])[name]
                      .transform(lambda s: s.rolling(SMOOTH, min_periods=1).mean()))


def plot_configs(cfgs, title, fname):
    fig, axes = plt.subplots(1, len(METRICS), figsize=(15, 4.5))
    for ax, (name, label) in zip(axes, METRICS):
        for cfg in cfgs:
            sub = smoothed[smoothed["config"] == cfg]
            stats = sub.groupby("total_num_steps")[name].agg(["mean", "std", "count"]).reset_index()
            ax.plot(stats["total_num_steps"], stats["mean"], label=CFG_LABELS.get(cfg, cfg))
            if (stats["count"] > 1).any():
                ax.fill_between(stats["total_num_steps"],
                                stats["mean"] - stats["std"], stats["mean"] + stats["std"], alpha=0.15)
        ax.set_xlabel("Environment timesteps")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(collect_dir, fname), dpi=150)
    plt.close(fig)


name = variant.upper()
plot_configs(sorted(merged["config"].unique()),
             "simple_tag (%s, 3 predators vs 1 prey%s): PPO epochs / mini-batches"
             % (name, "" if prefix == "tag" else
                ", " + (prefix[3:] + " steps" if prefix[3:-1].isdigit() else prefix)),
             "%s_%s_sweep_curves.png" % (prefix, variant))
plot_configs(EPOCH_SWEEP,
             "simple_tag (%s): PPO epochs {5, 10, 15} (mini-batches = 1)" % name,
             "%s_%s_sweep_epochs.png" % (prefix, variant))
plot_configs(MINIBATCH_SWEEP,
             "simple_tag (%s): mini-batches {1, 2, 4} (PPO epochs = 10)" % name,
             "%s_%s_sweep_minibatches.png" % (prefix, variant))

print("runs per config:")
print(merged.groupby("config")["seed"].nunique().to_string())
print("final values (mean of last %d%% of updates; mean +/- std over seeds):" % int(FINAL_FRAC * 100))
summary = final.groupby("config").agg(["mean", "std"])
cols = [n for n, _ in METRICS] + ["touches_tail_std", "touches_peak"]
for cfg, row in summary.iterrows():
    print("  %s  " % cfg + "  ".join("%s %.2f +/- %.2f" % (c, row[(c, "mean")], row[(c, "std")]) for c in cols))
print("wrote %s_%s_sweep_merged.csv, %s_%s_sweep_final.csv and 3 figures in %s"
      % (prefix, variant, prefix, variant, collect_dir))
