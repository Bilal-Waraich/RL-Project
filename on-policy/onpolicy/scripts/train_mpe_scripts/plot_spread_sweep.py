#!/usr/bin/env python
"""Merge the spread sweep learning curves and plot episode reward vs timesteps.

Reads  <results>/spread_sweep/spr_<CFG>_ep<EPOCHS>_mb<MB>_seed<SEED>.csv
Writes <results>/spread_sweep/spread_sweep_merged.csv   (tidy: one row per run/step)
       <results>/spread_sweep/spread_sweep_curves.csv   (mean/std per config/step)
       <results>/spread_sweep/spread_sweep_curves.png   (all configs, mean +/- std)
       <results>/spread_sweep/spread_sweep_epochs.png   (epochs sweep: 5/10/15 @ mb=1)
       <results>/spread_sweep/spread_sweep_minibatches.png (mini-batch sweep: 1/2/4 @ ep=10)

Run from this directory:  python plot_spread_sweep.py
"""
import glob
import os
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

collect_dir = "../results/spread_sweep"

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

pattern = re.compile(r"spr_([A-E])_ep(\d+)_mb(\d+)_seed(\d+)\.csv$")

frames = []
for path in sorted(glob.glob(os.path.join(collect_dir, "spr_*_seed*.csv"))):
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
    raise SystemExit("no sweep CSVs found in %s" % collect_dir)

merged = pd.concat(frames, ignore_index=True)
merged = merged.sort_values(["config", "seed", "total_num_steps"]).reset_index(drop=True)
merged.to_csv(os.path.join(collect_dir, "spread_sweep_merged.csv"), index=False)

stats = (merged.groupby(["config", "total_num_steps"])["average_episode_rewards"]
         .agg(["mean", "std", "count"]).reset_index())
stats.to_csv(os.path.join(collect_dir, "spread_sweep_curves.csv"), index=False)


def plot_configs(cfgs, title, fname):
    fig, ax = plt.subplots(figsize=(8, 5))
    for cfg in cfgs:
        sub = stats[stats["config"] == cfg]
        ax.plot(sub["total_num_steps"], sub["mean"], label=CFG_LABELS.get(cfg, cfg))
        if (sub["count"] > 1).any():
            ax.fill_between(sub["total_num_steps"],
                            sub["mean"] - sub["std"], sub["mean"] + sub["std"], alpha=0.15)
    ax.set_xlabel("Environment timesteps")
    ax.set_ylabel("Episode reward")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(collect_dir, fname), dpi=150)
    plt.close(fig)


plot_configs(sorted(stats["config"].unique()),
             "simple_spread (spread): PPO epochs / mini-batches",
             "spread_sweep_curves.png")
plot_configs(EPOCH_SWEEP,
             "spread: PPO epochs {5, 10, 15} (mini-batches = 1)",
             "spread_sweep_epochs.png")
plot_configs(MINIBATCH_SWEEP,
             "spread: mini-batches {1, 2, 4} (PPO epochs = 10)",
             "spread_sweep_minibatches.png")

print("runs per config:")
print(merged.groupby("config")["seed"].nunique().to_string())
print("final-step episode reward (mean +/- std):")
last = stats[stats["total_num_steps"] == stats["total_num_steps"].max()]
print(last.set_index("config")[["mean", "std"]].to_string())
print("wrote spread_sweep_merged.csv, spread_sweep_curves.csv and 3 figures in", collect_dir)
