#!/usr/bin/env python
"""Compare our predators, trained against EPyMARL's frozen prey, with EPyMARL's Tag results.

Input: eval_tag_crossplay.py --baseline <prefix> --standard_mpe --episodes 100 --independent_seeds
(every snapshot + final model of each seed vs the same frozen prey, sampled actions).

EPyMARL (Papoudakis et al., 2021), protocol we copy:
  * IPPO evaluated with SAMPLED actions (SoftPoliciesSelector always samples, App. I)
  * 100 episodes per evaluation point, one point every 500k steps, 5 seeds, 20M steps
  * "max return" = maximum of the seed-averaged curve; their "+-" is numerically the
    population s.d. over seeds (np.std, ddof=0), not a CI of the mean
  * "average return" = mean over all evaluation points including t = 0
Unit: the author states that the paper's MPE returns are divided by the number of agents
(github.com/uoe-agents/epymarl/issues/29), so their Tag value = per-predator return =
10 x touches. Their code logs the sum over the 3 predators (30 x touches); in case the
division was not applied to Tag, both readings are shown. Everything here is in touches
per episode (contact pairs summed over the 25 steps), which is unit-free.

Reference: Table 7 (IPPO, no parameter sharing, matches our separate policies) 18.46 +- 5.19;
Table 3 (IPPO with sharing) 19.44 +- 2.94; average returns (Tables 8 / 6) 11.90 / 13.60.

Run from this directory:  python analyse_tag_baseline.py [prefix] [stochastic|deterministic]
Reads  ../results/<prefix>_sweep/baseline/baseline_<mode>.csv
Writes ../results/<prefix>_sweep/baseline/baseline_<mode>_summary.csv and _curve.png
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

prefix = sys.argv[1] if len(sys.argv) > 1 else "tagfixprey"
mode = sys.argv[2] if len(sys.argv) > 2 else "stochastic"
HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "..", "results", "%s_sweep" % prefix, "baseline")

N_PRED = 3
EPY_NS = {"max": 18.46, "band": 5.19, "avg": 11.90, "avg_band": 3.31, "n": 5}   # Table 7 / 8
EPY_SH = {"max": 19.44, "band": 2.94, "avg": 13.60, "avg_band": 2.95, "n": 5}   # Table 3 / 6
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
OURS, REF = "#2a78d6", "#eb6834"


def band_and_ci(vals):
    vals = np.asarray(vals, dtype=float)
    n = len(vals)
    band = vals.std(ddof=0)                                   # EPyMARL-style "+-"
    ci = stats.t.ppf(0.975, n - 1) * vals.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return band, ci


def welch_vs_epymarl(vals_touches, epy, unit):
    """Welch t-test of our per-seed touches vs EPyMARL's 5 seeds (sample s.d. = band * sqrt(n/(n-1)))."""
    m2 = epy["max"] / unit
    s2 = epy["band"] / unit * np.sqrt(epy["n"] / (epy["n"] - 1))
    v = np.asarray(vals_touches, dtype=float)
    m1, s1, n1, n2 = v.mean(), v.std(ddof=1), len(v), epy["n"]
    se = np.sqrt(s1 ** 2 / n1 + s2 ** 2 / n2)
    t = (m1 - m2) / se
    dof = se ** 4 / ((s1 ** 2 / n1) ** 2 / (n1 - 1) + (s2 ** 2 / n2) ** 2 / (n2 - 1))
    return t, 2 * stats.t.sf(abs(t), dof)


df = pd.read_csv(os.path.join(DIR, "baseline_%s.csv" % mode))
rand = df[df.pred_cfg == "random"]
rand_touch = rand.touches.iloc[0] if len(rand) else np.nan
df = df[df.pred_cfg != "random"].copy()

rows = []
fig, ax = plt.subplots(figsize=(8.5, 4.8))
for cfg, g in df.groupby("pred_cfg"):
    snaps = g[g.pred_step >= 0]
    curve = snaps.pivot(index="pred_step", columns="pred_seed", values="touches").sort_index().dropna()
    n = curve.shape[1]
    mean = curve.mean(axis=1)
    final = g[g.pred_step < 0].set_index("pred_seed")["touches"]
    for budget in sorted(b for b in {10_000_000, int(curve.index.max())} if b <= curve.index.max()):
        c = curve[curve.index <= budget + 1000]
        if c.empty:
            continue
        m = c.mean(axis=1)
        best = m.idxmax()
        vals = c.loc[best]
        band, ci = band_and_ci(vals)
        # average over evaluation points incl. t = 0 (untrained predators ~ random predators)
        avg_per_seed = (c.sum(axis=0) + rand_touch) / (len(c) + 1)
        avg_band, avg_ci = band_and_ci(avg_per_seed)
        row = {"config": cfg, "budget_steps": int(c.index.max()), "seeds": n, "eval_points": len(c),
               "max_touches": m.max(), "max_band_sd0": band, "max_ci95": ci, "max_at_step": int(best),
               "avg_touches": avg_per_seed.mean(), "avg_band_sd0": avg_band,
               "final_touches": final.mean(), "final_band_sd0": band_and_ci(final)[0],
               "last4_touches": c.iloc[-4:].mean(axis=1).mean()}
        for name, unit in (("per_agent", 10.0), ("team_sum", 10.0 * N_PRED)):
            t, pval = welch_vs_epymarl(vals, EPY_NS, unit)
            row["welch_p_vs_epymarl_ns_%s" % name] = pval
        rows.append(row)
    ax.plot(curve.index, mean, color=OURS, lw=2, label="ours: IPPO config %s (mean of %d seeds)" % (cfg, n))
    ax.fill_between(curve.index, mean - curve.std(axis=1, ddof=0), mean + curve.std(axis=1, ddof=0),
                    color=OURS, alpha=0.15)
ax.axhline(EPY_NS["max"] / 10, color=REF, lw=1.5, ls="--",
           label="EPyMARL IPPO (no sharing) max, per-agent reading: %.2f" % (EPY_NS["max"] / 10))
ax.axhline(EPY_NS["max"] / 30, color=REF, lw=1.5, ls=":",
           label="same, if it were the 3-predator sum: %.2f" % (EPY_NS["max"] / 30))
if len(rand):
    ax.axhline(rand_touch, color=INK2, lw=1, label="random predators: %.3f" % rand_touch)
ax.set_xlabel("Environment timesteps")
ax.set_ylabel("Touches per episode vs frozen EPyMARL prey")
ax.grid(color=GRID)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("simple_tag, predators trained against EPyMARL's frozen prey\n"
             "(%s actions, %d episodes per point, band = s.d. over seeds)"
             % (mode, int(df.episodes.iloc[0])), color=INK, fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(DIR, "baseline_%s_curve.png" % mode), dpi=150)

summary = pd.DataFrame(rows)
summary.to_csv(os.path.join(DIR, "baseline_%s_summary.csv" % mode), index=False)
pd.set_option("display.width", 200)
print(summary.round(3).to_string(index=False))
print("random predators vs frozen prey: %.3f touches/episode" % rand_touch)
for name, e in (("IPPO no sharing (Tab 7/8)", EPY_NS), ("IPPO sharing (Tab 3/6)", EPY_SH)):
    print("EPyMARL %s: max %.2f +- %.2f -> %.3f touches (per agent) or %.3f (team sum); average %.2f"
          % (name, e["max"], e["band"], e["max"] / 10, e["max"] / 30, e["avg"]))
