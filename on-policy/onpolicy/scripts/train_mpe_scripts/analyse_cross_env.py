#!/usr/bin/env python
"""Do the PPO epoch / mini-batch configurations behave the same in the cooperative MPE tasks
and in simple_tag?

Two steps:

  1. python analyse_cross_env.py extract <kaggle reproduction_runs dir>
     Reads the 10-seed cooperative runs of the kaggle-runs branch (runs_index.csv, DONE.json,
     summary.json; the *.pt weights are not needed) and writes the small per-seed table
     ../results/cross_env/coop_per_seed.csv, so that step 2 runs from this branch alone.
     To get the folder without checking the branch out:
         mkdir kaggle && git archive origin/kaggle-runs reproduction_runs | tar -x -C kaggle --exclude='*.pt'

  2. python analyse_cross_env.py
     Adds the simple_tag runs found under ../results (training curves, tensorboard summaries,
     cross-play) and writes ../results/cross_env/:
       per_seed.csv        one row per environment / configuration / seed
       cells.csv           mean, s.d., n, standardized effect vs B (+ bootstrap CI), rank
       profile_corr.csv    agreement of the configuration profiles between environments
       tests.txt           interaction tests and the common-profile ("gain") model
       effects.png         standardized effects per environment + fitted gains
       mechanism.png       policy movement per update vs result, Spread and Tag

Environments ("higher is better" in every one):
  spread, reference, comm   final return (mean of the last 10 % of training points), MAPPO,
                            10 seeds; Comm with ReLU (the released script)
  spread_10M                Spread, final return over the first 10M steps only (same budget as Tag)
  tag_fixprey               IPPO predators vs EPyMARL's frozen prey, touches per episode
                            during training, last 10 % of the first 10M steps
  tag_fixprey_mappo         same with a centralized critic (if those runs exist)
  tag_selfplay_pred         self-play runs (2M): predator strength from the 25 x 25 cross-play
                            (row mean - grand mean); measures the predators, not the game outcome
  tag_selfplay_touches      self-play final touches (game outcome; shown, not used in the tests)

Bootstrap CIs resample seeds within each cell and keep each environment's s.d. fixed.

Standardization: every environment is put on the scale of its own seed noise. With the pooled
within-configuration s.d. s_e, the effect of configuration c is d = (mean_c - mean_B) / s_e.

Tests (on z = (x - grand mean_e) / s_e, so every environment has residual s.d. about 1):
  additive  z ~ env + config                 (same effect sizes everywhere)
  gain      z ~ env + gain_env * profile_cfg (same pattern, environment-specific amplitude;
                                              gain 0 = the configuration does not matter there)
  full      z ~ env x config                 (any pattern)
F tests compare the nested models; a residual bootstrap that keeps each cell's own residuals gives
p-values that do not assume equal variances. The primary comparison is Spread (20M) vs Tag with the
fixed prey (10M); the other pairs and the profile correlations are exploratory (no multiplicity
correction). Rank statistics on 5 configurations cannot go below p = 1/120.
"""
import glob
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.environ.get("CROSS_ENV_OUT", os.path.join(RES, "cross_env"))
TAG_RUNS = os.path.join(RES, "MPE", "simple_tag", "rmappo")
RNG = np.random.default_rng(0)
N_BOOT = 2000

CONFIGS = {"A": (5, 1), "B": (10, 1), "C": (15, 1), "D": (10, 2), "E": (10, 4),
           "5x2": (5, 2), "15x2": (15, 2), "15x4": (15, 4)}
MAIN = ["A", "B", "C", "D", "E"]
# steps until the return stays above the threshold (rolling mean over 5 logged points,
# which reproduces the convergence-speed table of the report)
THRESH = {"spread": -120.0, "reference": -11.0, "comm": -14.0, "tag_fixprey": 0.5, "tag_fixprey_mappo": 0.5}
SPREAD_BUDGETS = [2, 5, 10, 15]          # extra Spread scores over the first N million steps
TAG_BUDGETS = [2, 5]                     # extra Tag fixed-prey scores (full budget is 10M)
ENV_LABEL = {"spread": "Spread (20M)", "spread_10M": "Spread (first 10M)", "reference": "Reference",
             "comm": "Comm (ReLU)", "tag_fixprey": "Tag, fixed prey, IPPO (10M)",
             "tag_fixprey_mappo": "Tag, fixed prey, MAPPO (10M)",
             "tag_fixprey_2M": "Tag, fixed prey, IPPO (first 2M)",
             "tag_selfplay_pred": "Tag self-play (2M): predator\nstrength (cross-play, touches)",
             "tag_fixprey_greedy": "Tag, fixed prey, IPPO (10M)\ngreedy evaluation",
             "tag_fixprey_mappo_greedy": "Tag, fixed prey, MAPPO (10M)\ngreedy evaluation",
             "tag_selfplay_touches": "Tag self-play (2M): touches"}
for _b in SPREAD_BUDGETS:
    ENV_LABEL.setdefault("spread_%dM" % _b, "Spread (first %dM)" % _b)
for _b in TAG_BUDGETS:
    ENV_LABEL.setdefault("tag_fixprey_%dM" % _b, "Tag, fixed prey, IPPO (first %dM)" % _b)
    ENV_LABEL.setdefault("tag_fixprey_mappo_%dM" % _b, "Tag, fixed prey, MAPPO (first %dM)" % _b)
ENV_ORDER = list(ENV_LABEL)
TEST_ENVS = ["spread", "reference", "comm", "tag_fixprey", "tag_fixprey_mappo", "tag_selfplay_pred"]
FIG_ENVS = ["spread", "spread_10M", "reference", "comm", "tag_fixprey", "tag_fixprey_mappo",
            "tag_fixprey_greedy", "tag_fixprey_mappo_greedy", "tag_fixprey_2M", "tag_selfplay_pred",
            "tag_selfplay_touches"]
EXTRA = ["5x2", "15x2"]                  # extra grid points, shown where they exist
# Robustness check, not an exclusion: B seed 2 ends far below the other B seeds in both IPPO and
# MAPPO (its policy entropy collapses earliest), and MAPPO D seed 2 is similarly low. These runs
# dominate Tag's pooled s.d., so every s.d.-unit statement is repeated without them.
SENSITIVITY_DROP = [("tag_fixprey", "B", 2), ("tag_fixprey_mappo", "B", 2), ("tag_fixprey_mappo", "D", 2)]
N_RESID_BOOT = int(os.environ.get("N_RESID_BOOT", 2000))   # lower it for a quick figure check

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CFG_COLOR = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "D": "#eda100", "E": "#e87ba4",
             "5x2": "#8a6fd1", "15x2": "#6b6b6b", "15x4": "#a9a9a9"}


def last10(v):
    v = np.asarray(v, dtype=float)
    return v[-max(1, int(round(len(v) * 0.1))):].mean()


def steps_to_stay_above(steps, vals, thr, window=5):
    """first step after which the rolling mean never falls below thr; NaN = never.
    Returns (step, censored): censored = the crossing lies in the last 5 % of the run, so the
    value is only a lower bound for the true convergence time."""
    sm = pd.Series(vals).rolling(window, min_periods=1).mean().values
    below = np.where(sm < thr)[0]
    if len(below) == 0:
        return float(steps[0]), False
    if below[-1] == len(vals) - 1:
        return np.nan, True                # never stays above
    s = float(steps[below[-1] + 1])
    return s, s > 0.95 * float(steps[-1])


def tb_series(summary, name, agents=None):
    """steps, values of a tensorboard scalar; averaged over the given agent ids if per-agent."""
    if agents is None:
        keys = [k for k in summary if k.endswith("/%s/%s" % (name, name)) and "/agent" not in k.split("/logs/")[-1]]
        if keys:
            a = np.array([[s, v] for _, s, v in summary[keys[0]]])
            return a[:, 0], a[:, 1]
        agents = sorted({int(k.split("/logs/")[-1].split("/")[0][5:]) for k in summary
                         if k.split("/logs/")[-1].startswith("agent") and k.endswith("/%s" % name)})
    arrs = []
    for i in agents:
        keys = [k for k in summary if k.split("/logs/")[-1] == "agent%d/%s/agent%d/%s" % (i, name, i, name)]
        if keys:
            arrs.append(np.array([[s, v] for _, s, v in summary[keys[0]]]))
    if not arrs:
        return None, None
    n = min(len(a) for a in arrs)
    return arrs[0][:n, 0], np.mean([a[:n, 1] for a in arrs], axis=0)


def movement_and_entropy(summary, agents=None, max_step=None):
    s, r = tb_series(summary, "ratio", agents)
    s2, e = tb_series(summary, "dist_entropy", agents)
    if s is None or s2 is None:
        return np.nan, np.nan
    if max_step:
        r, e = r[s <= max_step], e[s2 <= max_step]
    # same proxy as in the report: mean over updates of |mean ratio - 1|
    return float(np.mean(np.abs(r - 1.0))), float(last10(e))


# ---------------------------------------------------------------- step 1: cooperative runs
def extract(kaggle_dir):
    idx = pd.read_csv(os.path.join(kaggle_dir, "runs_index.csv"))
    idx = idx[(idx.status == "done") & idx.scenario.isin(["spread", "reference", "comm_relu"])]
    rows = []
    for _, x in idx.iterrows():
        env = "comm" if x.scenario == "comm_relu" else x.scenario
        folder = os.path.join(kaggle_dir, x.result_folder)
        done = json.load(open(os.path.join(folder, "DONE.json")))
        summary = json.load(open(os.path.join(folder, "summary.json")))
        steps, ret = tb_series(summary, "average_episode_rewards")
        if steps is None:   # separated runner (Comm): per-agent returns, shared reward
            steps, ret = tb_series(summary, "average_episode_rewards", agents=[0])
        mov, ent = movement_and_entropy(summary)
        thr_step, cens = steps_to_stay_above(steps, ret, THRESH[env])
        row = {"env": env, "config": str(x.config), "seed": int(x.seed), "score": float(done["final_return"]),
               "steps_to_thr": thr_step, "steps_censored": cens,
               "movement": mov, "entropy_final": ent, "algo": "mappo"}
        rows.append(row)
        if env == "spread":
            for b in SPREAD_BUDGETS:
                m = steps <= b * 1_000_000 + 1
                movb, entb = movement_and_entropy(summary, max_step=b * 1_000_000 + 1)
                rows.append({"env": "spread_%dM" % b, "config": str(x.config), "seed": int(x.seed),
                             "score": last10(ret[m]), "steps_to_thr": np.nan, "steps_censored": np.nan,
                             "movement": movb, "entropy_final": entb, "algo": "mappo"})
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "coop_per_seed.csv"), index=False)
    print(df.groupby(["env", "config"]).score.agg(["mean", "std", "count"]).round(3))
    print("wrote", os.path.join(OUT, "coop_per_seed.csv"))


# ---------------------------------------------------------------- step 2: simple_tag runs
def cfg_from_run(name):
    """tagfixprey_ippo_A_ep5_mb1_seed1 -> (variant, config, seed); the config follows from epochs / mini-batches"""
    parts = name.split("_")
    seed = int(parts[-1].replace("seed", ""))
    ep, mb = int(parts[-3][2:]), int(parts[-2][2:])
    cfg = {v: k for k, v in CONFIGS.items()}[(ep, mb)]
    return parts[1], cfg, seed


def tag_summary(run):
    paths = sorted(glob.glob(os.path.join(TAG_RUNS, run, "run*", "logs", "summary.json")))
    return json.load(open(paths[-1])) if paths else None


def collect_tag():
    rows = []
    # predators vs the frozen prey (IPPO and, if present, MAPPO), first 10M steps
    for path in sorted(glob.glob(os.path.join(RES, "tagfixprey_sweep", "tagfixprey_*_seed*.csv"))):
        run = os.path.basename(path)[:-4]
        variant, cfg, seed = cfg_from_run(run)
        env = "tag_fixprey" if variant == "ippo" else "tag_fixprey_%s" % variant
        c = pd.read_csv(path)
        c = c[c.total_num_steps <= 10_000_000 + 1]
        if c.total_num_steps.max() < 9_900_000:
            continue                                   # unfinished run
        summ = tag_summary(run)
        mov, ent = movement_and_entropy(summ, agents=[0, 1, 2], max_step=10_000_000 + 1) if summ else (np.nan, np.nan)
        thr_step, cens = steps_to_stay_above(c.total_num_steps.values, c.touches_per_episode.values, THRESH["tag_fixprey"])
        rows.append({"env": env, "config": cfg, "seed": seed, "score": last10(c.touches_per_episode),
                     "steps_to_thr": thr_step, "steps_censored": cens,
                     "movement": mov, "entropy_final": ent, "algo": variant})
        for b in TAG_BUDGETS:
            cb = c[c.total_num_steps <= b * 1_000_000 + 1]
            movb, entb = movement_and_entropy(summ, agents=[0, 1, 2], max_step=b * 1_000_000 + 1) if summ else (np.nan, np.nan)
            rows.append({"env": "%s_%dM" % (env, b), "config": cfg, "seed": seed, "score": last10(cb.touches_per_episode),
                         "steps_to_thr": np.nan, "steps_censored": np.nan,
                         "movement": movb, "entropy_final": entb, "algo": variant})
    # final models vs the frozen prey with greedy (argmax) actions, from eval_tag_crossplay.py --baseline
    # --deterministic (training returns are measured with sampled actions, and the final entropy
    # differs a lot between configs)
    for tag, env in (("ippo7", "tag_fixprey_greedy"), ("mappo", "tag_fixprey_mappo_greedy")):
        path = os.path.join(RES, "tagfixprey_sweep", "baseline", "baseline_deterministic_%s.csv" % tag)
        if not os.path.exists(path):
            continue
        ev = pd.read_csv(path, dtype={"pred_cfg": str})
        ev = ev[(ev.pred_cfg != "random") & (ev.pred_step < 0)]
        for _, r in ev.iterrows():
            rows.append({"env": env, "config": r.pred_cfg, "seed": int(r.pred_seed), "score": float(r.touches),
                         "steps_to_thr": np.nan, "steps_censored": np.nan, "movement": np.nan,
                         "entropy_final": np.nan, "algo": "mappo" if "mappo" in env else "ippo"})
    # self-play: final touches (game outcome) and predator strength from cross-play
    for path in sorted(glob.glob(os.path.join(RES, "tagstd_sweep", "tagstd_ippo_*_seed*.csv"))):
        run = os.path.basename(path)[:-4]
        variant, cfg, seed = cfg_from_run(run)
        c = pd.read_csv(path)
        summ = tag_summary(run)
        mov, ent = movement_and_entropy(summ, agents=[0, 1, 2]) if summ else (np.nan, np.nan)
        rows.append({"env": "tag_selfplay_touches", "config": cfg, "seed": seed, "score": last10(c.touches_per_episode),
                     "steps_to_thr": np.nan, "movement": mov, "entropy_final": ent, "algo": "ippo"})
    cp_path = os.path.join(RES, "tagstd_sweep", "crossplay", "crossplay_stochastic.csv")
    if os.path.exists(cp_path):
        cp = pd.read_csv(cp_path)
        cp = cp[cp.pred_cfg.isin(MAIN) & cp.prey_cfg.isin(MAIN)]
        M = cp.pivot_table(index=["pred_cfg", "pred_seed"], columns=["prey_cfg", "prey_seed"], values="touches")
        assert not M.isna().any().any(), "cross-play matrix incomplete"
        strength = M.mean(axis=1) - M.values.mean()   # least squares for a complete balanced design
        for (cfg, seed), v in strength.items():
            rows.append({"env": "tag_selfplay_pred", "config": cfg, "seed": int(seed), "score": float(v),
                         "steps_to_thr": np.nan, "movement": np.nan, "entropy_final": np.nan, "algo": "ippo"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- statistics
def pooled_sd(g):
    s = g.groupby("config").score
    var, n = s.var(ddof=1), s.count()
    ok = n > 1
    return float(np.sqrt(((n[ok] - 1) * var[ok]).sum() / (n[ok] - 1).sum()))


def effects(g, cfgs, sd=None):
    sd = pooled_sd(g) if sd is None else sd
    m = g.groupby("config").score.mean()
    return {c: (m[c] - m["B"]) / sd for c in cfgs if c in m}, sd


def boot_cells(g, cfgs, sd):
    """resample seeds within each configuration; the s.d. stays fixed (with 3 seeds a resampled
    s.d. is often close to 0, which would blow the standardized effects up)"""
    groups = {c: g[g.config == c] for c in cfgs if c in set(g.config)}
    out = []
    for _ in range(N_BOOT):
        b = pd.concat([x.sample(len(x), replace=True, random_state=RNG.integers(1 << 31)) for x in groups.values()])
        out.append(effects(b, cfgs, sd)[0])
    return pd.DataFrame(out)


def fit_gain(cell_mean, cell_n, iters=200):
    """cell_mean[e, c] ~ a_e + g_e * h_c, weighted by n; returns a, g, h (h centred, unit norm, sign: g of first env > 0)"""
    W = cell_n.astype(float)
    a = (W * cell_mean).sum(1) / W.sum(1)
    h = (W * (cell_mean - a[:, None])).sum(0) / W.sum(0)
    h = h - h.mean(); h /= np.linalg.norm(h)
    g = np.ones(len(a))
    for _ in range(iters):
        X = cell_mean
        for e in range(len(a)):              # a_e, g_e by weighted LS given h
            A = np.c_[np.ones(len(h)), h]
            w = W[e]
            coef = np.linalg.lstsq(A * np.sqrt(w)[:, None], X[e] * np.sqrt(w), rcond=None)[0]
            a[e], g[e] = coef
        for c in range(len(h)):              # h_c given a, g
            w = W[:, c]
            den = (w * g ** 2).sum()
            h[c] = (w * g * (X[:, c] - a)).sum() / den if den > 0 else 0.0
        shift = h.mean(); a = a + g * shift; h = h - shift
        nrm = np.linalg.norm(h); h /= nrm; g *= nrm
    if g[0] < 0:
        g, h = -g, -h
    return a, g, h


def fit_models(z, ei, ci, E, C, gain_iters=200):
    """fitted cell values and RSS of the full, additive and gain models (unequal n allowed)"""
    N = len(z)
    cell_mean = np.zeros((E, C)); cell_n = np.zeros((E, C))
    for e in range(E):
        for c in range(C):
            m = (ei == e) & (ci == c)
            cell_n[e, c] = m.sum(); cell_mean[e, c] = z[m].mean()
    X = np.zeros((N, E + C - 1)); X[np.arange(N), ei] = 1
    for c in range(1, C):
        X[ci == c, E + c - 1] = 1
    beta = np.linalg.lstsq(X, z, rcond=None)[0]
    add_cells = np.array([[beta[e] + (beta[E + c - 1] if c > 0 else 0) for c in range(C)] for e in range(E)])
    a, g, h = fit_gain(cell_mean, cell_n, iters=gain_iters)
    fitted = {"full": cell_mean, "additive": add_cells, "gain": a[:, None] + g[:, None] * h[None, :]}
    rss = {k: float(((z - v[ei, ci]) ** 2).sum()) for k, v in fitted.items()}
    return fitted, rss, (a, g, h)


K_MODEL = {"full": lambda E, C: E * C, "additive": lambda E, C: E + C - 1, "gain": lambda E, C: 2 * E + C - 2}


def f_stat(rss, small, big, E, C, N):
    df1 = K_MODEL[big](E, C) - K_MODEL[small](E, C)
    df_res = N - K_MODEL["full"](E, C)
    s2 = rss["full"] / df_res
    return ((rss[small] - rss[big]) / df1) / s2, df1, df_res


def interaction_tests(per_seed, envs, cfgs, exclude=(), n_resid_boot=N_RESID_BOOT):
    d = per_seed[per_seed.env.isin(envs) & per_seed.config.isin(cfgs)].copy()
    for e, c, sd_ in exclude:
        d = d[~((d.env == e) & (d.config == c) & (d.seed == sd_))]
    envs = [e for e in envs if e in set(d.env)]
    # s.d. pooled over A-E only, so z units match cells.csv when extra grid points are included
    sds = {e: pooled_sd(d[(d.env == e) & d.config.isin(MAIN)]) for e in envs}
    gm = {e: d[d.env == e].groupby("config").score.mean().mean() for e in envs}
    d["z"] = [(s - gm[e]) / sds[e] for e, s in zip(d.env, d.score)]
    ei = d.env.map({e: i for i, e in enumerate(envs)}).values
    ci = d.config.map({c: i for i, c in enumerate(cfgs)}).values
    z = d.z.values
    E, C, N = len(envs), len(cfgs), len(z)
    fitted, rss, (a, g, h) = fit_models(z, ei, ci, E, C)
    res = {"envs": envs, "cfgs": cfgs, "rss": rss, "df_res": N - E * C, "exclude": list(exclude),
           "gain": dict(zip(envs, g)), "profile": dict(zip(cfgs, h)), "pooled_sd": sds,
           "share_interaction_by_gain": (rss["additive"] - rss["gain"]) / max(rss["additive"] - rss["full"], 1e-12)}
    # F tests (equal variance in z units) and a residual bootstrap that keeps each cell's own
    # residuals (allows unequal variance between cells): data are simulated under the smaller
    # model, both models are refitted, p = share of simulated F >= observed F
    resid = z - fitted["full"][ei, ci]
    cell_idx = {(e, c): np.where((ei == e) & (ci == c))[0] for e in range(E) for c in range(C)}
    infl = {key: np.sqrt(len(ix) / (len(ix) - 1)) if len(ix) > 1 else 1.0 for key, ix in cell_idx.items()}
    for small, big in (("additive", "full"), ("gain", "full"), ("additive", "gain")):
        f, df1, df_res = f_stat(rss, small, big, E, C, N)
        p_f = stats.f.sf(f, df1, df_res)
        exceed = 0
        for _ in range(n_resid_boot):
            zb = fitted[small][ei, ci].copy()
            for key, ix in cell_idx.items():
                zb[ix] += RNG.choice(resid[ix], size=len(ix), replace=True) * infl[key]
            _, rb, _ = fit_models(zb, ei, ci, E, C, gain_iters=40)
            exceed += f_stat(rb, small, big, E, C, N)[0] >= f
        pb = (exceed + 1) / (n_resid_boot + 1)
        res["F_%s_vs_%s" % (small, big)] = (f, df1, p_f, pb, np.sqrt(pb * (1 - pb) / n_resid_boot))
    # bootstrap CIs of the gains and the profile (seeds resampled within cells, s.d. held fixed)
    boots = []
    for _ in range(N_BOOT):
        b = pd.concat([x.sample(len(x), replace=True, random_state=RNG.integers(1 << 31))
                       for _, x in d.groupby(["env", "config"])])
        cm = np.zeros((E, C)); cn = np.zeros((E, C))
        for e_i, e in enumerate(envs):
            be = b[b.env == e]; m = be.groupby("config").score.mean()
            for c_i, c in enumerate(cfgs):
                cm[e_i, c_i] = (m[c] - m.mean()) / sds[e]; cn[e_i, c_i] = (be.config == c).sum()
        _, gb, hb = fit_gain(cm, cn, iters=60)
        if np.dot(hb, h) < 0:                       # align the sign with the point estimate
            gb, hb = -gb, -hb
        boots.append(np.r_[gb, hb])
    boots = np.array(boots)
    res["gain_ci"] = {e: tuple(np.percentile(boots[:, i], [2.5, 97.5])) for i, e in enumerate(envs)}
    res["profile_ci"] = {c: tuple(np.percentile(boots[:, E + i], [2.5, 97.5])) for i, c in enumerate(cfgs)}
    return res


def order_checks(g, cfgs=MAIN):
    """one-sided Welch tests for each adjacent pair (better config first) and the bootstrap
    probability that the seed-resampled means keep exactly the observed order"""
    m = g.groupby("config").score.mean().reindex(cfgs)
    order = list(m.sort_values(ascending=False).index)
    pairs = []
    for hi, lo in zip(order[:-1], order[1:]):
        x, y = g[g.config == hi].score, g[g.config == lo].score
        t, p2 = stats.ttest_ind(x, y, equal_var=False)
        pairs.append((hi, lo, p2 / 2 if t > 0 else 1 - p2 / 2))
    groups = {c: g[g.config == c].score.values for c in cfgs}
    keep = 0
    for _ in range(N_BOOT):
        mb = {c: RNG.choice(v, len(v), replace=True).mean() for c, v in groups.items()}
        keep += all(mb[a] > mb[b] for a, b in zip(order[:-1], order[1:]))
    return order, pairs, keep / N_BOOT


def exact_perm_corr(x, y):
    """Pearson r, Spearman rho, and exact one-sided permutation p-values over all label permutations."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r0, rho0 = stats.pearsonr(x, y)[0], stats.spearmanr(x, y)[0]
    perms = list(itertools.permutations(range(len(y))))
    rs = np.array([stats.pearsonr(x, y[list(p)])[0] for p in perms])
    rhos = np.array([stats.spearmanr(x, y[list(p)])[0] for p in perms])
    return r0, (rs >= r0 - 1e-12).mean(), rho0, (rhos >= rho0 - 1e-12).mean()


# ---------------------------------------------------------------- main analysis
def analyse():
    coop_path = os.path.join(OUT, "coop_per_seed.csv")
    if not os.path.exists(coop_path):
        sys.exit("run 'python analyse_cross_env.py extract <kaggle reproduction_runs dir>' first")
    per_seed = pd.concat([pd.read_csv(coop_path, dtype={"config": str}), collect_tag()], ignore_index=True)
    per_seed["updates"] = [CONFIGS[c][0] * CONFIGS[c][1] for c in per_seed.config]
    per_seed.to_csv(os.path.join(OUT, "per_seed.csv"), index=False)
    envs = [e for e in ENV_ORDER if e in set(per_seed.env)]

    # cells: mean, sd, effect vs B with bootstrap CI, rank, convergence speed
    cells = []
    for e in envs:
        g = per_seed[per_seed.env == e]
        cfgs = [c for c in CONFIGS if c in set(g.config)]
        # s.d. pooled over A-E only, in every environment (the extra grid points exist only for some
        # environments, and Spread 15x4 alone would triple Spread's s.d.); the same s.d. as in the tests
        sd = pooled_sd(g[g.config.isin(MAIN)])
        eff, _ = effects(g, cfgs, sd)
        bt = boot_cells(g, cfgs, sd)
        m_b = g[g.config == "B"].score.mean()
        main_means = g[g.config.isin(MAIN)].groupby("config").score.mean()
        ranks = main_means.rank(ascending=False)
        for c in cfgs:
            x = g[g.config == c]
            cells.append({"env": e, "config": c, "updates": CONFIGS[c][0] * CONFIGS[c][1], "n": len(x),
                          "mean": x.score.mean(), "sd": x.score.std(ddof=1), "pooled_sd_A_E": sd,
                          "effect_vs_B": eff[c], "change_vs_B_pct": 100 * (x.score.mean() - m_b) / abs(m_b), "effect_ci_lo": bt[c].quantile(0.025), "effect_ci_hi": bt[c].quantile(0.975),
                          "rank_among_A_E": ranks.get(c, np.nan),
                          "median_steps_to_thr": x.steps_to_thr.median(),
                          "never_reached": int(x.steps_to_thr.isna().sum()) if e in THRESH else np.nan,
                          "censored": int(x.steps_censored.fillna(False).astype(bool).sum()) if e in THRESH else np.nan,
                          "movement": x.movement.mean(), "entropy_final": x.entropy_final.mean()})
    cells = pd.DataFrame(cells)
    cells.to_csv(os.path.join(OUT, "cells.csv"), index=False)

    # agreement of the A-E profiles between environments
    prof = cells[cells.config.isin(MAIN)].pivot(index="config", columns="env", values="effect_vs_B").loc[MAIN]
    pc = []
    for e1, e2 in itertools.combinations([e for e in FIG_ENVS if e in prof], 2):
        if prof[e1].std() < 1e-12 or prof[e2].std() < 1e-12:
            continue
        r, pr, rho, prho = exact_perm_corr(prof[e1].values, prof[e2].values)
        pc.append({"env1": e1, "env2": e2, "pearson_r": r, "p_r": pr, "spearman_rho": rho, "p_rho": prho})
    pc = pd.DataFrame(pc)
    pc.to_csv(os.path.join(OUT, "profile_corr.csv"), index=False)

    # interaction tests
    test_envs = [e for e in TEST_ENVS if e in envs]
    lines = []

    def report(title, res):
        lines.append("=" * 90); lines.append(title)
        lines.append("environments: " + ", ".join(res["envs"]) + "; configurations: " + ", ".join(res["cfgs"]))
        if res["exclude"]:
            lines.append("without: " + ", ".join("%s %s seed %d" % x for x in res["exclude"]))
        lines.append("pooled A-E s.d.: " + ", ".join("%s %.4g" % (e, v) for e, v in res["pooled_sd"].items()))
        for name in ("F_additive_vs_full", "F_gain_vs_full", "F_additive_vs_gain"):
            f, df1, p, pb, se = res[name]
            lines.append("  %-22s F(%d, %d) = %7.2f   p = %.3g   residual-bootstrap p = %.3g (+- %.3f Monte Carlo)"
                         % (name, df1, res["df_res"], f, p, pb, se))
        lines.append("  share of the interaction captured by the gain model: %.1f %%" % (100 * res["share_interaction_by_gain"]))
        lines.append("  common profile h (unit norm, + = better):")
        for c in res["cfgs"]:
            lo, hi = res["profile_ci"][c]
            lines.append("    %-5s %+6.3f  [%+.3f, %+.3f]" % (c, res["profile"][c], lo, hi))
        lines.append("  gain per environment (amplitude of the common profile, in seed-s.d. units; depends on the"
                     " noisiest cells, see the sensitivity runs):")
        for e in res["envs"]:
            lo, hi = res["gain_ci"][e]
            lines.append("    %-22s %6.2f  [%.2f, %.2f]" % (e, res["gain"][e], lo, hi))
    all_res = interaction_tests(per_seed, test_envs, MAIN)
    report("All environments, configurations A-E", all_res)
    hard = [e for e in test_envs if e not in ("reference", "comm")]
    hard_res = interaction_tests(per_seed, hard, MAIN)
    report("Hard environments only (Spread and Tag), configurations A-E", hard_res)
    for pair in (("spread", "tag_fixprey"), ("spread_10M", "tag_fixprey"), ("spread", "tag_selfplay_pred"),
                 ("tag_fixprey", "tag_selfplay_pred"), ("tag_fixprey_2M", "tag_selfplay_pred"),
                 ("spread", "tag_fixprey_mappo"), ("tag_fixprey", "tag_fixprey_mappo")):
        if all(p in envs for p in pair):
            report("Pair: %s vs %s" % pair, interaction_tests(per_seed, list(pair), MAIN))
    # sensitivity: the low Tag runs (B seed 2 in IPPO and MAPPO, MAPPO D seed 2)
    drop = [x for x in SENSITIVITY_DROP if ((per_seed.env == x[0]) & (per_seed.config == x[1]) & (per_seed.seed == x[2])).any()]
    if drop:
        report("Sensitivity: all environments without the low Tag runs", interaction_tests(per_seed, test_envs, MAIN, exclude=drop))
        for pair in (("spread", "tag_fixprey"), ("spread", "tag_fixprey_mappo"), ("tag_fixprey", "tag_fixprey_mappo")):
            report("Sensitivity: %s vs %s without the low Tag runs" % pair,
                   interaction_tests(per_seed, list(pair), MAIN, exclude=drop))

    # is the order of the means resolved at seed level?
    lines.append("=" * 90); lines.append("Order of the means: one-sided Welch test per adjacent pair; "
                                        "bootstrap probability that the full order survives seed resampling")
    for e in envs:
        g = per_seed[(per_seed.env == e) & per_seed.config.isin(MAIN)]
        order, pairs, keep = order_checks(g)
        lines.append("  %-22s %s   P(order) = %.2f   pairs: %s" % (
            e, ">".join(order), keep, ", ".join("%s>%s p=%.3f" % x for x in pairs)))

    # ranking by training budget (is the A/B difference a matter of timing?)
    lines.append("=" * 90); lines.append("Ranking of the A-E means by training budget (1 = best)")
    for fam in (["spread_%dM" % b for b in SPREAD_BUDGETS] + ["spread"],
                ["tag_fixprey_%dM" % b for b in TAG_BUDGETS] + ["tag_fixprey"],
                ["tag_fixprey_mappo_%dM" % b for b in TAG_BUDGETS] + ["tag_fixprey_mappo"]):
        for e in [x for x in fam if x in envs]:
            m = per_seed[(per_seed.env == e) & per_seed.config.isin(MAIN)].groupby("config").score.mean().reindex(MAIN)
            lines.append("  %-24s %s   (%s)" % (e, ">".join(m.sort_values(ascending=False).index),
                                              ", ".join("%s %.3f" % (c, v) for c, v in m.items())))
    extra = [c for c in ("A", "B", "C", "D", "E", "5x2", "15x2")
             if all(((per_seed.env == e) & (per_seed.config == c)).any() for e in ("spread", "tag_fixprey"))]
    if len(extra) > 5:
        report("Spread vs Tag fixed prey with the extra grid points", interaction_tests(per_seed, ["spread", "tag_fixprey"], extra))
        if drop:
            report("Sensitivity: Spread vs Tag fixed prey with the extra grid points, without the low Tag runs",
                   interaction_tests(per_seed, ["spread", "tag_fixprey"], extra, exclude=drop))
    for pair in (("tag_fixprey", "tag_fixprey_greedy"), ("tag_fixprey_mappo", "tag_fixprey_mappo_greedy"),
                 ("tag_fixprey_greedy", "tag_fixprey_mappo_greedy")):
        if all(p in envs for p in pair):
            report("Pair: %s vs %s" % pair, interaction_tests(per_seed, list(pair), MAIN))

    # paired by seed: the same seed index is used for every configuration (Kaggle sweep and Tag
    # worker), and on Comm and Reference the seed explains most of the within-config variance, so
    # unpaired tests understate small but consistent effects
    lines.append("=" * 90)
    lines.append("Paired by seed: each configuration vs B on the seeds both have (mean difference, + = better; "
                 "wins = seeds where the config beats B; paired t and Wilcoxon p, two-sided)")
    for e in envs:
        g = per_seed[per_seed.env == e]
        if "B" not in set(g.config):
            continue
        piv = g.pivot_table(index="seed", columns="config", values="score")
        main_piv = piv[[c for c in MAIN if c in piv]].dropna()
        if len(main_piv) > 2:
            within = main_piv.sub(main_piv.mean(axis=0), axis=1)
            share = (within.mean(axis=1) ** 2).sum() * main_piv.shape[1] / max((within ** 2).values.sum(), 1e-12)
        else:
            share = np.nan
        parts = []
        for c in [c for c in CONFIGS if c in piv and c != "B"]:
            pr = piv[[c, "B"]].dropna()
            if len(pr) < 3:
                continue
            dlt = pr[c] - pr["B"]
            pt = stats.ttest_rel(pr[c], pr["B"]).pvalue
            pw = stats.wilcoxon(dlt).pvalue if len(pr) >= 6 and (dlt != 0).any() else np.nan
            parts.append("%s %+.3f (%d/%d, t p=%.3g%s)" % (c, dlt.mean(), (dlt > 0).sum(), len(dlt), pt,
                                                       "" if np.isnan(pw) else ", W p=%.3g" % pw))
        lines.append("  %-24s seed share of within-config variance %.2f | %s" % (e, share, "; ".join(parts)))

    # relative size of the effect, in the units of the metric (the s.d. units above depend on noise)
    lines.append("=" * 90)
    lines.append("Relative size: change from the best to the worst A-E configuration, in % of the best mean")
    for e in envs:
        m = per_seed[(per_seed.env == e) & per_seed.config.isin(MAIN)].groupby("config").score.mean()
        if len(m) < 5 or e == "tag_selfplay_pred":      # predator strength is centred at 0
            continue
        best, worst = m.idxmax(), m.idxmin()
        lines.append("  %-24s best %s %.3f, worst %s %.3f: %+.1f %%   (A to E: %+.1f %%)"
                     % (e, best, m[best], worst, m[worst], 100 * (m[worst] - m[best]) / abs(m[best]),
                        100 * (m["E"] - m["A"]) / abs(m["A"])))

    # entropy collapse: within B, does the final entropy order the seeds?
    lines.append("=" * 90)
    lines.append("Final policy entropy and result per seed, configuration B (low entropy = early collapse)")
    for e in ("spread", "tag_fixprey", "tag_fixprey_mappo"):
        g = per_seed[(per_seed.env == e) & (per_seed.config == "B")].sort_values("seed")
        if len(g):
            lines.append("  %-24s %s" % (e, ", ".join("seed %d: entropy %.3f, score %.3f" % (r.seed, r.entropy_final, r.score)
                                                      for r in g.itertuples())))

    # learning speed: steps until the curve stays above the threshold (median over seeds)
    lines.append("=" * 90); lines.append("Learning speed: median steps (M) until the curve stays above the threshold "
                                        "(rolling mean of 5 points; never = some seeds never stay above)")
    sp = cells[cells.config.isin(MAIN) & cells.env.isin(list(THRESH))].pivot(index="config", columns="env",
                                                                            values="median_steps_to_thr").loc[MAIN]
    nev = cells[cells.config.isin(MAIN) & cells.env.isin(list(THRESH))].pivot(index="config", columns="env",
                                                                             values="never_reached").loc[MAIN]
    cen = cells[cells.config.isin(MAIN) & cells.env.isin(list(THRESH))].pivot(index="config", columns="env",
                                                                             values="censored").loc[MAIN]
    lines.append("  (* = some seeds never stay above; + = some seeds cross only in the last 5 % of the run, "
                 "so the value is a lower bound)")
    for e in sp.columns:
        lines.append("  %-20s %s   (thr %s)" % (e, "  ".join("%s %5.2f%s%s" % (c, sp.loc[c, e] / 1e6,
                                                                            "*" if nev.loc[c, e] else "",
                                                                            "+" if cen.loc[c, e] else "")
                                                              for c in MAIN), THRESH[e]))
    for e in sp.columns:          # A vs B, the pair whose speed order matters for the comparison
        a = per_seed[(per_seed.env == e) & (per_seed.config == "A")].steps_to_thr.dropna()
        b = per_seed[(per_seed.env == e) & (per_seed.config == "B")].steps_to_thr.dropna()
        if len(a) > 1 and len(b) > 1:
            lines.append("  %-20s A vs B steps: Mann-Whitney p = %.3f" % (e, stats.mannwhitneyu(a, b).pvalue))
    for e1, e2 in itertools.combinations(sp.columns, 2):
        rho = stats.spearmanr(sp[e1], sp[e2])[0]
        lines.append("  speed ranks %-12s vs %-18s Spearman rho = %+.2f" % (e1, e2, rho))

    # mechanism: policy movement per update vs updates and vs result
    lines.append("=" * 90); lines.append("Policy movement (mean |ratio - 1| over updates) and final entropy")
    for e in envs:
        g = per_seed[(per_seed.env == e) & per_seed.movement.notna()]
        if len(g) < 6:
            continue
        for label, gg in (("all configs", g), ("A-E only", g[g.config.isin(MAIN)])):
            if label == "all configs" and set(g.config) <= set(MAIN):
                continue
            r1 = stats.spearmanr(gg.updates, gg.movement)[0]
            r2 = stats.spearmanr(gg.movement, gg.score)[0]
            r3, p3 = stats.spearmanr(gg.updates, gg.entropy_final)
            # within configuration: does a seed that moves more than its config's average do worse?
            dm = gg.assign(mv=gg.movement - gg.groupby("config").movement.transform("mean"),
                           sc=gg.score - gg.groupby("config").score.transform("mean"))
            r4, p4 = stats.spearmanr(dm.mv, dm.sc)
            lines.append("  %-22s %-11s rho(updates, movement) %+.2f | rho(movement, result) %+.2f | within config %+.2f "
                         "(p %.2f) | rho(updates, final entropy) %+.2f (p %.2f) | n = %d"
                         % (e, label, r1, r2, r4, p4, r3, p3, len(gg)))
        ent = gg.groupby("config").entropy_final.mean().reindex(MAIN)
        lines.append("  %-22s final entropy A-E: %s" % ("", ", ".join("%s %.3f" % (c, v) for c, v in ent.items())))
    open(os.path.join(OUT, "tests.txt"), "w").write("\n".join(lines) + "\n")

    # ---- figure 1: standardized effects per environment + gains
    show = [e for e in FIG_ENVS if e in prof.columns]
    ncol = 4
    nrow = int(np.ceil(len(show) / ncol))
    # effect panels on a grid; the gain panel gets its own wide row (its labels are long)
    fig = plt.figure(figsize=(14, 3.4 * nrow + 3.2))
    gs = fig.add_gridspec(nrow + 1, ncol, height_ratios=[1] * nrow + [0.95])
    axes = [fig.add_subplot(gs[i // ncol, i % ncol]) for i in range(nrow * ncol)]
    shown = MAIN + EXTRA
    ylim = [min(-1, cells[cells.env.isin(show) & cells.config.isin(shown)].effect_ci_lo.min() * 1.1),
            max(1, cells[cells.env.isin(show) & cells.config.isin(shown)].effect_ci_hi.max() * 1.1)]
    for ax, e in zip(axes, show):
        cfg_e = [c for c in shown if ((cells.env == e) & (cells.config == c)).any()]
        cc = cells[(cells.env == e)].set_index("config").loc[cfg_e]
        x = np.arange(len(cfg_e)) + np.array([0.0 if c in MAIN else 0.5 for c in cfg_e])   # gap before extras
        ax.bar(x, cc.effect_vs_B, color=[CFG_COLOR[c] for c in cfg_e], width=0.6, edgecolor="white", linewidth=2)
        ax.errorbar(x, cc.effect_vs_B, yerr=[cc.effect_vs_B - cc.effect_ci_lo, cc.effect_ci_hi - cc.effect_vs_B],
                    fmt="none", ecolor=INK2, lw=1.2, capsize=3)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(cfg_e, fontsize=8)
        ax.set_title("%s\n(n = %s seeds)" % (ENV_LABEL[e], "/".join(str(int(v)) for v in sorted(set(cc.n)))),
                     fontsize=8.5, color=INK)
        ax.set_ylim(ylim); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    for i in range(0, len(show), ncol):
        axes[i].set_ylabel("effect vs B (seed s.d.)\n+ = better")
    # shape panel: the A-E profile of each environment, centred and scaled to unit length, so the
    # shapes can be compared without the s.d. units (which depend on a few noisy seeds)
    ax = fig.add_subplot(gs[nrow, 1:3])
    shape_envs = [e for e in ("spread", "reference", "comm", "tag_fixprey", "tag_fixprey_mappo",
                              "tag_fixprey_greedy", "tag_selfplay_pred") if e in set(cells.env)]
    styles = ["-", "--", ":", "-", "--", "-.", ":"]
    marks = ["o", "s", "^", "D", "v", "P", "X"]
    tones = [INK, INK2, INK2, "#2f6f9f", "#2f6f9f", "#7a9cc0", "#b0563c"]
    for k, e in enumerate(shape_envs):
        m = cells[(cells.env == e)].set_index("config").loc[MAIN, "mean"]
        v = (m - m.mean()).values
        nrm = np.linalg.norm(v)
        if nrm < 1e-12:
            continue
        ax.plot(range(5), v / nrm, ls=styles[k], marker=marks[k], color=tones[k], lw=1.6, ms=6,
                mec="white", mew=1, label=ENV_LABEL[e].replace("\n", " ").replace(" (cross-play, touches)", ""))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(5)); ax.set_xticklabels(MAIN)
    ax.set_ylabel("centred mean, unit length\n+ = better")
    ax.set_title("Shape of the A-E profile per environment (amplitude removed)", fontsize=9, color=INK)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    lax = fig.add_subplot(gs[nrow, 3])            # legend in its own cell (outside legends break tight_layout)
    lax.axis("off")
    lax.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=7.5, loc="center left")
    for ax in axes[len(show):]:
        ax.axis("off")
    fig.suptitle("PPO epochs x mini-batches across environments: effect of each configuration relative to B, "
                 "in units of the seed-to-seed s.d. of each environment (bars: 95% bootstrap CI; 5x2 / 15x2 where run)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "effects.png"), dpi=150)

    # ---- figure 2: movement vs result (Spread, Tag fixed prey)
    mech = [e for e in ("spread", "tag_fixprey", "tag_fixprey_mappo") if e in envs]
    fig, axes = plt.subplots(1, len(mech), figsize=(4.6 * len(mech), 3.8))
    axes = np.atleast_1d(axes)
    for ax, e in zip(axes, mech):
        # 15x4 (Spread only, far off to the right) is left out so that the scales stay readable
        g = per_seed[(per_seed.env == e) & per_seed.movement.notna() & (per_seed.config != "15x4")]
        for c in CONFIGS:
            gc = g[g.config == c]
            if len(gc):
                ax.scatter(gc.movement * 1e3, gc.score, s=36, color=CFG_COLOR[c], edgecolor="white", linewidth=1.2,
                           label="%s (%dx%d)" % (c, *CONFIGS[c]) if c in MAIN else c, zorder=3)
        rho = stats.spearmanr(g.movement, g.score)[0]
        ax.set_title("%s   Spearman rho = %+.2f" % (ENV_LABEL[e], rho), fontsize=9, color=INK)
        ax.set_xlabel("policy movement, mean |ratio - 1| x 1e3")
        ax.set_ylabel("final return" if e.startswith("spread") else "touches per episode")
        ax.grid(color=GRID); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    handles = {}
    for ax in axes:
        for hd, lb in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lb, hd)
    axes[-1].legend(handles.values(), handles.keys(), frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle("Policy movement vs result, one point per seed (Spread 15x4 left out for scale; "
                 "the correlation is mostly between configurations)", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "mechanism.png"), dpi=150)

    pd.set_option("display.width", 220)
    print(cells[cells.config.isin(MAIN)][["env", "config", "n", "mean", "sd", "effect_vs_B", "effect_ci_lo", "effect_ci_hi",
                                          "rank_among_A_E", "median_steps_to_thr", "movement", "entropy_final"]].round(3).to_string(index=False))
    print(pc.round(3).to_string(index=False))
    print("\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "extract":
        extract(sys.argv[2])
    else:
        analyse()
