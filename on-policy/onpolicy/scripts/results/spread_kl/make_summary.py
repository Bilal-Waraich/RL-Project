#!/usr/bin/env python3
"""Build summary.csv (one row per run) from the raw spread_kl files.

Raw files (learning curve, per-update KL trace, meta JSON) are NOT tracked in
git; they live with the sibling backup / feature/kl-diagnostics branch.
This script re-derives the per-run numbers quoted in README.md from them, so
adding more seeds only requires re-running it against the new raw files.

Usage:
    python3 make_summary.py <raw_dir> [out_csv]

<raw_dir> must contain spr_<CFG>_ep<E>_mb<M>_seed<S>_<tag>.csv / _kl.csv /
_meta.json for <tag> in {kllog, klstop00078}. Smoke runs (*_smoke60k*) are
excluded. Standard library only.

Columns:
    run, config, epochs, minibatches, updates_per_iter, seed, phase, mode,
    kl_threshold, steps, envs, final_return, return_last10pct_mean,
    return_last, kl_n_updates, kl_median, kl_p95, kl_mean, kl_max,
    kl_last_update_median, eff_updates_per_iter, kl_early_stops, wall_s,
    repo_commit, raw_learning_curve, raw_kl_trace
- final_return: from the meta JSON (agrees with return_last10pct_mean to ~0.1).
- Pooled README tables (median/p95 across seeds) can be obtained by grouping
  these per-run rows by (phase, config); per-run median/p95 are exact.
"""
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PHASES = {"kllog": "phase1_kllog", "klstop00078": "phase2_klstop00078"}
CFG_RENAME = {"A": "5x1", "B": "10x1", "C": "15x1", "D": "10x2", "E": "10x4"}
CFG_ORDER = {"5x1": 0, "5x2": 1, "15x1": 2, "10x4": 3, "15x2": 4, "15x4": 5}


def pct(data, p):
    s = sorted(data)
    k = (len(s) - 1) * p / 100
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f) if c != f else s[f]


def read_returns(path):
    with open(path) as f:
        return [float(r["average_episode_rewards"]) for r in csv.DictReader(f)]


def read_kl(path):
    vals, by_idx = [], defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            v = float(r["approx_kl"])
            vals.append(v)
            by_idx[int(r["update_idx"])].append(v)
    return vals, by_idx


def main():
    raw = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "summary.csv")
    rows = []
    metas = sorted(
        p for p in raw.glob("*_meta.json") if "smoke60k" not in p.name
    )
    for meta_path in metas:
        stem = meta_path.name[: -len("_meta.json")]
        tag = stem.rsplit("_", 1)[-1]
        if tag not in PHASES:
            continue
        meta = json.loads(meta_path.read_text())
        curve, kl_file = raw / (stem + ".csv"), raw / (stem + "_kl.csv")
        returns = read_returns(curve)
        kl, by_idx = read_kl(kl_file)
        n_iter = len(returns)
        cfg = CFG_RENAME.get(meta["config"], meta["config"])
        rows.append({
            "run": stem,
            "config": cfg,
            "epochs": meta["epochs"],
            "minibatches": meta["minibatches"],
            "updates_per_iter": meta["epochs"] * meta["minibatches"],
            "seed": meta["seed"],
            "phase": PHASES[tag],
            "mode": meta["mode"],
            "kl_threshold": meta["kl_threshold"],
            "steps": meta["steps"],
            "envs": meta["envs"],
            "final_return": meta["final_return"],
            "return_last10pct_mean": statistics.mean(returns[int(n_iter * 0.9):]),
            "return_last": returns[-1],
            "kl_n_updates": len(kl),
            "kl_median": statistics.median(kl),
            "kl_p95": pct(kl, 95),
            "kl_mean": statistics.mean(kl),
            "kl_max": max(kl),
            "kl_last_update_median": statistics.median(by_idx[max(by_idx)]),
            "eff_updates_per_iter": len(kl) / n_iter,
            "kl_early_stops": meta["kl_early_stops"],
            "wall_s": meta["wall_s"],
            "repo_commit": meta["repo_commit"],
            "raw_learning_curve": curve.name,
            "raw_kl_trace": kl_file.name,
        })
    rows.sort(key=lambda r: (r["phase"], CFG_ORDER.get(r["config"], 9), r["seed"]))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} runs to {out}")
    for r in rows:
        print(f"{r['run']:50s} final={float(r['final_return']):8.2f} "
              f"kl_med={float(r['kl_median']):.4f} kl_p95={float(r['kl_p95']):.4f} "
              f"eff={float(r['eff_updates_per_iter']):.2f}")


if __name__ == "__main__":
    main()
