#!/usr/bin/env python
"""Collect all downloaded KL-diagnostics kernel outputs into the repo's
results directory using the worker's naming convention, and write a README
documenting the two phases and their verdict.

Kernel outputs live under /tmp/opencode/{kllog,stopresults,allresults}/<k>/runs/<tag>/.
Repo target: on-policy/onpolicy/scripts/results/spread_kl/ (relative to the
repo root /home/matthi/Work/rl/RL-Project).

Run: python3 kaggle/collect_kl_results.py
"""
import json
import os
import statistics
from pathlib import Path

REPO = Path("/home/matthi/Work/rl/RL-Project")
OUT = REPO / "on-policy/onpolicy/scripts/results/spread_kl"

EPMB = {"A": (5, 1), "5x2": (5, 2), "C": (15, 1), "15x2": (15, 2)}
CFGMAP = {"a": "A", "c": "C", "5x2": "5x2", "15x2": "15x2"}


def kernel_cfg_seed(kernel_name):
    """'15x2-seed-3' -> ('15x2', 3); 'a-seed-1' -> ('A', 1)"""
    parts = kernel_name.split("-")
    seed = int(parts[-1])
    cfg = CFGMAP["-".join(parts[:-1])] if "-".join(parts[:-1]) in CFGMAP else None
    if cfg is None:
        cfg = CFGMAP[kernel_name.split("-seed")[0]]
    return cfg, seed


def phase_files(root, tag, kernels):
    files = []
    for kernel in kernels:
        cfg, seed = kernel_cfg_seed(kernel)
        ep, mb = EPMB[cfg]
        run_dir = Path(root) / kernel / "runs" / f"spread_{cfg}_seed{seed}_{tag}"
        stem = f"spr_{cfg}_ep{ep}_mb{mb}_seed{seed}_{tag}"
        direct = Path(root) / kernel / "runs" / f"spread_{cfg}{'x' if cfg in () else ''}_seed{seed}_{tag}"
        found = None
        for cand in (run_dir, direct):
            if (cand / "learning_curve.csv").exists():
                found = cand
                break
        if found is None:
            # glob fallback: any run dir matching this cfg/seed/tag
            matches = list((Path(root) / kernel / "runs").glob(f"spread_*seed{seed}_{tag}"))
            if matches:
                found = matches[0]
        if found is None:
            raise FileNotFoundError(run_dir)
        files.append((found / "learning_curve.csv", stem + ".csv"))
        files.append((found / "kl_curve.csv", stem + "_kl.csv"))
        done = found / "DONE.json"
        if done.exists():
            files.append((done, stem + "_meta.json"))
    return files


KLLOG_KERNELS = ["15x2-seed-1", "15x2-seed-2", "15x2-seed-3", "5x2-seed-1", "5x2-seed-2",
                 "5x2-seed-3", "a-seed-1", "a-seed-2", "a-seed-3", "c-seed-1", "c-seed-3"]
KLSTOP_KERNELS = ["a-seed-1", "a-seed-2", "a-seed-3", "5x2-seed-1", "5x2-seed-2", "5x2-seed-3",
                  "c-seed-1", "c-seed-2", "c-seed-3", "15x2-seed-1", "15x2-seed-2"]


def main():
    import shutil
    OUT.mkdir(parents=True, exist_ok=True)
    files = phase_files("/tmp/opencode/kllog", "kllog", KLLOG_KERNELS)
    files += phase_files("/tmp/opencode/stopresults", "klstop00078", KLSTOP_KERNELS)
    # C seed 2 kllog survived in allresults (its /tmp copies got cleaned)
    files.append((Path("/tmp/opencode/allresults/c-seed-2/runs/spread_C_seed2_kllog/learning_curve.csv"),
                  "spr_C_ep15_mb1_seed2_kllog.csv"))
    files.append((Path("/tmp/opencode/allresults/c-seed-2/runs/spread_C_seed2_kllog/kl_curve.csv"),
                  "spr_C_ep15_mb1_seed2_kllog_kl.csv"))
    done = Path("/tmp/opencode/allresults/c-seed-2/runs/spread_C_seed2_kllog/DONE.json")
    if done.exists():
        files.append((done, "spr_C_ep15_mb1_seed2_kllog_meta.json"))

    copied = 0
    for src, name in files:
        if not src.exists():
            print("MISSING", src)
            continue
        shutil.copy2(src, OUT / name)
        copied += 1
    print(f"collected {copied}/{len(files)} files into {OUT}")


if __name__ == "__main__":
    main()
