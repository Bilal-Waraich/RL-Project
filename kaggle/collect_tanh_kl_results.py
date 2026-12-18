#!/usr/bin/env python3
"""Download and collect completed Tanh Spread KL-stop (0.0078) Kaggle kernel outputs.

Downloads outputs for all 12 `mappo-spread-tanh-klstop00078-*` kernels into
`on-policy/onpolicy/scripts/results/spread_kl_tanh/` and builds `summary.csv`
using `on-policy/onpolicy/scripts/results/spread_kl/make_summary.py`.

Usage:
    python3 kaggle/collect_tanh_kl_results.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "on-policy/onpolicy/scripts/results/spread_kl_tanh"
MAKE_SUMMARY = REPO / "on-policy/onpolicy/scripts/results/spread_kl/make_summary.py"
ACCOUNTS = [
    ("iammatthi", os.environ.get("KAGGLE_API_TOKEN", "")),
    ("bilalwaraich", os.environ.get("KAGGLE_API_TOKEN_2", "")),
]

CONFIGS = [
    ("5x1", "a", 5, 1),
    ("5x2", "5x2", 5, 2),
    ("15x1", "c", 15, 1),
    ("10x4", "10x4", 10, 4),
    ("15x2", "15x2", 15, 2),
    ("15x4", "15x4", 15, 4),
]
SEEDS = [1, 2, 3]
TAG = "klstop00078"


def find_kernel_account(slug: str):
    """Return (account, token, status) for the account where slug exists."""
    last_st = ""
    for account, token in ACCOUNTS:
        if not token:
            continue
        env = dict(os.environ, KAGGLE_API_TOKEN=token)
        r = subprocess.run(
            ["kaggle", "kernels", "status", f"{account}/{slug}"],
            capture_output=True, text=True, env=env,
        )
        st = (r.stdout + r.stderr).strip()
        if "Permission" not in st and "403" not in st and "404" not in st:
            return account, token, st
        last_st = st
    return None, None, last_st


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    collected = 0
    missing = []

    with tempfile.TemporaryDirectory(prefix="tanh_kl_") as tmp:
        tmp_path = Path(tmp)
        for cfg, slug_cfg, ep, mb in CONFIGS:
            for seed in SEEDS:
                slug = f"mappo-spread-tanh-{TAG}-{slug_cfg}-seed-{seed}"
                stem = f"spr_{cfg}_ep{ep}_mb{mb}_seed{seed}_{TAG}"
                target_csv = OUT / f"{stem}.csv"
                target_kl = OUT / f"{stem}_kl.csv"
                target_meta = OUT / f"{stem}_meta.json"

                if target_csv.exists() and target_kl.exists() and target_meta.exists():
                    print(f"[skip] {stem} already collected")
                    collected += 1
                    continue

                account, token, st = find_kernel_account(slug)
                if account is None or "COMPLETE" not in st:
                    print(f"[wait] {slug}: {st}")
                    missing.append((slug, st))
                    continue

                dl_dir = tmp_path / slug
                dl_dir.mkdir(parents=True, exist_ok=True)
                env = dict(os.environ, KAGGLE_API_TOKEN=token)
                r = subprocess.run(
                    ["kaggle", "kernels", "output", f"{account}/{slug}", "-p", str(dl_dir)],
                    capture_output=True, text=True, env=env,
                )
                if r.returncode != 0:
                    print(f"[FAIL] download {slug}: {r.stderr.strip()}")
                    missing.append((slug, "download failed"))
                    continue

                run_dir = dl_dir / "runs" / f"spread_tanh_{cfg}_seed{seed}_{TAG}"
                if not (run_dir / "learning_curve.csv").exists():
                    matches = list((dl_dir / "runs").glob(f"spread_*seed{seed}_{TAG}"))
                    run_dir = matches[0] if matches else run_dir

                if not (run_dir / "learning_curve.csv").exists():
                    print(f"[FAIL] missing learning_curve.csv in {run_dir}")
                    missing.append((slug, "missing artifacts"))
                    continue

                shutil.copy2(run_dir / "learning_curve.csv", target_csv)
                shutil.copy2(run_dir / "kl_curve.csv", target_kl)
                shutil.copy2(run_dir / "DONE.json", target_meta)
                print(f"[ok  ] collected {stem}")
                collected += 1

    print(f"\nCollected {collected}/{len(CONFIGS) * len(SEEDS)} runs into {OUT}")
    if collected > 0:
        r = subprocess.run(
            [sys.executable, str(MAKE_SUMMARY), str(OUT), str(OUT / "summary.csv")],
            capture_output=True, text=True,
        )
        print(r.stdout)
        if r.returncode != 0:
            print(r.stderr, file=sys.stderr)
            sys.exit(r.returncode)

    if missing:
        print(f"Still pending ({len(missing)}):")
        for slug, st in missing:
            print(f"  - {slug}: {st}")


if __name__ == "__main__":
    main()
