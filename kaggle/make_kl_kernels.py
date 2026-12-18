#!/usr/bin/env python
"""Generate one Kaggle kernel per KL-diagnostic run (Spread).

Each kernel clones the team repo (Bilal-Waraich/RL-Project) at a given branch —
the branch carries both the modern-Python compatibility fixes and the KL code,
so no patching happens on Kaggle — installs the deps, runs ONE
(config, seed, mode) job, and saves artifacts to /kaggle/working/runs/<tag>/.
Kernel outputs are collected afterwards with
`kaggle kernels output <kernel> -p <dir>`.

The GitHub token is read from the GITHUB_TOKEN environment variable at
GENERATION time and embedded into the generated (private) kernels; generated
kernels live in kaggle/kernels/ which is gitignored. Use a fine-grained token
scoped to this repository if possible.

Usage:
    GITHUB_TOKEN=... python make_kl_kernels.py --smoke                      # 1 validation kernel
    GITHUB_TOKEN=... python make_kl_kernels.py --phase log                  # 12 logging kernels
    GITHUB_TOKEN=... python make_kl_kernels.py --phase stop --threshold 0.02

Then push each kernel:
    kaggle kernels push kaggle/kernels/<kernel-name>
"""
import argparse
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent

ORG_REPO = "Bilal-Waraich/RL-Project"
DEFAULT_BRANCH = "feature/kl-diagnostics"

# config name -> (ppo_epoch, num_mini_batch); names follow the E2/E3 ablations
CONFIGS = {"A": (5, 1), "5x2": (5, 2), "C": (15, 1), "10x4": (10, 4), "15x2": (15, 2), "15x4": (15, 4)}
PHASE_CONFIGS = ["A", "5x2", "C", "15x2"]
PHASE_SEEDS = [1, 2, 3]

NOTEBOOK_TEMPLATE = {
    "cells": [],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {"trusted": True},
            "outputs": [], "source": text}


def mode_tag(mode, threshold):
    return "kllog" if mode == "log" else "klstop" + threshold.replace(".", "")


def setup_cells(token, branch):
    """Clone the team repo branch and install deps (once per kernel)."""
    clone = code(
        "# 1. Clone the team repo at the branch (carries compat fixes + KL code)\n"
        "import subprocess\n"
        "TOKEN = %r\n"
        "BRANCH = %r\n"
        "REPO = \"/kaggle/working/RL-Project\"\n"
        "url = \"https://x-access-token:{}@github.com/{}.git\".format(TOKEN, %r)\n"
        "r = subprocess.run([\"git\", \"clone\", \"--depth\", \"1\", \"--branch\", BRANCH, url, REPO],\n"
        "                   capture_output=True, text=True)\n"
        "print(\"clone returncode:\", r.returncode,\n"
        "      r.stderr.replace(TOKEN, \"***\") if r.returncode else \"\")\n"
        "assert r.returncode == 0, \"clone failed\"\n"
        "CODE = REPO + \"/on-policy\"" % (token, branch, ORG_REPO))
    install = code(
        "# 2. Install the packages the README does not list + the repo itself\n"
        "!pip install -q absl-py tensorboardX setproctitle seaborn imageio six wandb gym\n"
        "!pip install -q -e {CODE}")
    hardware = code(
        "# 3. Hardware (CPU-bound job: record cores/RAM for the report)\n"
        "!nproc\n"
        "!free -h | head -2")
    return [clone, install, hardware]


def job_cells(cfg, seed, mode, threshold, steps="20000000", tanh=False):
    """Cells that run ONE (config, seed, mode) job and collect its artifacts."""
    act_prefix = "tanh_" if tanh else ""
    tag_expr = 'f"spread_' + act_prefix + '{CFG}_seed{SEED}_' + mode_tag(mode, threshold) + '"'
    tanh_extra = ' + ["--use_ReLU"]' if tanh else ""
    tanh_comment = "  # --use_ReLU is store_false: selects Tanh" if tanh else ""
    params = code(
        "# 4. The single job of this kernel\n"
        "import sys\n"
        "CFG = \"%s\"          # A=(5,1)  5x2=(5,2)  C=(15,1)  15x2=(15,2)\n"
        "SEED = %d\n"
        "MODE = \"%s\"       # log = KL logging only; stop = KL-based early stopping\n"
        "KL_THRESHOLD = \"%s\"\n"
        "TANH = %r\n"
        "CONFIGS = %r\n"
        "epochs, minibatch = CONFIGS[CFG]\n"
        "tag = %s\n"
        "extra = [\"--use_kl_early_stop\", \"--kl_threshold\", KL_THRESHOLD] if MODE == \"stop\" else []\n"
        "cmd = [sys.executable, \"train/train_mpe.py\", \"--env_name\", \"MPE\", \"--algorithm_name\", \"rmappo\",\n"
        "       \"--experiment_name\", tag, \"--scenario_name\", \"simple_spread\",\n"
        "       \"--num_agents\", \"3\", \"--num_landmarks\", \"3\", \"--seed\", str(SEED),\n"
        "       \"--n_training_threads\", \"1\", \"--n_rollout_threads\", \"128\",\n"
        "       \"--num_mini_batch\", str(minibatch), \"--episode_length\", \"25\",\n"
        "       \"--num_env_steps\", \"%s\", \"--ppo_epoch\", str(epochs),\n"
        "       \"--gain\", \"0.01\", \"--lr\", \"7e-4\", \"--critic_lr\", \"7e-4\",\n"
        "       \"--use_wandb\"]%s + extra        # --use_wandb is store_false: this means TensorBoard%s\n"
        "print(\" \".join(cmd), flush=True)" % (
            cfg, seed, mode, threshold, tanh, CONFIGS, tag_expr, steps, tanh_extra, tanh_comment))
    run = code(
        "# 5. Run it (logs to train.log)\n"
        "import os, subprocess, time\n"
        "env = dict(os.environ, PYTHONPATH=CODE, WANDB_MODE=\"disabled\", PYTHONUNBUFFERED=\"1\")\n"
        "start = time.time()\n"
        "with open(\"/kaggle/working/train.log\", \"w\") as log:\n"
        "    returncode = subprocess.run(cmd, cwd=CODE + \"/onpolicy/scripts\", env=env,\n"
        "                                stdout=log, stderr=subprocess.STDOUT).returncode\n"
        "wall_s = time.time() - start\n"
        "print(\"returncode\", returncode, \"| wall %.1f min\" % (wall_s / 60))")
    collect = code(
        "# 6. Collect the artifacts into /kaggle/working/runs/<tag>/\n"
        "import glob, json, os, shutil\n"
        "runs = sorted(glob.glob(CODE + \"/onpolicy/scripts/results/MPE/simple_spread/rmappo/\"\n"
        "                        + tag + \"/run*\"), key=os.path.getmtime)\n"
        "assert runs, \"no run dir found - the training probably failed; check /kaggle/working/train.log\"\n"
        "run_dir = runs[-1]\n"
        "out = \"/kaggle/working/runs/\" + tag\n"
        "os.makedirs(out, exist_ok=True)\n"
        "for name in (\"learning_curve.csv\", \"kl_curve.csv\"):\n"
        "    shutil.copy(os.path.join(run_dir, name), os.path.join(out, name))\n"
        "shutil.copy(os.path.join(run_dir, \"logs\", \"summary.json\"), os.path.join(out, \"summary.json\"))\n"
        "shutil.copy(\"/kaggle/working/train.log\", os.path.join(out, \"train.log\"))\n"
        "data = json.load(open(os.path.join(out, \"summary.json\")))\n"
        "key = sorted(k for k in data if \"average_episode_rewards\" in k)[0]\n"
        "values = [p[2] for p in data[key]]\n"
        "tail = values[-max(1, len(values) // 10):]\n"
        "final_return = sum(tail) / len(tail)\n"
        "kl_rows = 0\n"
        "kl_early_stops = 0\n"
        "with open(os.path.join(out, \"kl_curve.csv\")) as f:\n"
        "    next(f)\n"
        "    for line in f:\n"
        "        kl_rows += 1\n"
        "        kl_early_stops += int(line.rstrip().split(\",\")[-1])\n"
        "commit = subprocess.run([\"git\", \"-C\", REPO, \"rev-parse\", \"--short\", \"HEAD\"],\n"
        "                        capture_output=True, text=True).stdout.strip()\n"
        "import numpy, torch, gym\n"
        "json.dump({\"tag\": tag, \"config\": CFG, \"seed\": SEED, \"epochs\": epochs,\n"
        "           \"minibatches\": minibatch, \"mode\": MODE, \"kl_threshold\": KL_THRESHOLD,\n"
        "           \"tanh\": TANH, \"steps\": %s, \"envs\": 128, \"final_return\": final_return,\n"
        "           \"kl_updates_total\": kl_rows, \"kl_early_stops\": kl_early_stops,\n"
        "           \"wall_s\": round(wall_s, 1), \"returncode\": returncode,\n"
        "           \"repo\": %r, \"branch\": BRANCH, \"repo_commit\": commit,\n"
        "           \"python\": __import__(\"sys\").version.split()[0],\n"
        "           \"torch\": torch.__version__, \"numpy\": numpy.__version__, \"gym\": gym.__version__},\n"
        "          open(os.path.join(out, \"DONE.json\"), \"w\"), indent=1)\n"
        "print(\"final return:\", round(final_return, 3))\n"
        "print(\"kl rows:\", kl_rows, \"| early stops:\", kl_early_stops)\n"
        "!head -3 {out}/kl_curve.csv" % (steps, ORG_REPO))
    return [params, run, collect]


def header_md(cfg, seed, mode):
    return md("# MAPPO Spread KL diagnostics — one run per kernel\n"
              "Clones `Bilal-Waraich/RL-Project` at branch **%s** (compat fixes + KL code\n"
              "included, no patching), then runs config **%s**, seed **%d**, mode **%s**.\n"
              "Kaggle settings: Internet **ON**, Accelerator **None**. Run with\n"
              "*Save Version -> Save & Run All (Commit)*; artifacts land in `/kaggle/working/runs/`."
              % (DEFAULT_BRANCH, cfg, seed, mode))


def smoke_cells(token):
    """Two short runs that validate both modes end to end."""
    cells = [md("# MAPPO Spread KL diagnostics — SMOKE TEST\n"
                "Two ~60k-step runs that validate the pipeline before the real kernels go out:\n"
                "1. config A, mode `log` — `kl_curve.csv` must fill with one row per update\n"
                "2. config C, mode `stop`, threshold 1e-6 — every update must trigger an early stop\n"
                "Kaggle settings: Internet **ON**, Accelerator **None**.")]
    cells += setup_cells(token, DEFAULT_BRANCH)
    cells += job_cells("A", 1, "log", "0.02", steps="60000")
    cells += job_cells("C", 1, "stop", "0.000001", steps="60000")
    cells += [code("# 7. Verdict\n"
                   "import json, glob\n"
                   "for done in sorted(glob.glob(\"/kaggle/working/runs/*/DONE.json\")):\n"
                   "    print(done)\n"
                   "    print(json.dumps(json.load(open(done)), indent=1))")]
    return cells


def kernel_metadata(kernel_id, title, code_file):
    return {
        "id": kernel_id,
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "false",
        "enable_internet": "true",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def write_kernel(out_dir, kernel_name, title, cells):
    nb = dict(NOTEBOOK_TEMPLATE)
    nb["cells"] = cells
    kdir = out_dir / kernel_name
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / (kernel_name + ".ipynb")).write_text(json.dumps(nb, indent=1))
    (kdir / "kernel-metadata.json").write_text(
        json.dumps(kernel_metadata("iammatthi/" + kernel_name, title, kernel_name + ".ipynb"), indent=1))
    print("wrote", kdir)


def main():
    global DEFAULT_BRANCH
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["log", "stop"])
    ap.add_argument("--threshold", default="0.02", help="KL threshold for --phase stop")
    ap.add_argument("--branch", default=DEFAULT_BRANCH)
    ap.add_argument("--out", type=Path, default=HERE / "kernels")
    ap.add_argument("--configs", default=",".join(PHASE_CONFIGS), help="Comma-separated configs to generate")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tanh", action="store_true", help="Pass --use_ReLU (store_false) to select Tanh activation")
    a = ap.parse_args()

    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        raise SystemExit("Set GITHUB_TOKEN (used to clone the private repo inside the kernels)")

    DEFAULT_BRANCH = a.branch

    if a.smoke:
        write_kernel(a.out, "mappo-spread-kl-smoke", "MAPPO spread KL smoke", smoke_cells(token))
        return

    act_slug = "tanh-" if a.tanh else ""
    act_title = "tanh " if a.tanh else ""
    for cfg in [c.strip() for c in a.configs.split(",") if c.strip()]:
        for seed in PHASE_SEEDS:
            name = "mappo-spread-%s%s-%s-seed-%d" % (act_slug, mode_tag(a.phase, a.threshold), cfg.lower(), seed)
            title = "MAPPO spread %s%s %s seed %d" % (act_title, mode_tag(a.phase, a.threshold), cfg, seed)
            write_kernel(a.out, name, title,
                         [header_md(cfg, seed, a.phase)]
                         + setup_cells(token, a.branch)
                         + job_cells(cfg, seed, a.phase, a.threshold, tanh=a.tanh))


if __name__ == "__main__":
    main()
