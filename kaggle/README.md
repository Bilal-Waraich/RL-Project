# Kaggle integration

## Why Kaggle for these runs

The Spread runs are deliberately CPU-bound (`CUDA_VISIBLE_DEVICES=` in the worker
scripts), so Kaggle's free CPU-only sessions (4 vCPUs, 30 GB RAM, 12 h batch
limit) are enough. Each 20M-step run finishes well within the limit, and the
worker scripts claim jobs atomically, so several sessions/accounts can share
one queue without duplicating work. Use local runs only for short smoke tests;
use Kaggle for the full queues.

## One-time setup (per Kaggle account)

1. Create a GitHub fine-grained personal access token with **Contents: Read and
   write** permission on `Bilal-Waraich/RL-Project` (Settings -> Developer
   settings -> Fine-grained tokens).
2. In the Kaggle notebook editor: Add-ons -> Secrets -> add the token under the
   name `GITHUB_TOKEN` and attach it to the notebook.
3. Notebook settings: Internet **ON**, Accelerator **None**.
4. Upload `run_kl_diagnostics.ipynb` (File -> Import Notebook) and click
   **Save version -> Save & Run All (Batch)**.

## Using the notebook

Set the parameters in the first cell:

| Parameter        | Meaning                                                      |
|------------------|--------------------------------------------------------------|
| `BRANCH`         | branch with the KL code and worker scripts                   |
| `MODE`           | `log` = KL logging only, `stop` = KL-based early stopping    |
| `KL_THRESHOLD`   | early-stop threshold, used when `MODE = "stop"`              |
| `N_WORKERS`      | concurrent runs in this session (2 is safe on 4 vCPUs)       |
| `EXPECTED_RUNS`  | 12 = 4 configs x 3 seeds per mode                            |
| `DEADLINE_HOURS` | stop claiming new jobs before the 12 h session limit         |

Workflow: run `MODE=log` first (12 runs). Calibrate `KL_THRESHOLD` from the
logged KL traces (e.g. the ~95th percentile of config A's per-update KL), then
run `MODE=stop` with that threshold (12 runs).

## How state works

- Completed runs are collected as CSVs into
  `on-policy/onpolicy/scripts/results/spread_kl/` and committed back to
  `BRANCH` at the end of the session (with a pull --rebase retry loop, so
  multiple accounts can push concurrently).
- Claims (`.claims/`) are local to each session, so a session that dies at the
  12 h limit simply leaves unfinished jobs unclaimed for the next session.
- Re-running the notebook skips jobs whose CSV is already on the branch.
