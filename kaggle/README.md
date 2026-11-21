# Kaggle integration (KL diagnostics)

Follows the group's launcher pattern (`mappo-spread-15x4-seed-N` kernels), with
one simplification: **one kernel per run, cloning the team repo directly at a
branch** — no patching on Kaggle. The branch carries both the modern-Python
compatibility fixes (`imp` → `importlib`, ragged-obs `np.stack`, now merged
into the repo) and the KL code, so every kernel is: clone → install → run one
(config, seed, mode) job → collect artifacts.

## Why the token, and its scope

The team repo is **private**, so the kernel clones it with a GitHub token.
The token is embedded in the generated (private) kernels — it never touches
git. Use a **fine-grained token scoped to this repository** if you can
(Settings → Developer settings → Fine-grained tokens → Contents: Read-only is
enough, since results come back via kernel output, not git push). Generated
kernels live in `kaggle/kernels/`, which is gitignored.

## Generate kernels

    GITHUB_TOKEN=ghp_... python kaggle/make_kl_kernels.py --smoke
    GITHUB_TOKEN=ghp_... python kaggle/make_kl_kernels.py --phase log
    GITHUB_TOKEN=ghp_... python kaggle/make_kl_kernels.py --phase stop --threshold 0.02

Each kernel appears in `kernels/<name>/` as `<name>.ipynb` +
`kernel-metadata.json`. Kernel names encode the run:
`mappo-spread-kllog-c-seed-2`, `mappo-spread-klstop002-15x2-seed-3`.

## Push and monitor (Kaggle API)

    kaggle kernels push kaggle/kernels/mappo-spread-kl-smoke   # pushes + starts the run
    kaggle kernels status iammatthi/mappo-spread-kl-smoke
    kaggle kernels output iammatthi/mappo-spread-kl-smoke -p out/   # when complete

Prerequisites on the local machine: `~/.kaggle/kaggle.json` or
`KAGGLE_API_TOKEN`, and a phone-verified Kaggle account (needed for the
Internet-ON setting the clone requires). Mind Kaggle's concurrent-session
limit when pushing all 12 at once.

Each run produces, in `/kaggle/working/runs/<tag>/` (tag =
`spread_<cfg>_seed<S>_<mode>`):

| File | Content |
|---|---|
| `learning_curve.csv` | per-PPO-iteration episode reward (the group's standard artifact) |
| `kl_curve.csv` | per-update `approx_kl` (+ `early_stop` flag) — the new artifact |
| `summary.json`, `train.log`, `DONE.json` | tensorboard export, stdout, run metadata |

## Experiment plan

1. `--smoke`: config A logging for 60k steps + config C with threshold 1e-6
   (every update must trigger an early stop). Verify `kl_curve.csv` looks right.
2. `--phase log` (12 kernels): A, 5x2, C, 15x2 × seeds 1–3 with full 20M steps.
   From these traces, pick `--threshold` ≈ 95th percentile of config A's
   per-update KL.
3. `--phase stop --threshold <T>` (12 kernels): same configs with early
   stopping. Prediction: if "the policy moves too far per update" is the reason
   more updates hurt, C/15x2 + early stop should approach A, while A + early
   stop stays unchanged.

## Collecting results

After the kernels finish, download the outputs (`kaggle kernels output`) and
copy them into `on-policy/onpolicy/scripts/results/spread_kl/` using the same
file naming as `train_mpe_spread_kl_worker.sh`
(`spr_<cfg>_ep<E>_mb<M>_seed<S>_kllog.csv` + `_kl.csv`), then commit to the
`kaggle-runs` branch as usual.
