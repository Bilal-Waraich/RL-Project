# KL diagnostics for MAPPO on Spread (simple_spread)

These results come from the `feature/kl-diagnostics` work: per-mini-batch-update
KL logging in `onpolicy/algorithms/r_mappo/r_mappo.py` (`--kl_threshold` gate for
early stopping via `--use_kl_early_stop`) and CSV collection with
`train_mpe_spread_kl_worker.sh`. All runs are 20M env steps, 128 envs, 3 agents,
`--use_ReLU`, seed 1–3, training returns.

Configs are PPO epochs × num-mini-batches: **A** = 5×1, **5x2** = 5×2, **C** = 15×1,
**15x2** = 15×2.

## Files

Tracked in git (small, recomputable):

- `summary.csv` — one row per run (24 runs: 4 configs × 3 seeds × 2 phases,
  smoke runs excluded) with `final_return`, `return_last10pct_mean`, per-run
  `kl_median`/`kl_p95`/`kl_mean`/`kl_max`, `kl_last_update_median`,
  `eff_updates_per_iter`, `kl_early_stops`, wall time and repo commit.
  Group by `phase`/`config` to recompute the mean ± SD tables below; add new
  seeds as extra rows. Regenerate from the raw files with
  `python3 make_summary.py <raw_dir>` (see `make_summary.py` docstring).
- `make_summary.py` — stdlib-only generator of `summary.csv` from the raw files.

Not tracked in git (55 MB of per-step traces; on the `feature/kl-diagnostics`
branch and the sibling raw-results backup, gitignored here):

- `spr_<CFG>_ep<E>_mb<M>_seed<S>_kllog.csv` — learning curve of phase 1
- `spr_<CFG>_ep<E>_mb<M>_seed<S>_kllog_kl.csv` — per-update KL trace of phase 1
- `spr_<CFG>_ep<E>_mb<M>_seed<S>_klstop00078.csv` / `_kl.csv` — phase 2 (early stop)
- `spr_<CFG>_ep<E>_mb<M>_seed<S>_kllog_smoke60k.csv` / `_kl.csv` — 60k-step smoke runs
- `spr_<CFG>_ep<E>_mb<M>_seed<S>_<tag>_meta.json` — run metadata (final return, wall, versions)

## Phase 1 — KL logging (12 runs)

| Config | Updates/iter | Median KL/update | p95 | Final return |
|---|---|---|---|---|
| A (5×1) | 5 | 0.0041 | 0.0078 | −113.5 ± 0.6 |
| 5x2 | 10 | 0.0064 | 0.0107 | −112.3 |
| C (15×1) | 15 | 0.0194 | 0.0436 | −115.7 ± 0.3 |
| 15x2 | 30 | 0.0939 | 0.1825 | −130.8 ± 3.4 |

Per-update KL drift grows monotonically with updates-per-batch. In A and 5x2 it
*saturates* within the iteration; in C and 15x2 it is **still climbing at the
last update** (15x2 median 0.139 at idx 29) — the policy walks away from its own
rollout data. 15x2 never reaches the −118 Spread plateau; the others do at
5–10M steps.

## Phase 2 — KL early stopping @ threshold 0.0078 (12/12 runs)

Threshold = p95 of config A's per-update KL (calibrated from phase 1, stable
across all 3 A seeds). The PPO update aborts as soon as one mini-batch update
exceeds it.

| Config | Phase 1 | Phase 2 | Δ |
|---|---|---|---|
| A (5×1) | −113.5 ± 0.6 | −113.9 ± 0.5 | −0.4 (control: unchanged) |
| 5x2 | −112.3 | −112.9 | −0.6 (control: unchanged) |
| C (15×1) | −115.7 ± 0.3 | **−112.5 ± 0.1** | **+3.2** |
| 15x2 | −130.8 ± 3.4 | **−112.7 ± 0.43** | **+18.1** |

Effective updates/iter under early stopping collapse to **4.9–7.2** in all
configs (nominal 5/10/15/30). Post-stop KL is uniform (median ≈ 0.004–0.005,
p95 ≈ 0.0086). Phase-1 15x2 never reached −118; phase-2 15x2 reaches it at
7–8M steps like everyone else.

## Verdict

Per-batch policy movement is the causal variable. Uncapped, extra epochs drift
the policy too far from the behavior policy (KL → 0.1+ nats/update) and
returns collapse; capped at the good config's p95 drift, any epoch × mini-batch
setting converges to the same return. "Few epochs on hard tasks" is one way to
limit drift; a KL trust region is another — and it discriminates correctly
(barely touches A/5x2, rescues C/15x2).

## Status

- Phase 1 (kllog): **12/12** on Kaggle, complete.
- Phase 2 (klstop00078): **12/12**; `spr_15x2_ep15_mb2_seed3_klstop00078`
  completed on Kaggle (`final_return -112.60`, `wall 16347s`)
  and collected locally (24/24 total). Kaggle kernel
  `iammatthi/mappo-spread-klstop00078-15x2-seed-3` = COMPLETE.
- Smoke runs (`_smoke60k`): 12 total (60k steps), pipeline validation only.
