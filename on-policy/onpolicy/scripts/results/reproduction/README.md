# Reproduction sweeps (seeds 1–3) — PPO epochs × mini-batches

Summary for `feature/reproduction-seeds-1-2-3` (`c0adcf9` + `60b85b6`).
 Code for these sweeps already ships in PR #8
 (`plot_comm_sweep.py`, `plot_ref_sweep.py`, `plot_spread_sweep.py`,
 `train_mpe_comm_worker.sh`, `train_mpe_reference_worker.sh`,
 `train_mpe_spread_worker.sh`, runner `learning_curve.csv` logging).
 Raw per-seed CSVs / PNGs are **local-only** (ignored via
 `.gitignore` `results/**/*.csv|png|json`); this README is the
 publishable record.

Configs are PPO epochs × num-mini-batches:

| Config | Epochs | Mini-batches |
|--------|--------|--------------|
| A | 5 | 1 |
| B | 10 | 1 |
| C | 15 | 1 |
| D | 10 | 2 |
| E | 10 | 4 |

## Protocol

- Seeds 1–3 per config (15 runs per scenario).
- Comm (`simple_speaker_listener`): 2M env steps.
- Reference (`simple_reference`): ~3M env steps (2,998,400 observed).
- Spread (`simple_spread`): 20M env steps.
- Return = mean of `average_episode_rewards` over the last 10% of
  logged points, then mean ± s.d. across seeds (matches
  `sweep_mpe.py` `final_return`). Higher (less negative) is better.

## Returns (last-10% mean ± s.d.)

### Comm — flat across configs

| A | B | C | D | E |
|---|---|---|---|---|
| -12.94 ± 0.16 | -12.55 ± 0.15 | -12.46 ± 0.11 | -12.48 ± 0.11 | -12.51 ± 0.11 |

### Reference — flat across configs

| A | B | C | D | E |
|---|---|---|---|---|
| -9.67 ± 0.06 | -9.50 ± 0.06 | -9.62 ± 0.05 | -9.58 ± 0.02 | -9.74 ± 0.03 |

### Spread — degradation with update intensity

| A | B | C | D | E |
|---|---|---|---|---|
| -112.34 ± 0.21 | -112.48 ± 0.13 | -115.11 ± 0.61 | -115.65 ± 0.14 | -118.05 ± 1.03 |

Reading: comm and reference plateau regardless of epochs/mini-batches;
spread suffers as updates-per-iteration grows (A/B ≫ C/D/E).
The KL-drift follow-up in `results/spread_kl/README.md` shows why:
uncapped per-mini-batch KL grows with epochs × mini-batches, and a
trust-region cap recovers the A/B plateau.

## Regenerate

From `on-policy/onpolicy/scripts/train_mpe_scripts/` (needs pandas /
matplotlib):

```sh
python plot_comm_sweep.py
python plot_ref_sweep.py
python plot_spread_sweep.py
```

This rebuilds `*_sweep_merged.csv`, `*_sweep_curves.csv` and the three
figures per scenario from the local seed CSVs.
