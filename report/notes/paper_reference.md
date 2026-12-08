# Original Paper Reference: Yu et al. (2022)

- **Title**: *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games*
- **Authors**: Chao Yu, Akash Velu, Eugene Vinitsky, Jiaxuan Gao, Yu Wang, Alexandre Bayen, Yi Wu
- **Venue**: NeurIPS 2022 Datasets and Benchmarks Track (`arXiv:2103.01955`)
- **Local files**: `/home/matthi/Work/rl/paper.pdf`, `/home/matthi/Work/rl/paper.txt`

## Core Claims Relevant to Our Reproduction

1. **MPE Benchmark Performance (Section 4.2, Fig. 1, p. 4)**:
   - On MPE (`Spread`, `Reference`, `Comm`), MAPPO achieves performance comparable to or superior to off-policy baselines (QMix and MADDPG), with comparable sample efficiency (10 seeds averaged).
   - IPPO (without global state) also achieves similar or superior performance to centralized off-policy methods, though converging to slightly lower final returns than MAPPO in `Comm` and `Reference`.
2. **Training Data Usage — Epochs & Mini-batches (Section 5.3, Fig. 6, p. 9)**:
   - Unlike single-agent continuous control (tens of epochs, 32–64 mini-batches), MAPPO performance in MARL degrades when samples are reused too often.
   - **Suggestion 3**: *"Use at most 10 training epochs on difficult environments and 15 training epochs on easy environments. Additionally, avoid splitting data into mini-batches."*
   - **Easier MPE tasks (`Reference`, `Comm`)**: All tested epoch values ($\{5, 10, 15\}$) and mini-batch values ($\{1, 2, 4\}$) reach the same final performance; 15 epochs converges faster.
   - **Harder MPE task (`Spread`)**: Fewer epochs (5 or 10 vs. 15) and no mini-batch splitting (1 vs. 2 or 4) produce higher final returns.
   - **Hypothesized mechanism**: Non-stationarity in MARL (fewer epochs limit policy change per update) and gradient quality (larger batch / no mini-batching gives better gradient estimates).
3. **Value Normalization (Section 5.1, Fig. 2)**:
   - Value normalization stabilizes training and accelerates convergence on `Spread` (and SMAC).
4. **Future Work Gap (Conclusion)**:
   - The paper focuses on cooperative, discrete, largely homogeneous benchmarks and explicitly leaves competitive settings, continuous action spaces, and heterogeneous agents as future work.

## Hyperparameters from Appendix (Tables 7, 9, 13, 16)

- **Common MAPPO (Table 7)**:
  - `recurrent data chunk length`: 10
  - `gradient clip norm`: 10.0
  - `gae lambda`: 0.95, `gamma`: 0.99
  - `value loss`: Huber loss ($\delta = 10.0$)
  - `batch size`: `num_envs * buffer_length * num_agents`
  - `mini batch size`: `batch_size / mini-batch`
  - `optimizer`: Adam ($\epsilon = 10^{-5}$, weight decay 0)
  - `network initialization`: Orthogonal
  - `use reward normalization`: True, `use feature normalization`: True
- **MPE Domain (Table 9)**:
  - `num_envs`: 128, `buffer_length`: 25
  - `num GRU layers`: 1, `RNN hidden state dim`: 64, `fc layer dim`: 64, `num fc`: 2, `num fc after`: 1
- **MPE Sweeping Procedure (Table 13)**:
  - `lr`: `[1e-4, 5e-4, 7e-4, 1e-3]`
  - `epoch`: `[5, 10, 15, 20]`
  - `mini-batch`: `[1, 2, 4]`
  - `activation`: `[ReLU, Tanh]`
  - `clip`: `[0.05, 0.1, 0.15, 0.2, 0.3, 0.5]` (not reported in Table 16; code default is 0.2)
  - `gain`: `[0.01, 1]`, `network`: `[mlp, rnn]`
- **Adopted MPE Hyperparameters (Table 16)**:
  - `Spread`: lr `7e-4`, gain `0.01`, `rnn`, epoch `10`, mini-batch `1`, activation **`Tanh`** (20M steps)
  - `Reference`: lr `7e-4`, gain `0.01`, `rnn`, epoch `15`, mini-batch `1`, activation **`ReLU`** (3M steps)
  - `Comm`: lr `7e-4`, gain `0.01`, `rnn`, epoch `15`, mini-batch `1`, activation **`Tanh`** in Table 16 (Note: authors' `train_mpe_comm.sh` uses **`ReLU`**!) (2M steps)
- **Compute in Original Paper (Section 4.1)**:
  - 256 GB RAM, 64-core CPU, 1× GeForce RTX 3090 GPU.

## Extracted Numerical Values from Figures 1 and 6 (`paper.pdf`)

Values below were extracted directly from the original rasterized plots embedded in `/home/matthi/Work/rl/paper.pdf` (pages 4 and 9); full downsampled trajectories are stored in [`notes/paper_curves.json`](notes/paper_curves.json). Milestones are 25%, 50%, 75% of total timesteps, plus the mean over the final 10% of training (`last 10%`) and the final plotted point (`final`).

### Figure 1 (p. 4): MPE Benchmark Performance (10 seeds)

| Environment (Horizon) | Algorithm | 25% | 50% | 75% | Last 10% Mean | Final |
|---|---|---:|---:|---:|---:|---:|
| **Spread** (20M steps) | MAPPO | -116.5 | -114.5 | -113.4 | -112.7 | -112.8 |
| | IPPO | -116.4 | -113.4 | -112.2 | -111.7 | -111.6 |
| | MADDPG | -114.4 | -111.5 | -110.9 | -110.6 | -110.9 |
| | QMix | -117.6 | -114.0 | -112.6 | -111.9 | -112.2 |
| **Reference** (3M steps) | MAPPO | -12.6 | -9.9 | -9.6 | -9.6 | -9.7 |
| | IPPO | -15.0 | -11.6 | -11.1 | -11.1 | -11.2 |
| | MADDPG | -10.8 | -10.6 | -10.4 | -10.4 | -9.9 |
| | QMix | -11.6 | -10.6 | -10.4 | -10.5 | -10.1 |
| **Comm** (2M steps) | MAPPO | -14.8 | -13.7 | -12.8 | -12.4 | -12.4 |
| | IPPO | -18.7 | -15.4 | -14.9 | -14.7 | -15.0 |
| | MADDPG | -30.7 | -28.8 | -28.3 | -27.6 | -26.3 |
| | QMix | -14.7 | -14.1 | -14.1 | -13.5 | -13.9 |

### Figure 6(a) (p. 9): Effect of Training Epochs on MAPPO

| Environment (Horizon) | Epochs | 25% | 50% | 75% | Last 10% Mean | Final |
|---|---|---:|---:|---:|---:|---:|
| **Spread** (20M steps) | 5 epochs | -123.1 | -115.8 | -112.8 | -111.9 | -111.3 |
| | 10 epochs | -116.9 | -114.5 | -113.4 | -112.8 | -112.6 |
| | 15 epochs | -119.2 | -117.2 | -115.8 | -115.2 | -114.9 |
| **Reference** (3M steps) | 5 epochs | -20.0 | -15.4 | -10.0 | -9.6 | -9.7 |
| | 10 epochs | -14.2 | -9.9 | -9.5 | -9.4 | -9.6 |
| | 15 epochs | -12.4 | -9.8 | -9.6 | -9.5 | -9.7 |
| **Comm** (2M steps) | 5 epochs | -24.4 | -16.3 | -14.3 | -13.5 | -13.5 |
| | 10 epochs | -14.4 | -12.8 | -12.4 | -12.3 | -12.4 |
| | 15 epochs | -14.9 | -13.5 | -12.8 | -12.3 | -12.4 |

### Figure 6(b) (p. 9): Effect of Mini-Batch Number on MAPPO

| Environment (Horizon) | Mini-batches | 25% | 50% | 75% | Last 10% Mean | Final |
|---|---|---:|---:|---:|---:|---:|
| **Spread** (20M steps) | 1 mini-batch | -116.9 | -114.5 | -113.4 | -112.8 | -112.6 |
| | 2 mini-batches | -119.3 | -117.3 | -115.7 | -115.2 | -114.8 |
| | 4 mini-batches | -125.9 | -121.0 | -118.9 | -118.0 | -117.7 |
| **Reference** (3M steps) | 1 mini-batch | -12.4 | -9.8 | -9.6 | -9.5 | -9.7 |
| | 2 mini-batches | -13.5 | -10.3 | -9.9 | -9.7 | -9.9 |
| | 4 mini-batches | -16.5 | -12.0 | -10.4 | -9.9 | -10.2 |
| **Comm** (2M steps) | 1 mini-batch | -15.1 | -13.5 | -12.8 | ~-12.5* | -12.9 |
| | 2 mini-batches | -14.7 | -12.9 | ~-12.6* | -12.6 | -12.6 |
| | 4 mini-batches | -14.0 | -12.6 | -12.3 | -12.3 | -12.4 |

*\*In Fig. 6(b) `Comm`, all three mini-batch settings overlap tightly around `-12.3` to `-12.9` after 75% of training (the `4 mini-batches` green curve is drawn on top of `1` and `2 mini-batches` in the original figure).*
