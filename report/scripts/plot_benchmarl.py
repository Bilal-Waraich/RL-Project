"""Generate Figure 5: BenchMARL reimplementation & off-policy baselines on MPE Comm.

Left panel: final return (last 10% of 2M steps) comparing Paper MAPPO
(Yu et al., 2022), BenchMARL MAPPO (Tanh, 3 seeds), and BenchMARL MAPPO
without value/advantage normalization (3 seeds). On Comm the paper varies the
number of mini-batches at 15 epochs (Table 16), so its 2 and 4 mini-batch
values belong to 15x2 and 15x4. The paper has no 10x2 or 10x4 on Comm; there we
show our own runs of the original code (Tanh, 10 seeds) as open diamonds.

For 15x4, one seed per variant finished without scalar CSVs. Its final return is
estimated from the sparse progress lines in output.log, drawn as a cross, and
left out of the mean and SD.

Right panel: Learning curves (0-2M steps) comparing Paper MAPPO (Yu et al.,
2022, Config C: 15x1) and BenchMARL MAPPO (15x1) against BenchMARL off-policy
baselines on Comm Tanh (Double-Q QMIX, Authors' QMIX, Gumbel MADDPG, Authors'
Gumbel MADDPG).

Note: BenchMARL logs per-agent mean reward; we multiply by num_agents = 2 for
simple_speaker_listener (Comm) to match on-policy's team-sum reward scale.
"""

import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"\usepackage{lmodern}",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


REPORT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(REPORT_DIR)
PAPER_CURVES_PATH = os.path.join(REPORT_DIR, "notes", "paper_curves.json")
BENCHMARL_COMM = os.path.join(
    REPO_ROOT, "benchmarl_runs", "MPE", "simple_speaker_listener"
)
OUT_PDF = os.path.join(REPORT_DIR, "figures", "benchmarl_comparison.pdf")

RUNS_INDEX = os.path.join(REPO_ROOT, "reproduction_runs", "runs_index.csv")

NUM_AGENTS_COMM = 2
BENCHMARL_ITERS = 625
BENCHMARL_STEPS_PER_ITER = 3200.0

# (key, BenchMARL folder, tick label). The paper's five Comm settings come first.
CONFIGS = [
    ("5x1", "A_ep5_mb1", r"$5\times 1$"),
    ("10x1", "B_ep10_mb1", r"$10\times 1$"),
    ("15x1", "C_ep15_mb1", r"$15\times 1$"),
    ("15x2", "ep15_mb2", r"$15\times 2$"),
    ("15x4", "ep15_mb4", r"$15\times 4$"),
    ("10x2", "D_ep10_mb2", r"$10\times 2$"),
    ("10x4", "E_ep10_mb4", r"$10\times 4$"),
]

# Fig. 6(b) sweeps mini-batches at 15 epochs on Comm, not at 10 as on Spread.
PAPER_COMM_MAP = {
    "5x1": ("fig6a_comm_epochs", "5_epochs"),
    "10x1": ("fig6a_comm_epochs", "10_epochs"),
    "15x1": ("fig6a_comm_epochs", "15_epochs"),
    "15x2": ("fig6b_comm_mb", "2_minibatches"),
    "15x4": ("fig6b_comm_mb", "4_minibatches"),
}


def load_paper_curves():
    """Load digitized original paper curves from notes/paper_curves.json."""
    with open(PAPER_CURVES_PATH, "r") as f:
        return json.load(f)


def load_benchmarl_csv_runs(folder_path, seeds=("seed1", "seed2", "seed3")):
    """Load (steps, returns) arrays from BenchMARL scalar CSVs, scaled by num_agents."""
    runs = []
    for s in seeds:
        sdir = os.path.join(folder_path, s)
        matches = glob.glob(
            os.path.join(sdir, "**/scalars/collection_reward_episode_reward_mean.csv"),
            recursive=True,
        )
        if not matches:
            matches = glob.glob(
                os.path.join(
                    sdir, "**/scalars/collection_agents_reward_episode_reward_mean.csv"
                ),
                recursive=True,
            )
        if not matches:
            continue
        df = pd.read_csv(matches[0], header=None)
        steps = (df[0].values.astype(float) + 1.0) * BENCHMARL_STEPS_PER_ITER
        vals = df[1].values.astype(float) * NUM_AGENTS_COMM
        runs.append((steps, vals))
    return runs


def final_ten_percent_stats(runs):
    """Return (mean, std, per_seed_finals) over the last 10% of each run."""
    finals = []
    for _, vals in runs:
        n = max(1, len(vals) // 10)
        finals.append(float(np.mean(vals[-n:])))
    arr = np.asarray(finals, dtype=float)
    return float(np.mean(arr)), float(np.std(arr)), finals


def original_code_comm_tanh(config):
    """Mean final return of our original-code Comm Tanh runs (10 seeds)."""
    epochs, mini_batches = (int(v) for v in config.split("x"))
    df = pd.read_csv(RUNS_INDEX)
    sel = df[
        (df["scenario"] == "comm")
        & (df["ppo_epochs"] == epochs)
        & (df["mini_batches"] == mini_batches)
        & (df["status"] == "done")
    ]
    assert len(sel) == 10, f"expected 10 Comm Tanh runs for {config}, got {len(sel)}"
    return float(sel["final_return"].mean())


def log_only_finals(folder_path, seeds=("seed1", "seed2", "seed3")):
    """Estimate the final return of seeds that have an output.log but no CSVs.

    The log keeps only some iterations, so this is the mean of those that fall
    in the last 10% of training.
    """
    finals = []
    pattern = re.compile(r"mean return = (-?[\d.]+):\s+\d+%\|[^|]*\|\s*(\d+)/(\d+)")
    for s in seeds:
        sdir = os.path.join(folder_path, s)
        if load_benchmarl_csv_runs(folder_path, seeds=(s,)):
            continue
        for log in glob.glob(os.path.join(sdir, "**/output.log"), recursive=True):
            with open(log, errors="ignore") as f:
                by_iter = {int(i): float(v) for v, i, _ in pattern.findall(f.read())}
            tail = [v for i, v in by_iter.items() if i > 0.9 * BENCHMARL_ITERS]
            if tail:
                finals.append((s, NUM_AGENTS_COMM * float(np.mean(tail))))
    return finals


def interpolate_curves(runs, grid):
    """Interpolate each (steps, vals) run onto a common step grid."""
    mat = np.array([np.interp(grid, steps, vals) for steps, vals in runs])
    return np.mean(mat, axis=0), np.std(mat, axis=0)


def smooth_ema(y, alpha=0.25):
    """Light exponential moving average for visual clarity of dense curves."""
    out = np.empty_like(y)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = alpha * y[i] + (1.0 - alpha) * out[i - 1]
    return out


def main():
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    paper_data = load_paper_curves()

    # --- Left Panel: final return per setting ---
    x = np.arange(len(CONFIGS))
    offsets = [-0.22, 0.0, 0.22]

    paper_means, orig_means = [], []
    bm_log_only, nn_log_only = [], []
    bm_means, bm_stds = [], []
    nn_means, nn_stds = [], []

    for c_short, c_long, _ in CONFIGS:
        if c_short in PAPER_COMM_MAP:
            p_grp, p_key = PAPER_COMM_MAP[c_short]
            paper_means.append(float(paper_data[p_grp]["summary"][p_key]["last_10pct_mean"]))
            orig_means.append(np.nan)
        else:
            paper_means.append(np.nan)  # not run in the paper
            orig_means.append(original_code_comm_tanh(c_short))

        bm_runs = load_benchmarl_csv_runs(
            os.path.join(BENCHMARL_COMM, "benchmarl_rmappo_tanh", c_long)
        )
        m, sd, _ = final_ten_percent_stats(bm_runs)
        bm_means.append(m)
        bm_stds.append(sd)

        nn_runs = load_benchmarl_csv_runs(
            os.path.join(BENCHMARL_COMM, "benchmarl_rmappo_tanh_nonorm", c_long)
        )
        m, sd, _ = final_ten_percent_stats(nn_runs)
        nn_means.append(m)
        nn_stds.append(sd)

        for variant, out in (
            ("benchmarl_rmappo_tanh", bm_log_only),
            ("benchmarl_rmappo_tanh_nonorm", nn_log_only),
        ):
            for seed, val in log_only_finals(os.path.join(BENCHMARL_COMM, variant, c_long)):
                out.append((len(nn_means) - 1, seed, val))

    ax_left.plot(
        x + offsets[0],
        paper_means,
        marker="D",
        markersize=6,
        linewidth=0,
        color="#1f77b4",
        label="Paper MAPPO (Yu et al.)",
        zorder=4,
    )
    ax_left.plot(
        x + offsets[0],
        orig_means,
        marker="D",
        markersize=6,
        linewidth=0,
        markerfacecolor="white",
        markeredgecolor="#1f77b4",
        markeredgewidth=1.4,
        label="Original code, our runs (Tanh, 10 seeds)",
        zorder=4,
    )

    series_left = [
        (r"BenchMARL MAPPO (3 seeds; $15\times 4$: 2)", bm_means, bm_stds, "#ff7f0e", "s", offsets[1]),
        (r"BenchMARL No-Norm (3 seeds; $15\times 4$: 2)", nn_means, nn_stds, "#7f7f7f", "^", offsets[2]),
    ]

    for label, means, stds, color, marker, off in series_left:
        ax_left.errorbar(
            x + off,
            means,
            yerr=stds,
            fmt=marker,
            color=color,
            markersize=6,
            capsize=3.5,
            elinewidth=1.4,
            linewidth=0,
            label=label,
            zorder=3,
        )

    log_label = r"Seed without CSVs (log estimate, not in mean)"
    for points, color, off in (
        (bm_log_only, "#ff7f0e", offsets[1]),
        (nn_log_only, "#7f7f7f", offsets[2]),
    ):
        for i, _, val in points:
            ax_left.plot(
                x[i] + off + 0.09, val, marker="x", markersize=6, markeredgewidth=1.6,
                linewidth=0, color=color, zorder=5,
            )
    ax_left.plot([], [], marker="x", markersize=6, markeredgewidth=1.6, linewidth=0,
                 color="#444444", label=log_label)

    # Separate the paper's settings from the two it did not run.
    n_paper = len(PAPER_COMM_MAP)
    ax_left.axvline(n_paper - 0.5, color="#999999", linestyle=":", linewidth=1.0)
    ax_left.text(n_paper - 0.42, -10.75, "not in paper", fontsize=7.5, color="#555555", va="top")

    ax_left.set_xticks(x)
    ax_left.set_xticklabels([lbl for _, _, lbl in CONFIGS])
    ax_left.set_ylabel("Final Episode Return (team sum)")
    ax_left.set_xlabel(r"PPO Configuration (Epochs $\times$ Mini-batches)")
    ax_left.set_title(r"MAPPO Reimplementation \& Value-Norm Ablation (Comm)")
    ax_left.set_ylim(-25.5, -10.5)
    ax_left.grid(axis="y", linestyle="--", alpha=0.4)
    ax_left.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=7.6)

    # --- Right Panel: Off-policy baselines vs MAPPO (0-2M steps) ---
    grid = np.linspace(16000.0, 1987200.0, 125)
    grid_m = grid / 1e6

    p_c_pts = np.array(paper_data["fig6a_comm_epochs"]["curves"]["15_epochs"], dtype=float)
    ax_right.plot(
        p_c_pts[:, 0] / 1e6,
        p_c_pts[:, 1],
        color="#1f77b4",
        linestyle="--",
        linewidth=2.0,
        label=r"Paper MAPPO ($15\times 1$, Yu et al.)",
        zorder=4,
    )
    p_c_fin = float(paper_data["fig6a_comm_epochs"]["summary"]["15_epochs"]["last_10pct_mean"])

    right_specs = [
        (
            r"BenchMARL MAPPO ($15\times 1$, 3s)",
            load_benchmarl_csv_runs(
                os.path.join(BENCHMARL_COMM, "benchmarl_rmappo_tanh", "C_ep15_mb1")
            ),
            "#ff7f0e",
            "-",
            2.0,
        ),
        (
            "QMIX Double-Q (3s)",
            load_benchmarl_csv_runs(
                os.path.join(BENCHMARL_COMM, "compare_tanh_same", "qmix_doubleq_fix")
            ),
            "#2ca02c",
            "-",
            1.7,
        ),
        (
            "QMIX Authors' Preset (3s)",
            load_benchmarl_csv_runs(
                os.path.join(BENCHMARL_COMM, "compare_tanh_same", "qmix_authors_fix")
            ),
            "#17becf",
            "-",
            1.7,
        ),
        (
            "MADDPG Gumbel (3s)",
            load_benchmarl_csv_runs(
                os.path.join(BENCHMARL_COMM, "compare_tanh_same", "maddpg_discrete")
            ),
            "#d62728",
            "-",
            1.7,
        ),
        (
            "MADDPG Gumbel Authors (3s)",
            load_benchmarl_csv_runs(
                os.path.join(BENCHMARL_COMM, "compare_tanh_same", "maddpg_authors")
            ),
            "#9467bd",
            "-",
            1.8,
        ),
    ]

    summary_rows = []
    for label, runs, color, ls, lw in right_specs:
        mean_c, std_c = interpolate_curves(runs, grid)
        mean_s = smooth_ema(mean_c, alpha=0.35)
        ax_right.plot(grid_m, mean_s, color=color, linestyle=ls, linewidth=lw, label=label)
        ax_right.fill_between(
            grid_m, mean_s - std_c, mean_s + std_c, color=color, alpha=0.14
        )
        m_fin, sd_fin, _ = final_ten_percent_stats(runs)
        summary_rows.append((label, m_fin, sd_fin))

    # Plain QMIX (no double-Q) diverges off-scale; record for printout & annotate.
    plain_qmix_runs = load_benchmarl_csv_runs(
        os.path.join(BENCHMARL_COMM, "compare_tanh_same", "qmix")
    )
    pq_m, pq_sd, _ = final_ten_percent_stats(plain_qmix_runs)

    ax_right.set_xlim(0.0, 2.0)
    ax_right.set_ylim(-48.0, -9.0)
    ax_right.set_xlabel("Environment Steps (Millions)")
    ax_right.set_ylabel("Episode Return (team sum)")
    ax_right.set_title("Comm (Tanh): MAPPO vs. Off-Policy Baselines")
    ax_right.grid(True, linestyle="--", alpha=0.4)
    ax_right.legend(loc="lower right", frameon=True, framealpha=0.9, ncol=1, fontsize=7.3)
    ax_right.text(
        0.02,
        0.03,
        f"Plain QMIX diverges:\n{pq_m:.1f} $\\pm$ {pq_sd:.1f}",
        transform=ax_right.transAxes,
        fontsize=7.2,
        color="#444444",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.88),
    )

    fig.tight_layout(w_pad=2.2)
    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {OUT_PDF} ({os.path.getsize(OUT_PDF)} bytes)")
    print("\nLeft panel (last 10% mean ± std across seeds):")
    for i, (c_short, _, _) in enumerate(CONFIGS):
        print(
            f"  {c_short}: Paper={paper_means[i]:.2f} | OrigCode={orig_means[i]:.2f} | "
            f"BenchMARL={bm_means[i]:.2f}±{bm_stds[i]:.2f} | "
            f"NoNorm={nn_means[i]:.2f}±{nn_stds[i]:.2f}"
        )
    for name, points in (("BenchMARL", bm_log_only), ("NoNorm", nn_log_only)):
        for i, seed, val in points:
            print(f"  {CONFIGS[i][0]} {name} {seed} (log only, not in mean): {val:.2f}")
    print("\nRight panel (last 10% mean ± std across seeds):")
    print(f"  Paper MAPPO (15×1, Yu et al.): {p_c_fin:.2f}")
    for label, m_fin, sd_fin in summary_rows:
        print(f"  {label}: {m_fin:.2f} ± {sd_fin:.2f}")
    print(f"  Plain QMIX (no double-Q): {pq_m:.2f} ± {pq_sd:.2f}")


if __name__ == "__main__":
    main()
