#!/usr/bin/env python3
"""Generate Figure 1 (core reproduction) and Figure 2 (Comm Tanh vs ReLU) for the report."""

import json
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

# Publication-quality matplotlib configuration
mpl.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"\usepackage{lmodern}",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "lines.linewidth": 1.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

REPORT_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = REPORT_DIR.parent
BASE_DIR = REPO_DIR / "reproduction_runs"
PAPER_CURVES_PATH = REPORT_DIR / "notes" / "paper_curves.json"
OUT_DIR = REPORT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_paper_curves():
    """Load digitized original paper curves from notes/paper_curves.json."""
    with open(PAPER_CURVES_PATH, "r") as f:
        return json.load(f)

# Exact two-sided 95% t-critical value for n=10 seeds (df=9)
T_CRIT_95 = 2.262157

CONFIG_META = {
    "A": {"label": r"$5\times 1$", "color": "#0072B2"},
    "B": {"label": r"$10\times 1$", "color": "#009E73"},
    "C": {"label": r"$15\times 1$", "color": "#D55E00"},
    "D": {"label": r"$10\times 2$", "color": "#CC79A7"},
    "E": {"label": r"$10\times 4$", "color": "#E69F00"},
    "15x2": {"label": r"$15\times 2$", "color": "#CC79A7"},
    "15x4": {"label": r"$15\times 4$", "color": "#E69F00"},
}


def load_curves(subdir: str, prefix: str, cfg: str, n_seeds: int = 10):
    """Load (steps, curves[n_seeds, T]) and final_returns[n_seeds] for a config."""
    curves = []
    final_returns = []
    steps = None
    for seed in range(1, n_seeds + 1):
        run_dir = BASE_DIR / subdir / f"{prefix}_{cfg}_seed{seed}"
        if not run_dir.exists():
            run_dir = BASE_DIR / subdir / "ablation_epochs_x_minibatches" / f"{prefix}_{cfg}_seed{seed}"
        with open(run_dir / "summary.json", "r") as f:
            summary = json.load(f)
        reward_keys = sorted(k for k in summary if k.endswith("average_episode_rewards"))
        if not reward_keys:
            raise ValueError(f"No average_episode_rewards key in {run_dir}")
        pts = summary[reward_keys[0]]
        cur_steps = np.array([p[1] for p in pts], dtype=float)
        cur_vals = np.array([p[2] for p in pts], dtype=float)
        if steps is None:
            steps = cur_steps
        elif not np.array_equal(steps, cur_steps):
            raise ValueError(f"Step grid mismatch in {run_dir}")
        curves.append(cur_vals)

        with open(run_dir / "DONE.json", "r") as f:
            done = json.load(f)
        final_returns.append(float(done["final_return"]))

    return steps, np.vstack(curves), np.array(final_returns, dtype=float)


def smooth_curves(curves: np.ndarray, window: int) -> np.ndarray:
    """Apply causal rolling mean per seed with min_periods=1."""
    if window <= 1:
        return curves
    return np.vstack([
        pd.Series(row).rolling(window=window, min_periods=1).mean().to_numpy()
        for row in curves
    ])


def mean_and_ci95(curves: np.ndarray):
    """Compute mean and half-width of 95% t-interval across seeds (axis=0)."""
    mean = curves.mean(axis=0)
    std = curves.std(axis=0, ddof=1)
    ci95 = T_CRIT_95 * std / np.sqrt(curves.shape[0])
    return mean, ci95


def plot_fig1():
    """Generate fig1_core_reproduction.pdf (2x3 grid: Spread, Reference, Comm ReLU)."""
    paper_data = load_paper_curves()
    envs = [
        {
            "title": "Spread (3 agents)",
            "subdir": "spread",
            "prefix": "spread",
            "paper_env": "spread",
            "smooth": 15,
            "xlim": (0, 20.0),
            "ylim": (-150, -105),
        },
        {
            "title": "Reference (2 agents)",
            "subdir": "reference",
            "prefix": "reference",
            "paper_env": "reference",
            "smooth": 3,
            "xlim": (0, 3.0),
            "ylim": (-30, -6.5),
        },
        {
            "title": "Comm [ReLU] (2 agents)",
            "subdir": "comm/relu",
            "prefix": "comm_relu",
            "paper_env": "comm",
            "smooth": 3,
            "xlim": (0, 2.0),
            "ylim": (-40, -8.5),
        },
    ]

    rows = [
        {
            "row_label": "Varying PPO Epochs",
            "configs": {
                "spread": ["A", "B", "C"],
                "reference": ["A", "B", "C"],
                "comm": ["A", "B", "C"],
            },
            "labels": [r"$5\times 1$", r"$10\times 1$", r"$15\times 1$"],
            "colors": ["#0072B2", "#009E73", "#D55E00"],
            "legend_title": r"1 mini-batch",
            "paper_prefix": "fig6a",
            "paper_suffix": "epochs",
            "paper_keys": ["5_epochs", "10_epochs", "15_epochs"],
        },
        {
            "row_label": "Varying Mini-Batches",
            "configs": {
                "spread": ["B", "D", "E"],
                "reference": ["C", "15x2", "15x4"],
                "comm": ["C", "15x2", "15x4"],
            },
            "labels": ["1 mini-batch", "2 mini-batches", "4 mini-batches"],
            "colors": ["#009E73", "#CC79A7", "#E69F00"],
            "legend_title": "Spread: 10 epochs\nRef./Comm: 15 epochs",
            "paper_prefix": "fig6b",
            "paper_suffix": "mb",
            "paper_keys": ["1_minibatch", "2_minibatches", "4_minibatches"],
        },
    ]

    # REVIEW(Matthias): figsize 5.6 -> 5.25 in and tight_layout top 0.89 -> 0.955 (verification pass,
    # 15 Dec): removes the blank band between the style legend and the panel titles; same panels.
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.25), constrained_layout=False)

    stats_summary = []

    for r_idx, row_info in enumerate(rows):
        for c_idx, env in enumerate(envs):
            ax = axes[r_idx, c_idx]
            paper_key = f"{row_info['paper_prefix']}_{env['paper_env']}_{row_info['paper_suffix']}"
            paper_curves = paper_data[paper_key]["curves"]
            env_cfgs = row_info["configs"][env["paper_env"]]

            for cfg, label, color, p_key in zip(
                env_cfgs, row_info["labels"], row_info["colors"], row_info["paper_keys"]
            ):
                steps, curves, finals = load_curves(env["subdir"], env["prefix"], cfg)
                smoothed = smooth_curves(curves, env["smooth"])
                mean, ci95 = mean_and_ci95(smoothed)
                x_m = steps / 1e6

                ax.plot(x_m, mean, color=color, label=label, zorder=4)
                ax.fill_between(x_m, mean - ci95, mean + ci95, color=color, alpha=0.18, linewidth=0, zorder=2)

                # Overlay digitized original paper curve in matching color (dashed)
                p_pts = np.array(paper_curves[p_key], dtype=float)
                ax.plot(
                    p_pts[:, 0] / 1e6,
                    p_pts[:, 1],
                    color=color,
                    linestyle="--",
                    linewidth=1.35,
                    alpha=0.85,
                    zorder=3,
                )

                stats_summary.append((env["title"], f"row{r_idx}_{cfg}", finals.mean(), finals.std(ddof=1)))

            ax.set_xlim(env["xlim"])
            ax.set_ylim(env["ylim"])
            if r_idx == 0:
                ax.set_title(env["title"], pad=8)
            if r_idx == 1:
                ax.set_xlabel("Environment Steps (M)")
            if c_idx == 0:
                ax.set_ylabel(f"{row_info['row_label']}\nEpisode Return")

            if c_idx == 2:
                handles, labels = ax.get_legend_handles_labels()
                ax.legend(
                    handles,
                    labels,
                    title=row_info["legend_title"],
                    title_fontsize=7.8,
                    loc="center left",
                    bbox_to_anchor=(1.03, 0.5),
                    frameon=True,
                    framealpha=0.9,
                    edgecolor="#CCCCCC",
                    fontsize=8.2,
                )

    style_handles = [
        Line2D([0], [0], color="#333333", linestyle="-", linewidth=1.6),
        Line2D([0], [0], color="#333333", linestyle="--", linewidth=1.35),
    ]
    style_labels = [
        r"Ours (mean $\pm$ 95\% CI, $n = 10$)",
        r"Original paper (Yu et al., 2022)",
    ]
    fig.legend(
        style_handles,
        style_labels,
        loc="upper center",
        bbox_to_anchor=(0.47, 0.945),
        ncol=2,
        frameon=True,
        framealpha=0.9,
        edgecolor="#CCCCCC",
        fontsize=8.5,
    )
    fig.suptitle(
        "Core MAPPO Reproduction vs. Original Paper",
        fontsize=11.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 0.90, 0.955])

    out_path = OUT_DIR / "core_reproduction.pdf"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path, stats_summary


def plot_fig2():
    """Generate comm_activation.pdf (Comm Tanh vs ReLU in the five Comm settings of the paper's
    Fig. 6: 5x1, 10x1, 15x1, 15x2, 15x4, + speed summary)."""
    paper_data = load_paper_curves()
    # REVIEW(Matthias): the paper's 2- and 4-mini-batch Comm curves are now paired with our 15x2 and
    # 15x4 runs (were D = 10x2 and E = 10x4), as in Figure 1, Table 3 and the RMSE of Section 4.1
    # (verification pass, 15 Dec).
    comm_paper_map = {
        "A": ("fig6a_comm_epochs", "5_epochs"),
        "B": ("fig6a_comm_epochs", "10_epochs"),
        "C": ("fig6a_comm_epochs", "15_epochs"),
        "15x2": ("fig6b_comm_mb", "2_minibatches"),
        "15x4": ("fig6b_comm_mb", "4_minibatches"),
    }
    configs = ["A", "B", "C", "15x2", "15x4"]
    # REVIEW(Matthias): figsize 5.5 -> 5.2 in and tight_layout top 0.89 -> 0.955 (15 Dec), as in
    # plot_fig1: removes the blank band between the legend and the panel titles; same panels.
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.2), constrained_layout=False)
    axes_flat = axes.flatten()

    relu_color = "#0072B2"
    tanh_color = "#D55E00"
    outlier_color = "#8B0000"

    threshold = -14.0
    steps_to_thresh = {"ReLU": [], "Tanh": []}
    summary_rows = []

    for idx, cfg in enumerate(configs):
        ax = axes_flat[idx]

        # ReLU
        steps_r, curves_r, finals_r = load_curves("comm/relu", "comm_relu", cfg)
        sm_r = smooth_curves(curves_r, 3)
        mean_r, ci_r = mean_and_ci95(sm_r)
        x_r = steps_r / 1e6

        # Tanh
        steps_t, curves_t, finals_t = load_curves("comm/tanh", "comm", cfg)
        sm_t = smooth_curves(curves_t, 3)
        mean_t, ci_t = mean_and_ci95(sm_t)
        x_t = steps_t / 1e6

        ax.plot(x_r, mean_r, color=relu_color, label=r"ReLU (mean $\pm$ 95\% CI)")
        ax.fill_between(x_r, mean_r - ci_r, mean_r + ci_r, color=relu_color, alpha=0.18, linewidth=0)

        ax.plot(x_t, mean_t, color=tanh_color, label=r"Tanh (mean $\pm$ 95\% CI)")
        ax.fill_between(x_t, mean_t - ci_t, mean_t + ci_t, color=tanh_color, alpha=0.18, linewidth=0)

        # Highlight non-converging Tanh A seed (seed 8, index 7)
        if cfg == "A":
            seed8 = sm_t[7]
            ax.plot(
                x_t,
                seed8,
                color=outlier_color,
                linestyle="--",
                linewidth=1.3,
                label="Tanh seed 8 (non-conv.)",
            )
            ax.annotate(
                f"Tanh seed 8\n(final {finals_t[7]:.2f})",
                xy=(1.75, seed8[-1]),
                xytext=(1.12, -31.0),
                fontsize=7.5,
                color=outlier_color,
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=outlier_color, lw=1.0),
            )
        # Highlight the Tanh 15x4 seed that drops in its last three logged points (seed 1, index 0)
        if cfg == "15x4":
            seed1 = sm_t[0]
            ax.plot(
                x_t,
                seed1,
                color=outlier_color,
                linestyle="--",
                linewidth=1.3,
                label="Tanh seed 1 (drops at the end)",
            )
            ax.annotate(
                f"Tanh seed 1\n(final {finals_t[0]:.2f})",
                xy=(x_t[-1], seed1[-1]),
                xytext=(1.12, -31.0),
                fontsize=7.5,
                color=outlier_color,
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=outlier_color, lw=1.0),
            )

        p_grp, p_key = comm_paper_map[cfg]
        p_pts = np.array(paper_data[p_grp]["curves"][p_key], dtype=float)
        ax.plot(
            p_pts[:, 0] / 1e6,
            p_pts[:, 1],
            color="#333333",
            linestyle="--",
            linewidth=1.3,
            alpha=0.85,
            label="Paper MAPPO (Yu et al.)",
            zorder=3,
        )

        ax.set_title(CONFIG_META[cfg]["label"], pad=6)
        ax.set_xlim(0, 2.0)
        ax.set_ylim(-40, -8.5)
        if idx >= 3:
            ax.set_xlabel("Environment Steps (M)")
        if idx % 3 == 0:
            ax.set_ylabel("Episode Return")

        # Compute steps to reach threshold on unsmoothed mean
        raw_mean_r = curves_r.mean(axis=0)
        raw_mean_t = curves_t.mean(axis=0)
        sr = steps_r[np.argmax(raw_mean_r >= threshold)] / 1e6 if np.any(raw_mean_r >= threshold) else np.nan
        st = steps_t[np.argmax(raw_mean_t >= threshold)] / 1e6 if np.any(raw_mean_t >= threshold) else np.nan
        steps_to_thresh["ReLU"].append(sr)
        steps_to_thresh["Tanh"].append(st)

        summary_rows.append((cfg, finals_r.mean(), finals_r.std(ddof=1), finals_t.mean(), finals_t.std(ddof=1), sr, st))

    # 6th panel: Convergence speed comparison (Steps to mean return >= -14)
    ax6 = axes_flat[5]
    x_pos = np.arange(len(configs))
    width = 0.36
    bars_r = ax6.bar(x_pos - width / 2, steps_to_thresh["ReLU"], width, color=relu_color, alpha=0.88, label="ReLU")
    bars_t = ax6.bar(x_pos + width / 2, steps_to_thresh["Tanh"], width, color=tanh_color, alpha=0.88, label="Tanh")

    for bar in bars_r:
        h = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width() / 2 - 0.02, h + 0.04, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6, color=relu_color, fontweight="bold")
    for bar in bars_t:
        h = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width() / 2 + 0.02, h + 0.04, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6, color=tanh_color, fontweight="bold")

    ax6.set_title(r"Convergence Speed (Steps to Return $\ge -14$)", pad=6)
    ax6.set_xticks(x_pos)
    ax6.set_xticklabels([CONFIG_META[c]["label"] for c in configs], fontsize=8.0)
    ax6.set_ylabel("Environment Steps (M)")
    ax6.set_xlabel("Configuration")
    ax6.set_ylim(0, 2.05)

    shared_handles = [
        Line2D([0], [0], color=relu_color, linestyle="-", linewidth=1.8),
        Line2D([0], [0], color=tanh_color, linestyle="-", linewidth=1.8),
        Line2D([0], [0], color=outlier_color, linestyle="--", linewidth=1.3),
        Line2D([0], [0], color="#333333", linestyle="--", linewidth=1.35),
    ]
    shared_labels = [
        r"ReLU (mean $\pm$ 95\% CI)",
        r"Tanh (mean $\pm$ 95\% CI)",
        r"Single Tanh seed (8 in $5\times 1$, 1 in $15\times 4$)",
        r"Paper MAPPO (Yu et al.)",
    ]
    fig.legend(
        shared_handles,
        shared_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=4,
        frameon=True,
        framealpha=0.9,
        edgecolor="#CCCCCC",
        fontsize=8.2,
    )

    fig.suptitle(
        r"Comm (simple\_speaker\_listener): ReLU vs. Tanh in the Five Comm Settings of the Paper's Fig.~6 ($n = 10$ seeds)",
        fontsize=11.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])

    out_path = OUT_DIR / "comm_activation.pdf"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path, summary_rows


if __name__ == "__main__":
    p1, s1 = plot_fig1()
    print(f"Saved {p1} ({p1.stat().st_size} bytes)")
    for env_title, cfg, m, sd in s1:
        print(f"  Fig1 | {env_title} | {cfg}: {m:.2f} ± {sd:.2f}")

    p2, s2 = plot_fig2()
    print(f"Saved {p2} ({p2.stat().st_size} bytes)")
    for cfg, mr, sdr, mt, sdt, sr, st in s2:
        print(
            f"  Fig2 | {cfg}: ReLU={mr:.2f} ± {sdr:.2f} (steps>=-14: {sr:.2f}M) | "
            f"Tanh={mt:.2f} ± {sdt:.2f} (steps>=-14: {st:.2f}M)"
        )
