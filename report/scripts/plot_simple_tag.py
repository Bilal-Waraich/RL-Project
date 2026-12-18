#!/usr/bin/env python3
"""Generate Figures 6 and 7 for the RL report from the simple_tag results exported to report/data/."""

import io
import os
import subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

import fig_style as fs

REPORT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPORT_DIR, "data")
FIG_DIR = os.path.join(REPORT_DIR, "figures")

CONFIGS = ["A", "B", "C", "D", "E"]
CONFIG_LABELS = {
    "A": r"$5\times 1$",
    "B": r"$10\times 1$ (default)",
    "C": r"$15\times 1$",
    "D": r"$10\times 2$",
    "E": r"$10\times 4$",
}
SHORT_LABELS = {
    "A": r"$5\times 1$",
    "B": r"$10\times 1$",
    "C": r"$15\times 1$",
    "D": r"$10\times 2$",
    "E": r"$10\times 4$",
}
# Figure 7 keeps its original colours (matplotlib tab10) rather than the
# shared per-configuration palette in fig_style.
COLORS = {
    "A": "#1f77b4",
    "B": "#d62728",
    "C": "#2ca02c",
    "D": "#ff7f0e",
    "E": "#9467bd",
}


def read_data_csv(rel_path: str) -> pd.DataFrame:
    """Read a CSV file from report/data/."""
    return pd.read_csv(os.path.join(DATA_DIR, rel_path))


def setup_style() -> None:
    fs.apply()


# Every panel of Figure 7 gets the same cell and the same axes box (inches),
# so (a) left, (a) right and (b) print at identical size side by side.
# Three cells span \textwidth: (a) is included at 0.664, (b) at 0.332 \linewidth.
CELL_W, CELL_H = fs.TEXT_W * 0.332, 2.1
AX_L, AX_R, AX_B, AX_T = 0.44, 0.06, 0.36, 0.2


def make_panels(n: int):
    fig = plt.figure(figsize=(CELL_W * n, CELL_H))
    W = CELL_W * n
    axes = [
        fig.add_axes([
            (i * CELL_W + AX_L) / W,
            AX_B / CELL_H,
            (CELL_W - AX_L - AX_R) / W,
            (CELL_H - AX_B - AX_T) / CELL_H,
        ])
        for i in range(n)
    ]
    return fig, axes


def plot_fig6() -> dict:
    """Generate Figure 6: simple_tag self-play curves and 25x25 cross-play additive model.

    Uses the --standard_mpe runs (tagstd_sweep: 5 seeds per config, standard MPE physics),
    the runs the report text describes. tag_sweep holds the earlier 3-seed runs with
    on-policy's double-acceleration physics.
    """
    df_sp = read_data_csv("tagstd_sweep/tagstd_ippo_sweep_merged.csv")
    df_cp = read_data_csv("tagstd_sweep/crossplay/crossplay_stochastic.csv")
    df_cp_sum = read_data_csv("tagstd_sweep/crossplay/crossplay_stochastic_summary.csv")
    n_seeds = int(df_sp.groupby("config")["seed"].nunique().min())

    fig, (ax1, ax2) = make_panels(2)

    # --- Panel (a): Self-play learning curves ---
    sp_stats = {}
    smooth_win = 15  # 15 * 3200 = 48k steps rolling mean
    for cfg in CONFIGS:
        sub = df_sp[df_sp["config"] == cfg].copy()
        piv = sub.pivot(
            index="total_num_steps", columns="seed", values="touches_per_episode"
        ).sort_index()
        piv_smooth = piv.rolling(window=smooth_win, min_periods=1).mean()
        steps = piv_smooth.index.values / 1e6
        mean = piv_smooth.mean(axis=1).values
        sd = piv_smooth.std(axis=1, ddof=1).values

        ax1.plot(
            steps, mean, color=COLORS[cfg], lw=fs.LW, label=SHORT_LABELS[cfg]
        )
        ax1.fill_between(
            steps, mean - sd, mean + sd, color=COLORS[cfg], alpha=fs.BAND_ALPHA
        )
        # Final 10% mean across seeds (matches tag_ippo_sweep_final.csv)
        tail = piv.iloc[-int(len(piv) * 0.1) :].mean(axis=0)
        sp_stats[cfg] = (float(tail.mean()), float(tail.std(ddof=1)))

    ax1.set_title(rf"Self-play ({n_seeds} seeds)")
    ax1.set_xlabel(fs.STEPS_LABEL)
    ax1.set_ylabel("Predator touches per episode")
    ax1.set_xlim(0, 2.0)
    ax1.set_ylim(0, 2.0)
    ax1.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax1.legend(loc="upper right", ncol=3, fontsize=fs.TINY_PT, columnspacing=0.6, handlelength=1.0)

    # --- Panel (b): Cross-play additive model ---
    # Grand mean over the learned-vs-learned cross-play matrix (exclude the random and
    # EPyMARL anchor opponents), as in analyse_tag_crossplay.py
    cp_learned = df_cp[df_cp["pred_cfg"].isin(CONFIGS) & df_cp["prey_cfg"].isin(CONFIGS)]
    mu = float(cp_learned["touches"].mean())
    n_runs = int((cp_learned["pred_cfg"] + cp_learned["pred_seed"].astype(str)).nunique())

    ax2.axvline(0.0, color="gray", linestyle="--", lw=fs.LW_REF * 0.7, alpha=0.7)
    ax2.axhline(0.0, color="gray", linestyle="--", lw=fs.LW_REF * 0.7, alpha=0.7)

    offsets = {
        "A": (0.05, 0.035, "left", "bottom"),
        "B": (-0.05, 0.035, "right", "bottom"),
        "C": (0.05, -0.03, "left", "top"),
        "D": (-0.07, 0.03, "right", "bottom"),
        "E": (-0.07, -0.03, "right", "top"),
    }
    cp_stats = {}
    for _, row in df_cp_sum.iterrows():
        cfg = row["config"]
        px = float(row["predator_strength"])
        px_sd = float(row["predator_strength_sd"])
        py = float(row["prey_strength"])
        py_sd = float(row["prey_strength_sd"])
        cp_stats[cfg] = (px, px_sd, py, py_sd)

        ax2.errorbar(
            px,
            py,
            xerr=px_sd,
            yerr=py_sd,
            fmt="o",
            color=COLORS[cfg],
            ecolor=COLORS[cfg],
            elinewidth=0.9,
            capsize=2,
            markersize=4,
            label=CONFIG_LABELS[cfg],
            zorder=4,
        )
        dx, dy, ha, va = offsets[cfg]
        ax2.annotate(
            SHORT_LABELS[cfg],
            xy=(px, py),
            xytext=(px + dx, py + dy),
            ha=ha,
            va=va,
            fontsize=fs.TINY_PT,
            color=COLORS[cfg],
        )

    ax2.set_title(rf"${n_runs}\times {n_runs}$ cross-play ($\mu = {mu:.2f}$)")
    ax2.set_xlabel(r"Predator strength effect")
    ax2.set_ylabel("Prey strength effect")
    ax2.set_xlim(-0.8, 0.95)
    ax2.set_ylim(-0.42, 0.36)

    out_path = os.path.join(FIG_DIR, "simple_tag_selfplay_crossplay.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    return {"out_path": out_path, "sp_stats": sp_stats, "cp_stats": cp_stats, "mu": mu}


def plot_fig7() -> dict:
    """Generate Figure 7: IPPO predators A-E vs frozen EPyMARL MADDPG prey."""
    df_bl = read_data_csv("tagfixprey_sweep/baseline/baseline_stochastic.csv")
    df_sum = read_data_csv("tagfixprey_sweep/baseline/baseline_stochastic_summary.csv")

    fig, (ax,) = make_panels(1)

    fp_stats = {}
    for cfg in CONFIGS:
        sub = df_bl[(df_bl["pred_cfg"] == cfg) & (df_bl["pred_step"] > 0)].copy()
        piv = sub.pivot(
            index="pred_step", columns="pred_seed", values="touches"
        ).sort_index()
        steps = piv.index.values / 1e6
        mean = piv.mean(axis=1).values
        sd = piv.std(axis=1, ddof=1).values
        n_seeds = piv.shape[1]

        ax.plot(
            steps,
            mean,
            color=COLORS[cfg],
            lw=fs.LW,
            marker="o",
            markersize=1.8,
            label=SHORT_LABELS[cfg],
        )
        ax.fill_between(
            steps, mean - sd, mean + sd, color=COLORS[cfg], alpha=fs.BAND_ALPHA
        )
        fp_stats[cfg] = {
            "n_seeds": int(n_seeds),
            "max_step_M": float(steps.max()),
            "final_mean": float(mean[-1]),
            "final_sd": float(sd[-1]),
            "peak_mean": float(mean.max()),
        }

    # EPyMARL reference lines and random baseline
    ax.axhline(1.85, color="#333333", linestyle="--", lw=0.8, zorder=2)
    ax.text(
        10.25,
        1.88,
        "EPyMARL",
        ha="left",
        va="bottom",
        fontsize=fs.TINY_PT,
        color="#333333",
    )

    ax.axhline(0.62, color="#666666", linestyle="-.", lw=0.8, zorder=2)
    ax.text(
        10.25,
        0.65,
        "EPyMARL, sum",
        ha="left",
        va="bottom",
        fontsize=fs.TINY_PT,
        color="#555555",
    )

    rand_val = float(df_bl.loc[df_bl["pred_cfg"] == "random", "touches"].iloc[0])
    ax.axhline(rand_val, color="#888888", linestyle=":", lw=0.8, zorder=2)
    ax.text(
        10.25,
        rand_val + 0.03,
        "Random",
        ha="left",
        va="bottom",
        fontsize=fs.TINY_PT,
        color="#666666",
    )

    ax.set_title("Against frozen MADDPG prey")
    ax.set_xlabel(fs.STEPS_LABEL)
    ax.set_ylabel("Predator touches per episode")
    ax.set_xlim(0, 20.3)
    ax.set_ylim(-0.02, 2.75)
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.legend(loc="upper left", ncol=3, fontsize=fs.TINY_PT, columnspacing=0.6, handlelength=1.0)

    out_path = os.path.join(FIG_DIR, "simple_tag_fixed_prey.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    return {"out_path": out_path, "fp_stats": fp_stats, "rand_val": rand_val, "summary_rows": len(df_sum)}


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    setup_style()
    res6 = plot_fig6()
    res7 = plot_fig7()
    print("Generated Figure 6:", res6["out_path"])
    print("  Grand mean mu:", round(res6["mu"], 4))
    for c in CONFIGS:
        m, s = res6["sp_stats"][c]
        px, px_sd, py, py_sd = res6["cp_stats"][c]
        print(
            f"  {c}: self-play tail={m:.3f}±{s:.3f}, pred_str={px:+.3f}±{px_sd:.3f}, prey_str={py:+.3f}±{py_sd:.3f}"
        )
    print("Generated Figure 7:", res7["out_path"])
    print("  Random baseline:", res7["rand_val"])
    for c in CONFIGS:
        st = res7["fp_stats"][c]
        print(
            f"  {c} ({st['n_seeds']} seeds, {st['max_step_M']:.0f}M): final={st['final_mean']:.3f}±{st['final_sd']:.3f}, peak={st['peak_mean']:.3f}"
        )


if __name__ == "__main__":
    main()
