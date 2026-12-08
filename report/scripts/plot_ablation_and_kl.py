#!/usr/bin/env python3
"""Generate Figure 3 (3x3 ablation grid + mechanism) and Figure 4 (KL early stopping).

Outputs:
  report/figures/fig3_ablation_mechanism.pdf
  report/figures/fig4_kl_stopping.pdf

Run from the repository root with:
  MPLCONFIGDIR=/tmp/matplotlib on-policy/.venv/bin/python report/scripts/plot_ablation_and_kl.py
"""
import io
import os
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# Publication styling
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"\usepackage{lmodern}",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

REPORT_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = REPORT_DIR.parent
DATA_DIR = REPORT_DIR / "data"
SPREAD_KL_DIR = REPO_DIR / "on-policy/onpolicy/scripts/results/spread_kl"
FIG_DIR = REPORT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

INK = "#1a1a1a"
MUTED = "#555555"
GRID_COLOR = "#e5e5e5"

# 3x3 grid mapping: (epochs, minibatches) -> config name
GRID_CFG = {
    (5, 1): "A",
    (5, 2): "5x2",
    (5, 4): None,
    (10, 1): "B",
    (10, 2): "D",
    (10, 4): "E",
    (15, 1): "C",
    (15, 2): "15x2",
    (15, 4): "15x4",
}

CFG_ORDER = ["A", "5x2", "B", "C", "D", "15x2", "E", "15x4"]
CFG_LABEL = {
    "A": r"A ($5\times 1$)",
    "5x2": r"$5\times 2$",
    "B": r"B ($10\times 1$)",
    "D": r"D ($10\times 2$)",
    "E": r"E ($10\times 4$)",
    "C": r"C ($15\times 1$)",
    "15x2": r"$15\times 2$",
    "15x4": r"$15\times 4$",
}
CFG_COLOR = {
    "A": "#2b6cb0",
    "5x2": "#805ad5",
    "B": "#38a169",
    "C": "#d69e2e",
    "D": "#dd6b20",
    "15x2": "#e53e3e",
    "E": "#d53f8c",
    "15x4": "#4a5568",
}


def load_data_csv(rel_path: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / rel_path, dtype={"config": str})


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def plot_fig3() -> Path:
    cells = load_data_csv("cross_env/cells.csv")
    per_seed = load_data_csv("cross_env/coop_per_seed.csv")

    fig = plt.figure(figsize=(11.2, 6.2))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.12, 1.0], hspace=0.42, wspace=0.45)

    envs = [
        ("spread", "Spread (20M steps, thr = -120)", 1),
        ("reference", "Reference (10M steps, thr = -11)", 2),
        ("comm", "Comm ReLU (10M steps, thr = -14)", 2),
    ]
    epochs_list = [5, 10, 15]
    mb_list = [1, 2, 4]

    cmap = plt.get_cmap("YlGnBu")

    for idx, (env, title, dec) in enumerate(envs):
        ax = fig.add_subplot(gs[0, 2 * idx : 2 * idx + 2])
        sub = cells[cells["env"] == env].set_index("config")

        mat = np.full((3, 3), np.nan)
        for r, ep in enumerate(epochs_list):
            for c, mb in enumerate(mb_list):
                cfg = GRID_CFG[(ep, mb)]
                if cfg is not None and cfg in sub.index:
                    mat[r, c] = float(sub.loc[cfg, "mean"])

        vmin = np.nanmin(mat)
        vmax = np.nanmax(mat)
        # Avoid zero range
        if vmax - vmin < 1e-9:
            vmax = vmin + 1.0

        for r, ep in enumerate(epochs_list):
            for c, mb in enumerate(mb_list):
                cfg = GRID_CFG[(ep, mb)]
                if cfg is None or cfg not in sub.index:
                    rect = mpatches.Rectangle(
                        (c - 0.5, r - 0.5), 1, 1,
                        facecolor="#f0f0f0", edgecolor="#cccccc", hatch="///", lw=0.8
                    )
                    ax.add_patch(rect)
                    ax.text(c, r, "not run", ha="center", va="center", fontsize=7.5, color="#777777")
                    continue

                row = sub.loc[cfg]
                val = float(row["mean"])
                sd = float(row["sd"])
                steps = row["median_steps_to_thr"]
                never = int(row["never_reached"]) if not pd.isna(row["never_reached"]) else 0

                norm_val = (val - vmin) / (vmax - vmin)
                # Map higher return -> darker blue-green; keep lower end light enough for black text
                color = cmap(0.12 + 0.78 * norm_val)
                rect = mpatches.Rectangle(
                    (c - 0.5, r - 0.5), 1, 1,
                    facecolor=color, edgecolor="white", lw=1.5
                )
                ax.add_patch(rect)

                txt_color = "white" if norm_val > 0.62 else INK
                sub_color = "#e6eef5" if norm_val > 0.62 else MUTED

                if pd.isna(steps):
                    spd_str = f"never ({never}/10)"
                else:
                    spd_str = f"thr: {steps / 1e6:.1f}M"
                    if never > 0:
                        spd_str += f" ({10 - never}/10)"

                cfg_tag = CFG_LABEL[cfg] if cfg in {"A", "B", "C", "D", "E"} else cfg
                ax.text(c, r - 0.27, cfg_tag, ha="center", va="center", fontsize=6.6, color=sub_color)
                ax.text(
                    c, r + 0.02,
                    f"{val:.{dec}f} $\\pm$ {sd:.{dec}f}",
                    ha="center", va="center", fontsize=7.2, fontweight="bold", color=txt_color
                )
                ax.text(c, r + 0.29, spd_str, ha="center", va="center", fontsize=6.4, color=sub_color)

        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(2.5, -0.5)
        ax.set_xticks(range(3))
        ax.set_xticklabels([str(m) for m in mb_list])
        ax.set_yticks(range(3))
        ax.set_yticklabels([str(e) for e in epochs_list])
        ax.set_xlabel("Mini-batches per epoch")
        if idx == 0:
            ax.set_ylabel("PPO epochs")
        ax.set_title(title, pad=8, fontweight="bold", color=INK)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)

    # Panel (d): |ratio - 1| vs final return on Spread
    sp = per_seed[per_seed["env"] == "spread"].copy()
    ax_mov = fig.add_subplot(gs[1, 0:3])
    ax_ent = fig.add_subplot(gs[1, 3:6], sharey=ax_mov)

    for cfg in CFG_ORDER:
        g = sp[sp["config"] == cfg]
        ax_mov.scatter(
            g["movement"] * 1e3, g["score"],
            s=30, color=CFG_COLOR[cfg], edgecolor="white", linewidth=0.7,
            label=CFG_LABEL[cfg], zorder=3, alpha=0.92
        )
        ax_ent.scatter(
            g["entropy_final"], g["score"],
            s=30, color=CFG_COLOR[cfg], edgecolor="white", linewidth=0.7,
            label=CFG_LABEL[cfg], zorder=3, alpha=0.92
        )

    rho_mov = spearman_rho(sp["movement"].to_numpy(), sp["score"].to_numpy())
    rho_ent = spearman_rho(sp["entropy_final"].to_numpy(), sp["score"].to_numpy())

    ax_mov.set_xscale("log")
    ax_mov.set_xlabel(r"Policy movement, mean $|\mathrm{ratio} - 1| \times 10^3$ (log scale)")
    ax_mov.set_ylabel("Final return (Spread)")
    ax_mov.set_title(f"Spread: Policy movement vs. return (Spearman $\\rho = {rho_mov:+.2f}$)", fontweight="bold", color=INK)
    ax_mov.grid(True, which="major", color=GRID_COLOR, lw=0.7)
    ax_mov.set_axisbelow(True)

    ax_ent.set_xlabel(r"Final policy entropy (last 10\% mean)")
    plt.setp(ax_ent.get_yticklabels(), visible=False)
    ax_ent.set_title(f"Spread: Policy entropy vs. return (Spearman $\\rho = {rho_ent:+.2f}$)", fontweight="bold", color=INK)
    ax_ent.grid(True, color=GRID_COLOR, lw=0.7)
    ax_ent.set_axisbelow(True)

    # Annotate 15x4 entropy collapse cluster
    g15x4 = sp[sp["config"] == "15x4"]
    ax_ent.annotate(
        r"$15\times 4$ collapse" + "\n(entropy 0.15)",
        xy=(g15x4["entropy_final"].mean(), g15x4["score"].mean()),
        xytext=(0.20, -130.5),
        fontsize=7.5, color=CFG_COLOR["15x4"],
        arrowprops=dict(arrowstyle="->", color=CFG_COLOR["15x4"], lw=0.9),
    )

    handles, labels = ax_mov.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center", ncol=8, frameon=False,
        bbox_to_anchor=(0.5, -0.01), handletextpad=0.3, columnspacing=1.0
    )

    out_path = FIG_DIR / "fig3_ablation_mechanism.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out_path


def plot_fig4() -> Path:
    summary = pd.read_csv(SPREAD_KL_DIR / "summary.csv")

    configs = [
        ("A", 5, 1, r"Config A ($5\times 1$, 5 updates/iter)"),
        ("5x2", 5, 2, r"Config $5\times 2$ ($5\times 2$, 10 updates/iter)"),
        ("C", 15, 1, r"Config C ($15\times 1$, 15 updates/iter)"),
        ("15x2", 15, 2, r"Config $15\times 2$ ($15\times 2$, 30 updates/iter)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.2), sharex=True, sharey=True)
    axes = axes.ravel()

    c_p1 = "#d95f02"   # orange-red: uncapped Phase 1
    c_p2 = "#1b7837"   # green/teal: KL early stop Phase 2
    smooth_win = 60    # 60 * 3200 = 192k env steps rolling mean

    for ax, (cfg, ep, mb, title) in zip(axes, configs):
        s1 = summary[(summary["config"] == cfg) & (summary["phase"] == "phase1_kllog")]
        s2 = summary[(summary["config"] == cfg) & (summary["phase"] == "phase2_klstop00078")]
        phase_legends = {
            "kllog": (
                f"No cap: {s1['final_return'].mean():.1f} $\\pm$ {s1['final_return'].std(ddof=1):.1f} "
                f"({s1['eff_updates_per_iter'].mean():.1f} upd, KL {s1['kl_median'].mean():.4f})"
            ),
            "klstop00078": (
                f"KL cap: {s2['final_return'].mean():.1f} $\\pm$ {s2['final_return'].std(ddof=1):.1f} "
                f"({s2['eff_updates_per_iter'].mean():.1f} upd, KL {s2['kl_median'].mean():.4f})"
            ),
        }
        for phase_tag, label, color, ls in [
            ("kllog", "Phase 1: No KL cap", c_p1, "-"),
            ("klstop00078", r"Phase 2: KL stop ($\le 0.0078$)", c_p2, "-"),
        ]:
            curves = []
            steps = None
            for seed in (1, 2, 3):
                p = SPREAD_KL_DIR / f"spr_{cfg}_ep{ep}_mb{mb}_seed{seed}_{phase_tag}.csv"
                df = pd.read_csv(p)
                if steps is None:
                    steps = df["total_num_steps"].to_numpy() / 1e6
                sm = df["average_episode_rewards"].rolling(smooth_win, min_periods=1).mean().to_numpy()
                curves.append(sm)
            arr = np.vstack(curves)
            mean = arr.mean(axis=0)
            std = arr.std(axis=0, ddof=1)
            ax.plot(steps, mean, color=color, lw=1.6, ls=ls, label=phase_legends[phase_tag], zorder=3)
            ax.fill_between(steps, mean - std, mean + std, color=color, alpha=0.18, lw=0, zorder=2)

        ax.axhline(-112.0, color="#555555", lw=0.9, ls="--", zorder=1)
        ax.text(0.4, -111.2, "Best Spread (-112.0)", fontsize=7.0, color="#555555")

        ax.legend(
            loc="lower right", frameon=True, framealpha=0.92,
            edgecolor="#dddddd", fontsize=7.0, handlelength=1.6,
        )

        ax.set_title(title, fontweight="bold", color=INK, pad=6)
        ax.grid(True, color=GRID_COLOR, lw=0.7)
        ax.set_axisbelow(True)
        ax.set_xlim(0, 20.0)
        ax.set_ylim(-158, -108)

    axes[2].set_xlabel("Environment steps (millions)")
    axes[3].set_xlabel("Environment steps (millions)")
    axes[0].set_ylabel("Average episode return")
    axes[2].set_ylabel("Average episode return")

    from matplotlib.lines import Line2D
    top_handles = [
        Line2D([0], [0], color=c_p1, lw=1.8, ls="-"),
        Line2D([0], [0], color=c_p2, lw=1.8, ls="-"),
    ]
    fig.legend(
        top_handles, ["Phase 1: No KL cap", r"Phase 2: KL stop ($\le 0.0078$)"],
        loc="upper center", ncol=2, frameon=False,
        bbox_to_anchor=(0.5, 1.01), fontsize=8.5
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = FIG_DIR / "fig4_kl_stopping.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p3 = plot_fig3()
    p4 = plot_fig4()
    print(f"Saved {p3} ({p3.stat().st_size} bytes)")
    print(f"Saved {p4} ({p4.stat().st_size} bytes)")
