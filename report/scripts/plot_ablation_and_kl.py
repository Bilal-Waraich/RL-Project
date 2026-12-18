#!/usr/bin/env python3
"""Generate Figure 3 (3x3 ablation grid + mechanism) and Figure 4 (KL early stopping).

Outputs:
  report/figures/ablation_mechanism.pdf
  report/figures/kl_stopping.pdf

Run from the repository root with:
  MPLCONFIGDIR=/tmp/matplotlib on-policy/.venv/bin/python report/scripts/plot_ablation_and_kl.py
"""
import argparse
import io
import json
import os
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

import fig_style as fs

fs.apply()

REPORT_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = REPORT_DIR.parent
DATA_DIR = REPORT_DIR / "data"
REPRO_DIR = REPO_DIR / "reproduction_runs"
SPREAD_KL_DIR = REPO_DIR / "on-policy/onpolicy/scripts/results/spread_kl"
SPREAD_KL_TANH_DIR = REPO_DIR / "on-policy/onpolicy/scripts/results/spread_kl_tanh"
FIG_DIR = REPORT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

INK = "#1a1a1a"
MUTED = "#555555"
GRID_COLOR = fs.GRID

# 3x3 grid mapping: (epochs, minibatches) -> config name
GRID_CFG = {
    (5, 1): "A",
    (5, 2): "5x2",
    (5, 4): "5x4",
    (10, 1): "B",
    (10, 2): "D",
    (10, 4): "E",
    (15, 1): "C",
    (15, 2): "15x2",
    (15, 4): "15x4",
}

CFG_ORDER = ["A", "5x2", "B", "C", "5x4", "D", "15x2", "E", "15x4"]
CFG_LABEL = {
    "A": r"$5\times 1$",
    "5x2": r"$5\times 2$",
    "5x4": r"$5\times 4$",
    "B": r"$10\times 1$",
    "D": r"$10\times 2$",
    "E": r"$10\times 4$",
    "C": r"$15\times 1$",
    "15x2": r"$15\times 2$",
    "15x4": r"$15\times 4$",
}
CFG_COLOR = {c: fs.cfg_color(c) for c in CFG_ORDER}


def load_data_csv(rel_path: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / rel_path, dtype={"config": str})


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def plot_fig3() -> Path:
    cells = load_data_csv("cross_env/cells.csv")
    per_seed = load_data_csv("cross_env/coop_per_seed.csv")

    fig = plt.figure(figsize=(fs.TEXT_W, 4.5))
    fig.subplots_adjust(left=0.075, right=0.995, top=0.95, bottom=0.12)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.0], hspace=0.42)
    gs_top = outer[0].subgridspec(1, 3, wspace=0.08)
    gs_bot = outer[1].subgridspec(1, 2, wspace=0.08)

    envs = [
        ("spread", r"Spread (20M steps, thr.\ $-120$)", 1),
        ("reference", r"Reference (3M steps, thr.\ $-11$)", 2),
        ("comm", r"Comm, ReLU (2M steps, thr.\ $-14$)", 2),
    ]
    epochs_list = [5, 10, 15]
    mb_list = [1, 2, 4]

    cmap = plt.get_cmap("YlGnBu")

    for idx, (env, title, dec) in enumerate(envs):
        ax = fig.add_subplot(gs_top[0, idx])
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
                    ax.text(c, r, "not run", ha="center", va="center", fontsize=fs.TINY_PT, color="#777777")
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
                    spd_str = f"{steps / 1e6:.1f}M"
                    if never > 0:
                        spd_str += f" ({10 - never}/10)"

                cfg_tag = CFG_LABEL[cfg]
                ax.text(c, r - 0.28, cfg_tag, ha="center", va="center", fontsize=5.2, color=sub_color)
                ax.text(
                    c, r + 0.02,
                    f"${val:.{dec}f}{{\\pm}}{sd:.{dec}f}$",
                    ha="center", va="center", fontsize=fs.TINY_PT, color=txt_color
                )
                ax.text(c, r + 0.29, spd_str, ha="center", va="center", fontsize=5.2, color=sub_color)

        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(2.5, -0.5)
        ax.set_xticks(range(3))
        ax.set_xticklabels([str(m) for m in mb_list])
        ax.set_yticks(range(3))
        ax.set_yticklabels([str(e) for e in epochs_list] if idx == 0 else [])
        ax.set_xlabel("Mini-batches per epoch")
        if idx == 0:
            ax.set_ylabel("PPO epochs")
        ax.set_title(title, color=INK)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)

    # Panel (d): |ratio - 1| vs final return on Spread
    sp = per_seed[per_seed["env"] == "spread"].copy()
    ax_mov = fig.add_subplot(gs_bot[0, 0])
    ax_ent = fig.add_subplot(gs_bot[0, 1], sharey=ax_mov)

    for cfg in CFG_ORDER:
        g = sp[sp["config"] == cfg]
        ax_mov.scatter(
            g["movement"] * 1e3, g["score"],
            s=12, color=CFG_COLOR[cfg], edgecolor="white", linewidth=0.4,
            label=CFG_LABEL[cfg], zorder=3, alpha=0.92
        )
        ax_ent.scatter(
            g["entropy_final"], g["score"],
            s=12, color=CFG_COLOR[cfg], edgecolor="white", linewidth=0.4,
            label=CFG_LABEL[cfg], zorder=3, alpha=0.92
        )

    rho_mov = spearman_rho(sp["movement"].to_numpy(), sp["score"].to_numpy())
    rho_ent = spearman_rho(sp["entropy_final"].to_numpy(), sp["score"].to_numpy())

    ax_mov.set_xscale("log")
    ax_mov.set_xlabel(r"Policy movement, mean $|\mathrm{ratio} - 1| \times 10^3$ (log scale)")
    ax_mov.set_ylabel("Final return (Spread)")
    ax_mov.set_title(f"Policy movement vs.\\ return (Spearman $\\rho = {rho_mov:+.2f}$)", color=INK)
    ax_mov.grid(True, which="major", color=GRID_COLOR, lw=0.7)
    ax_mov.set_axisbelow(True)

    ax_ent.set_xlabel(r"Final policy entropy (last 10\% mean)")
    plt.setp(ax_ent.get_yticklabels(), visible=False)
    ax_ent.set_title(f"Policy entropy vs.\\ return (Spearman $\\rho = {rho_ent:+.2f}$)", color=INK)
    ax_ent.grid(True, color=GRID_COLOR, lw=0.7)
    ax_ent.set_axisbelow(True)

    # Annotate 15x4 entropy collapse cluster
    g15x4 = sp[sp["config"] == "15x4"]
    ax_ent.annotate(
        r"$15\times 4$ collapse" + "\n(entropy 0.15)",
        xy=(g15x4["entropy_final"].mean(), g15x4["score"].mean()),
        xytext=(0.20, -130.5),
        fontsize=fs.TINY_PT, color=CFG_COLOR["15x4"],
        arrowprops=dict(arrowstyle="->", color=CFG_COLOR["15x4"], lw=0.7),
    )

    handles, labels = ax_mov.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center", ncol=9, frameon=False,
        bbox_to_anchor=(0.5, -0.04), handletextpad=0.2, columnspacing=0.8
    )

    out_path = FIG_DIR / "ablation_mechanism.pdf"
    fs.save(fig, out_path)
    plt.close(fig)
    return out_path


def _load_repro_spread_tanh(repro_cfg: str, n_seeds: int = 10):
    """Load uncapped Tanh Spread reproduction curves and final returns from reproduction_runs/spread/tanh/."""
    curves = []
    finals = []
    steps = None
    # summary.json logs every 16,000 env steps -> window=12 equals 192k env steps (matches 60*3200 in kl_curve).
    smooth_win = 12
    for seed in range(1, n_seeds + 1):
        run_dir = REPRO_DIR / "spread" / "tanh" / f"spread_{repro_cfg}_seed{seed}"
        summary = json.loads((run_dir / "summary.json").read_text())
        key = sorted(k for k in summary if k.endswith("average_episode_rewards"))[0]
        pts = summary[key]
        cur_steps = np.array([p[1] for p in pts], dtype=float) / 1e6
        cur_vals = np.array([p[2] for p in pts], dtype=float)
        if steps is None:
            steps = cur_steps
        sm = pd.Series(cur_vals).rolling(smooth_win, min_periods=1).mean().to_numpy()
        curves.append(sm)
        done = json.loads((run_dir / "DONE.json").read_text())
        finals.append(float(done["final_return"]))
    return steps, np.vstack(curves), np.asarray(finals, dtype=float)


def plot_fig4(kl_mode: str = "auto") -> Path:
    if kl_mode == "auto":
        kl_mode = "tanh" if (SPREAD_KL_TANH_DIR / "summary.csv").exists() else "relu"

    kl_dir = SPREAD_KL_TANH_DIR if kl_mode == "tanh" else SPREAD_KL_DIR
    summary = pd.read_csv(kl_dir / "summary.csv")

    # (cfg, ep, mb, title)
    configs = [
        ("5x1", 5, 1, r"$5\times 1$"),
        ("5x2", 5, 2, r"$5\times 2$"),
        ("15x1", 15, 1, r"$15\times 1$"),
        ("15x2", 15, 2, r"$15\times 2$"),
    ]
    present = set(summary["config"].unique())
    has_2x3 = kl_mode == "tanh" and ("15x4" in present or "10x4" in present)
    if has_2x3:
        configs = [
            ("5x1", 5, 1, r"$5\times 1$"),
            ("5x2", 5, 2, r"$5\times 2$"),
            ("15x1", 15, 1, r"$15\times 1$"),
            ("10x4", 10, 4, r"$10\times 4$"),
            ("15x2", 15, 2, r"$15\times 2$"),
            ("15x4", 15, 4, r"$15\times 4$"),
        ]
        configs = [c for c in configs if c[0] in present]

    # Four configurations go in one row so the figure stays short on the page.
    nrows, ncols = (2, 3) if has_2x3 else (1, 4)
    figsize = (fs.TEXT_W, 3.9) if has_2x3 else (fs.TEXT_W, 2.1)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True)
    axes = axes.ravel()
    if has_2x3 and len(configs) < 6:
        for extra_ax in axes[len(configs):]:
            extra_ax.axis("off")

    c_p1, c_p2 = fs.PAIR  # uncapped baseline, KL early stop
    smooth_win = 60    # 60 * 3200 = 192k env steps rolling mean

    for ax, (cfg, ep, mb, title) in zip(axes, configs):
        s2 = summary[(summary["config"] == cfg) & (summary["phase"] == "phase2_klstop00078")]

        # Uncapped baseline
        if kl_mode == "tanh":
            steps_u, arr_u, finals_u = _load_repro_spread_tanh(cfg, n_seeds=10)
            mean_u = arr_u.mean(axis=0)
            std_u = arr_u.std(axis=0, ddof=1)
            u_label = (
                f"No cap: {finals_u.mean():.1f} $\\pm$ {finals_u.std(ddof=1):.1f} "
                f"({ep * mb} upd)"
            )
            ax.plot(steps_u, mean_u, color=c_p1, lw=fs.LW, ls="-", label=u_label, zorder=3)
            ax.fill_between(steps_u, mean_u - std_u, mean_u + std_u, color=c_p1, alpha=fs.BAND_ALPHA, lw=0, zorder=2)
        else:
            s1 = summary[(summary["config"] == cfg) & (summary["phase"] == "phase1_kllog")]
            u_label = (
                f"No cap: {s1['final_return'].mean():.1f} $\\pm$ {s1['final_return'].std(ddof=1):.1f} "
                f"({s1['eff_updates_per_iter'].mean():.1f} upd)"
            )
            curves = []
            steps_u = None
            for seed in (1, 2, 3):
                p = kl_dir / f"spr_{cfg}_ep{ep}_mb{mb}_seed{seed}_kllog.csv"
                df = pd.read_csv(p)
                if steps_u is None:
                    steps_u = df["total_num_steps"].to_numpy() / 1e6
                curves.append(df["average_episode_rewards"].rolling(smooth_win, min_periods=1).mean().to_numpy())
            arr_u = np.vstack(curves)
            mean_u = arr_u.mean(axis=0)
            std_u = arr_u.std(axis=0, ddof=1)
            ax.plot(steps_u, mean_u, color=c_p1, lw=fs.LW, ls="-", label=u_label, zorder=3)
            ax.fill_between(steps_u, mean_u - std_u, mean_u + std_u, color=c_p1, alpha=fs.BAND_ALPHA, lw=0, zorder=2)

        # KL early-stopped curve
        kl_seeds = sorted(int(s) for s in s2["seed"].unique())
        curves_k = []
        steps_k = None
        for seed in kl_seeds:
            p = kl_dir / f"spr_{cfg}_ep{ep}_mb{mb}_seed{seed}_klstop00078.csv"
            df = pd.read_csv(p)
            if steps_k is None:
                steps_k = df["total_num_steps"].to_numpy() / 1e6
            curves_k.append(df["average_episode_rewards"].rolling(smooth_win, min_periods=1).mean().to_numpy())
        arr_k = np.vstack(curves_k)
        mean_k = arr_k.mean(axis=0)
        std_k = arr_k.std(axis=0, ddof=1) if len(kl_seeds) > 1 else np.zeros_like(mean_k)
        k_sd = s2["final_return"].std(ddof=1) if len(s2) > 1 else 0.0
        k_prefix = "KL cap"
        k_label = (
            f"{k_prefix}: {s2['final_return'].mean():.1f} $\\pm$ {k_sd:.1f} "
            f"({s2['eff_updates_per_iter'].mean():.1f} upd)"
        )
        ax.plot(steps_k, mean_k, color=c_p2, lw=fs.LW, ls="-", label=k_label, zorder=3)
        ax.fill_between(steps_k, mean_k - std_k, mean_k + std_k, color=c_p2, alpha=fs.BAND_ALPHA, lw=0, zorder=2)

        ax.legend(
            loc="lower right", fontsize=fs.TINY_PT if has_2x3 else 5.6,
            handlelength=1.4 if has_2x3 else 0.9, handletextpad=0.3,
            borderpad=0.25, labelspacing=0.2,
        )

        ax.set_title(title, color=INK)
        ax.set_xlim(0, 20.0)
        ax.set_ylim(-158, -108)

    if has_2x3:
        for i in range(3, 6):
            if i < len(configs):
                axes[i].set_xlabel(fs.STEPS_LABEL)
            elif i - 3 < len(configs):
                axes[i - 3].set_xlabel(fs.STEPS_LABEL)
        axes[0].set_ylabel(fs.RETURN_LABEL)
        axes[3].set_ylabel(fs.RETURN_LABEL)
    else:
        for ax in axes:
            ax.set_xlabel(fs.STEPS_LABEL)
            ax.set_xticks([0, 5, 10, 15, 20])
        axes[0].set_ylabel(fs.RETURN_LABEL)

    from matplotlib.lines import Line2D
    top_handles = [
        Line2D([0], [0], color=c_p1, lw=fs.LW, ls="-"),
        Line2D([0], [0], color=c_p2, lw=fs.LW, ls="-"),
    ]
    top_labels = (
        ["Uncapped reproduction (10 seeds)", r"KL stop (threshold $0.0078$, 3 seeds)"]
        if kl_mode == "tanh"
        else ["Phase 1: No KL cap", r"Phase 2: KL stop (threshold $0.0078$)"]
    )
    fig.legend(
        top_handles, top_labels,
        loc="upper center", ncol=2, frameon=False,
        bbox_to_anchor=(0.5, 1.0 if has_2x3 else 1.07),
    )
    if has_2x3:
        fig.tight_layout(rect=[0, 0, 1, 0.96])
    else:
        fig.tight_layout(rect=[0, 0, 1, 0.97], w_pad=0.6)

    out_path = FIG_DIR / "kl_stopping.pdf"
    fs.save(fig, out_path)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kl-mode", choices=["auto", "tanh", "relu"], default="auto")
    args = ap.parse_args()
    p3 = plot_fig3()
    p4 = plot_fig4(kl_mode=args.kl_mode)
    print(f"Saved {p3} ({p3.stat().st_size} bytes)")
    print(f"Saved {p4} ({p4.stat().st_size} bytes) [kl_mode={args.kl_mode}]")
