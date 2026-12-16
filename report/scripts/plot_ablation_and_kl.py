#!/usr/bin/env python3
"""Generate the PPO epochs x mini-batches figures and the KL early-stopping figure.

Outputs (report/figures/):
  ablation_mechanism.pdf   main text, full text width, one row:
      (a) Spread 3x3 grid of PPO epochs x mini-batches: final return (mean +- SD over 10 seeds)
          and median environment steps until the return stays above -120;
      (b) policy movement |rbar - 1| x 1e3 (log axis) against final return, one point per run;
      (c) final policy entropy against final return, one point per run.
      In (b) and (c) the marker color gives the PPO epochs and the marker shape the mini-batches
      (key in panel b); the Spearman correlations are computed from the 90 Spread runs.
  ablation_grid_all.pdf    appendix: the 3x3 grids of Spread, Reference and Comm (ReLU).
  kl_stopping.pdf          appendix: KL early stopping on Spread (ReLU, 3 seeds per curve).

Grid cells (computed by on-policy/onpolicy/scripts/train_mpe_scripts/analyse_cross_env.py and
exported to report/data/cross_env/):
  final return   mean of the last 10% of the logged training returns (average_episode_rewards);
                 the cell shows mean +- SD (ddof 1) over the 10 seeds
  steps          per seed, the first logged step after which the rolling mean over 5 logged points
                 stays above the threshold (Spread -120, Reference -11, Comm -14); the cell shows
                 the median over the 10 seeds with a seed that never stays above counted as
                 infinitely slow: "never" if that is the median, a dagger if 1 to 4 seeds never do
  shading        final return, scaled separately per task from its worst (light) to its best
                 (dark) cell
  movement       rbar = mean importance ratio pi_new / pi_old of one PPO update (over its samples,
                 epochs and mini-batches, as logged by r_mappo.py); movement = |rbar - 1| averaged
                 over the logged updates of a run (every 5th training iteration)
  final entropy  mean policy entropy over the last 10% of the logged updates

KL figure (on-policy/onpolicy/scripts/results/spread_kl/summary.csv and the raw learning curves
and per-update KL traces it lists): Phase 1 = no cap; Phase 2 = the update of an iteration stops
after the first mini-batch whose estimated KL to the rollout policy exceeds 0.0078. Curves: mean
over 3 seeds of the 60-iteration rolling mean of the training return, band +- 1 SD over seeds.
Legend numbers: final return mean +- SD over seeds, median per-mini-batch KL over all updates of
the 3 seeds, gradient updates per iteration (Phase 2: mean number actually run).

Run from the repository root (needs matplotlib, numpy, pandas and a LaTeX installation):
  MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python report/scripts/plot_ablation_and_kl.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

REPORT_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = REPORT_DIR.parent
DATA_DIR = REPORT_DIR / "data"
SPREAD_KL_DIR = REPO_DIR / "on-policy/onpolicy/scripts/results/spread_kl"
FIG_DIR = REPORT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

INK = "#191919"
MUTED = "#666666"
AXIS = "#333333"
GRID_COLOR = "#e7e7e7"
WHITE = "#ffffff"

# Figures are drawn at their printed size (TMLR text width 6.5 in), so these are the
# font sizes on the page.
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"\usepackage{lmodern}",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "axes.labelpad": 2.5,
    "axes.titlepad": 4.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID_COLOR,
    "grid.linewidth": 0.5,
    "grid.linestyle": "-",
    "axes.axisbelow": True,
    "legend.frameon": False,
    "savefig.dpi": 300,
})

# (PPO epochs, mini-batches) -> configuration name in the CSVs. The five settings of paper
# Fig. 6 kept the letters of the original sweep; the extra grid points are named "<E>x<M>".
CFG_NAME = {
    (5, 1): "A", (10, 1): "B", (15, 1): "C", (10, 2): "D", (10, 4): "E",
    (5, 2): "5x2", (5, 4): "5x4", (15, 2): "15x2", (15, 4): "15x4",
}
EPOCHS = [5, 10, 15]
MINIBATCHES = [1, 2, 4]
N_SEEDS = 10

TASKS = {  # env name in the CSVs -> title, training budget, threshold, decimals of the steps
    "spread": ("Spread", "20M", -120, 2),
    "reference": ("Reference", "3M", -11, 2),
    "comm": ("Comm, ReLU", "2M", -14, 2),
}

# Heatmap shading: the one-hue blue ramp (light = worst cell of a task, dark = best cell).
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
             "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
HEAT_CMAP = LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)

# Scatter markers: color = PPO epochs (ordinal orange ramp, light to dark), shape = mini-batches,
# so every configuration has its own color and shape combination.
EPOCH_COLOR = {5: "#fd905e", 10: "#d75a0f", 15: "#993e07"}
MB_MARKER = {1: "o", 2: "s", 4: "^"}
MB_SIZE = {1: 16.0, 2: 13.0, 4: 20.0}       # marker areas (pt^2) that look equally large

# KL figure: two series, the first two categorical slots.
C_PHASE1 = "#257de0"
C_PHASE2 = "#f47230"
KL_THRESHOLD = 0.0078


def cfg_label(ep: int, mb: int) -> str:
    return rf"${ep}\times {mb}$"


def apca_lc(text: str, background: str) -> float:
    """APCA 0.0.98G lightness contrast Lc of text on a background (sign: polarity)."""
    def lum(color):
        r, g, b = (c ** 2.4 for c in to_rgb(color))
        y = 0.2126729 * r + 0.7151522 * g + 0.072175 * b
        return y if y >= 0.022 else y + (0.022 - y) ** 1.414
    t, b = lum(text), lum(background)
    if abs(b - t) < 0.0005:
        return 0.0
    c = 1.14 * (b ** 0.56 - t ** 0.57 if b > t else b ** 0.65 - t ** 0.62)
    return 0.0 if abs(c) < 0.1 else (c - np.sign(c) * 0.027) * 100


def label_color(background: str) -> str:
    """White or near-black label inside a filled cell, whichever has the larger APCA contrast."""
    return WHITE if abs(apca_lc(WHITE, background)) >= abs(apca_lc(INK, background)) else INK


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman's rank correlation (average ranks for ties)."""
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


# ----------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------

def load_per_seed() -> pd.DataFrame:
    ps = pd.read_csv(DATA_DIR / "cross_env/coop_per_seed.csv", dtype={"config": str})
    ps = ps[ps["env"].isin(list(TASKS))].copy()
    inv = {v: k for k, v in CFG_NAME.items()}
    ps["epochs"] = [inv[c][0] for c in ps["config"]]
    ps["minibatches"] = [inv[c][1] for c in ps["config"]]
    return ps


def grid_stats(ps: pd.DataFrame) -> pd.DataFrame:
    """One row per task and grid cell: n, mean, SD (ddof 1), median steps (never = inf)."""
    cells = pd.read_csv(DATA_DIR / "cross_env/cells.csv", dtype={"config": str}).set_index(["env", "config"])
    rows = []
    for env in TASKS:
        for (ep, mb), cfg in CFG_NAME.items():
            g = ps[(ps["env"] == env) & (ps["config"] == cfg)]
            assert len(g) == N_SEEDS, (env, cfg, len(g))
            steps = g["steps_to_thr"].fillna(np.inf).to_numpy()
            row = {"env": env, "config": cfg, "epochs": ep, "minibatches": mb, "n": len(g),
                   "mean": g["score"].mean(), "sd": g["score"].std(ddof=1),
                   "median_steps": float(np.median(steps)), "n_stay": int(np.isfinite(steps).sum())}
            ref = cells.loc[(env, cfg)]          # cross-check with the exported cell summary
            assert int(ref["n"]) == row["n"]
            assert np.isclose(ref["mean"], row["mean"]) and np.isclose(ref["sd"], row["sd"])
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------------------------

def set_header(ax, title: str, subtitle: str = "") -> None:
    """Panel title with an optional smaller subtitle in the secondary ink below it."""
    if subtitle:
        ax.set_title(title, color=INK, pad=12.5)
        ax.text(0.5, 1.022, subtitle, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=7.2, color=MUTED)
    else:
        ax.set_title(title, color=INK)


def draw_grid(ax, st: pd.DataFrame, env: str, title: str, subtitle: str = "", fs_mean: float = 8.0,
              fs_small: float = 7.0, show_ylabel: bool = True) -> None:
    """Annotated 3x3 heatmap of one task; shading scaled from the task's worst to its best cell."""
    _, _, _, dec_steps = TASKS[env]
    sub = st[st["env"] == env]
    lo, hi = sub["mean"].min(), sub["mean"].max()
    for _, r in sub.iterrows():
        row, col = EPOCHS.index(r["epochs"]), MINIBATCHES.index(r["minibatches"])
        t = (r["mean"] - lo) / (hi - lo)                    # 0 = worst cell, 1 = best cell
        face = HEAT_CMAP(t)
        txt = label_color(matplotlib.colors.to_hex(face))
        ax.add_patch(mpatches.Rectangle((col - 0.5, row - 0.5), 1, 1, facecolor=face,
                                        edgecolor=WHITE, lw=1.6))
        if np.isinf(r["median_steps"]):
            steps = "never"
        else:
            steps = rf"${r['median_steps'] / 1e6:.{dec_steps}f}$M"
            if r["n_stay"] < r["n"]:      # some seeds never stay above: marked, explained in the caption
                steps += r"$^\dagger$"
        ax.text(col, row - 0.25, rf"$\mathbf{{{r['mean']:.2f}}}$", ha="center", va="center",
                fontsize=fs_mean, color=txt)
        ax.text(col, row + 0.03, rf"$\pm\,{r['sd']:.2f}$", ha="center", va="center",
                fontsize=fs_small, color=txt)
        ax.text(col, row + 0.30, steps, ha="center", va="center", fontsize=fs_small, color=txt)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(2.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(3))
    ax.set_xticklabels([str(m) for m in MINIBATCHES])
    ax.set_yticks(range(3))
    ax.set_yticklabels([str(e) for e in EPOCHS])
    ax.set_xlabel("Mini-batches")
    if show_ylabel:
        ax.set_ylabel("PPO epochs")
    set_header(ax, title, subtitle)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    ax.grid(False)


def scatter_configs(ax, sp: pd.DataFrame, xcol: str, xscale: float = 1.0) -> None:
    """One point per run; color = PPO epochs, shape = mini-batches."""
    for (ep, mb), cfg in CFG_NAME.items():
        g = sp[sp["config"] == cfg]
        ax.scatter(g[xcol] * xscale, g["score"], s=MB_SIZE[mb], marker=MB_MARKER[mb],
                   color=EPOCH_COLOR[ep], edgecolor=WHITE, linewidth=0.35, alpha=0.95,
                   zorder=3)


def draw_key(ax, rect) -> None:
    """3x3 key in the layout of the heatmap: rows = PPO epochs, columns = mini-batches."""
    k = ax.inset_axes(rect)
    for r, ep in enumerate(EPOCHS):
        for c, mb in enumerate(MINIBATCHES):
            k.scatter(c, r, s=MB_SIZE[mb] * 1.25, marker=MB_MARKER[mb], color=EPOCH_COLOR[ep],
                      edgecolor=WHITE, linewidth=0.35, zorder=3)
    fs = 6.8
    for c, mb in enumerate(MINIBATCHES):
        k.text(c, -0.72, str(mb), ha="center", va="center", fontsize=fs, color=MUTED)
    for r, ep in enumerate(EPOCHS):
        k.text(-0.5, r, str(ep), ha="right", va="center", fontsize=fs, color=MUTED)
    k.text(1.0, -1.42, "mini-batches", ha="center", va="center", fontsize=fs, color=MUTED)
    k.text(-1.55, 1.0, "epochs", ha="center", va="center", rotation=90, fontsize=fs, color=MUTED)
    k.set_xlim(-1.85, 3.0)
    k.set_ylim(2.45, -1.75)
    k.axis("off")
    # framed like a legend, so that the key markers cannot be read as data points
    k.add_patch(mpatches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.05",
                                        transform=k.transAxes, facecolor=WHITE, edgecolor="#c8c8c8",
                                        lw=0.5, zorder=0, clip_on=False))


def return_axis(ax) -> None:
    ax.set_ylim(-138, -110)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(5))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _p: f"${v:.0f}$"))
    ax.grid(True, which="major")


# ----------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------

def plot_mechanism(st: pd.DataFrame, ps: pd.DataFrame) -> Path:
    """Main-text figure: Spread grid, movement and entropy against final return (one row)."""
    sp = ps[ps["env"] == "spread"]
    assert len(sp) == 9 * N_SEEDS
    fig_w, fig_h = 6.5, 2.55
    fig = plt.figure(figsize=(fig_w, fig_h))

    def add_axes(left, bottom, width, height, **kw):
        return fig.add_axes([left / fig_w, bottom / fig_h, width / fig_w, height / fig_h], **kw)

    ax_grid = add_axes(0.40, 0.36, 1.78, 1.78)
    ax_mov = add_axes(2.88, 0.36, 1.66, 1.78)
    ax_ent = add_axes(4.70, 0.36, 1.66, 1.78, sharey=ax_mov)

    draw_grid(ax_grid, st, "spread", r"(a) Spread: epochs $\times$ mini-batches",
              subtitle=r"return $\pm$ SD; steps to stay above $-120$")

    rho_mov = spearman_rho(sp["movement"].to_numpy(), sp["score"].to_numpy())
    rho_ent = spearman_rho(sp["entropy_final"].to_numpy(), sp["score"].to_numpy())

    scatter_configs(ax_mov, sp, "movement", xscale=1e3)
    ax_mov.set_xscale("log")
    ax_mov.set_xlim(0.42, 45)
    ax_mov.xaxis.set_major_locator(ticker.FixedLocator([0.5, 1, 2, 5, 10, 20]))
    ax_mov.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _p: f"${v:g}$"))
    ax_mov.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax_mov.set_xlabel(r"Policy movement $|\bar r - 1|\times 10^3$")
    ax_mov.set_ylabel("Final return")
    set_header(ax_mov, "(b) Policy movement", rf"one point per run (${len(sp)}$ runs)")
    return_axis(ax_mov)
    ax_mov.text(0.97, 0.97, rf"Spearman $\rho = {rho_mov:+.2f}$", transform=ax_mov.transAxes,
                ha="right", va="top", fontsize=7.2, color=INK)
    draw_key(ax_mov, [0.035, 0.04, 0.47, 0.52])

    scatter_configs(ax_ent, sp, "entropy_final")
    ax_ent.set_xlim(0.08, 0.46)
    ax_ent.xaxis.set_major_locator(ticker.MultipleLocator(0.1))
    ax_ent.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _p: f"${v:.1f}$"))
    ax_ent.set_xlabel("Final policy entropy")
    set_header(ax_ent, "(c) Final entropy", rf"one point per run (${len(sp)}$ runs)")
    plt.setp(ax_ent.get_yticklabels(), visible=False)
    return_axis(ax_ent)
    ax_ent.text(0.03, 0.97, rf"Spearman $\rho = {rho_ent:+.2f}$", transform=ax_ent.transAxes,
                ha="left", va="top", fontsize=7.2, color=INK)

    # Direct label for the one outlying configuration.
    g = sp[sp["config"] == "15x4"]
    ax_ent.annotate(cfg_label(15, 4), xy=(g["entropy_final"].max() + 0.012, g["score"].mean()),
                    ha="left", va="center", fontsize=7.2, color=INK)
    ax_mov.annotate(cfg_label(15, 4), xy=(g["movement"].min() * 1e3 / 1.1, g["score"].mean()),
                    ha="right", va="center", fontsize=7.2, color=INK)

    out_path = FIG_DIR / "ablation_mechanism.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"(b) Spread Spearman rho(movement, final return) = {rho_mov:+.3f} over {len(sp)} runs")
    print(f"(c) Spread Spearman rho(final entropy, final return) = {rho_ent:+.3f} over {len(sp)} runs")
    return out_path


def plot_grid_all(st: pd.DataFrame) -> Path:
    """Appendix figure: the 3x3 grids of Spread, Reference and Comm (ReLU)."""
    fig_w, fig_h = 6.5, 2.42
    fig = plt.figure(figsize=(fig_w, fig_h))
    size, bottom = 1.74, 0.36
    lefts = [0.40, 2.52, 4.64]
    for i, (env, (name, budget, thr, _)) in enumerate(TASKS.items()):
        ax = fig.add_axes([lefts[i] / fig_w, bottom / fig_h, size / fig_w, size / fig_h])
        draw_grid(ax, st, env, rf"({'abc'[i]}) {name}, {budget} steps",
                  subtitle=rf"steps to stay above ${thr}$", show_ylabel=(i == 0))
    out_path = FIG_DIR / "ablation_grid_all.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out_path


def kl_stats(summary: pd.DataFrame, cfg: str, phase: str) -> dict:
    """3-seed values of one KL configuration and phase: final return mean +- SD (ddof 1) over
    seeds, median of the per-update KL over all updates of the 3 seeds, mean effective updates."""
    s = summary[(summary["config"] == cfg) & (summary["phase"] == phase)]
    assert len(s) == 3, (cfg, phase, len(s))
    kl = np.concatenate([pd.read_csv(SPREAD_KL_DIR / f)["approx_kl"].to_numpy() for f in s["raw_kl_trace"]])
    return {"mean": s["final_return"].mean(), "sd": s["final_return"].std(ddof=1),
            "kl_median": float(np.median(kl)), "eff_updates": s["eff_updates_per_iter"].mean(),
            "curves": list(s["raw_learning_curve"])}


def plot_kl() -> Path:
    """Appendix figure: KL early stopping on Spread (ReLU, 3 seeds per curve)."""
    summary = pd.read_csv(SPREAD_KL_DIR / "summary.csv")
    configs = [("A", 5, 1), ("5x2", 5, 2), ("C", 15, 1), ("15x2", 15, 2)]
    phases = [("phase1_kllog", C_PHASE1, "no KL cap"), ("phase2_klstop00078", C_PHASE2, "KL stop")]
    smooth_win = 60    # rolling mean over 60 logged iterations = 192k environment steps

    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.25), sharex=True, sharey=True)
    for ax, (cfg, ep, mb) in zip(axes.ravel(), configs):
        for phase, color, name in phases:
            k = kl_stats(summary, cfg, phase)
            curves, steps = [], None
            for f in k["curves"]:
                df = pd.read_csv(SPREAD_KL_DIR / f)
                if steps is None:
                    steps = df["total_num_steps"].to_numpy() / 1e6
                assert np.array_equal(df["total_num_steps"].to_numpy() / 1e6, steps)
                curves.append(df["average_episode_rewards"].rolling(smooth_win, min_periods=1).mean().to_numpy())
            arr = np.vstack(curves)
            mean, sd = arr.mean(axis=0), arr.std(axis=0, ddof=1)
            # every 4th point of the 60-point rolling mean (and the last one): the same curve on
            # paper, a smaller PDF
            keep = np.unique(np.r_[np.arange(0, len(steps), 4), len(steps) - 1])
            steps, mean, sd = steps[keep], mean[keep], sd[keep]
            upd = f"{ep * mb}" if phase.startswith("phase1") else f"{k['eff_updates']:.2f}"
            label = (rf"{name}: ${k['mean']:.2f} \pm {k['sd']:.2f}$" + "\n"
                     + rf"median KL ${k['kl_median']:.4f}$, ${upd}$ updates")
            ax.fill_between(steps, mean - sd, mean + sd, color=color, alpha=0.16, lw=0, zorder=2)
            ax.plot(steps, mean, color=color, lw=1.3, label=label, zorder=3)
            print(f"KL {cfg:5s} {phase:20s} final {k['mean']:.2f} +- {k['sd']:.2f}  "
                  f"median KL {k['kl_median']:.4f}  updates/iter {k['eff_updates']:.2f}")
        ax.legend(loc="lower right", fontsize=6.9, handlelength=1.4, handletextpad=0.5,
                  labelspacing=0.55, borderaxespad=0.3, frameon=True, framealpha=0.92,
                  edgecolor="none", facecolor=WHITE)
        ax.set_title(rf"{cfg_label(ep, mb)}: {ep * mb} updates per iteration", color=INK)
        ax.grid(True)
        ax.set_xlim(0, 20.0)
        ax.set_ylim(-172, -108)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(5))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _p: f"${v:g}$"))
        ax.yaxis.set_major_locator(ticker.MultipleLocator(10))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _p: f"${v:.0f}$"))
    for ax in axes[1]:
        ax.set_xlabel("Environment steps (M)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Training return")

    handles = [Line2D([0], [0], color=C_PHASE1, lw=1.6), Line2D([0], [0], color=C_PHASE2, lw=1.6)]
    fig.legend(handles, ["Phase 1: no KL cap",
                         rf"Phase 2: update stopped once a mini-batch KL exceeds ${KL_THRESHOLD}$"],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=7.8,
               handlelength=1.8, columnspacing=1.8, title=r"Spread, ReLU, 3 seeds per curve",
               title_fontsize=7.8)
    fig.tight_layout(rect=[0, 0, 1, 0.9], h_pad=1.0, w_pad=1.2)
    out_path = FIG_DIR / "kl_stopping.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    per_seed = load_per_seed()
    stats = grid_stats(per_seed)
    for env in TASKS:
        print(f"{env}:")
        for _, r in stats[stats["env"] == env].iterrows():
            print(f"  {r['epochs']:>2}x{r['minibatches']}  {r['mean']:.2f} +- {r['sd']:.2f}  "
                  f"median steps {r['median_steps'] / 1e6:.2f}M  stay above {r['n_stay']}/{r['n']}")
    for p in (plot_mechanism(stats, per_seed), plot_grid_all(stats), plot_kl()):
        print(f"Saved {p} ({p.stat().st_size} bytes)")
