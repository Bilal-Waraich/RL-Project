#!/usr/bin/env python3
"""Generate the simple_tag figures of the report from the results exported to report/data/.

figures/simple_tag.pdf (main text, full text width, two panels)
  (a) Additive model fitted to the 25 x 25 cross-play of the 2M-step self-play policies
      (5 settings x 5 seeds, --standard_mpe physics, 2,000 episodes per pairing, sampled actions):
      touches = mu + predator effect - prey strength.
      Large markers: mean +- SD (ddof 1) over the 5 seeds of a setting; small markers: the seeds.
  (b) IPPO predators trained against EPyMARL's frozen MADDPG prey. Snapshots saved every 500k
      steps, each evaluated over 100 episodes with sampled actions. Line: mean over seeds;
      band: +- 1 SD (ddof 1) over seeds. Horizontal lines: EPyMARL's IPPO result read as
      per-agent or as team-sum return, and random predators.

figures/simple_tag_selfplay.pdf (appendix)
  Self-play learning curves: training touches per episode over 2M steps, 5 seeds per setting,
  trailing mean over 15 updates (48k steps); band: +- 1 SD (ddof 1) over seeds; the shaded
  window marks the last 10% of updates used for the final values.

The result CSVs identify a setting by a one-letter code in their `config` column. The script
maps the codes to "epochs x mini-batches" names through the ppo_epoch and mini_batches columns
of the self-play log and uses only those names afterwards.

Usage: python plot_simple_tag.py [--out-dir DIR]   (default: report/figures)
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

REPORT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPORT_DIR, "data")
FIG_DIR = os.path.join(REPORT_DIR, "figures")

# Display order and styling of the five epochs x mini-batches settings. The colors are the
# ones plot_core_and_activation.py uses for the same settings (Okabe-Ito); the marker shapes
# are a second cue for grayscale print and color-vision deficiencies.
SETTINGS = ["5x1", "10x1", "15x1", "10x2", "10x4"]
LABELS = {s: r"$%s\times %s$" % tuple(s.split("x")) for s in SETTINGS}
COLORS = {
    "5x1": "#0072B2",
    "10x1": "#009E73",
    "15x1": "#D55E00",
    "10x2": "#CC79A7",
    "10x4": "#E69F00",
}
MARKERS = {"5x1": "o", "10x1": "s", "15x1": "^", "10x2": "D", "10x4": "v"}
MARKER_SCALE = {"o": 1.0, "s": 0.9, "^": 1.05, "D": 0.8, "v": 1.05}  # equalise visual size

INK = "#1a1a1a"
MUTED = "#4d4d4d"
REF_GRAY = "#555555"

# EPyMARL's IPPO without parameter sharing on MPE predator-prey (simple_tag), mean episode
# return over 5 seeds (Papoudakis et al., 2021). Every predator receives +10 for any
# predator-prey contact, so the return converts to team touches per episode in two ways:
# divided by 10 if the return is per agent, divided by 3 x 10 if it is the predators' sum.
EPYMARL_IPPO_NS_RETURN = 18.46
REWARD_PER_CONTACT = 10.0
N_PREDATORS = 3

SMOOTH_UPDATES = 15        # self-play curves: trailing mean over 15 updates = 48k steps
FINAL_FRACTION = 0.10      # self-play "final" value: mean over the last 10% of updates


def read_data_csv(rel_path: str) -> pd.DataFrame:
    """Read a CSV file from report/data/."""
    return pd.read_csv(os.path.join(DATA_DIR, rel_path))


def setup_style() -> None:
    """Fonts and line weights for figures printed at their natural size (text width 6.5 in)."""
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
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.6,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "axes.labelpad": 2.5,
        "axes.titlepad": 4.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e8e8e8",
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "lines.linewidth": 1.1,
        "legend.frameon": False,
        "legend.handlelength": 2.0,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.6,
        "savefig.dpi": 300,
    })


def millions_formatter(decimals: int) -> ticker.FuncFormatter:
    """Tick labels for an axis in millions of steps, e.g. 0, 5, 10 or 0.0, 0.5, 1.0."""
    return ticker.FuncFormatter(lambda v, _pos: f"{v:.{decimals}f}")


def setting_handles() -> list:
    """Legend handles: one per setting, with the color and marker used in every panel."""
    return [
        Line2D([], [], color=COLORS[s], lw=1.1, marker=MARKERS[s],
               markersize=4.2 * MARKER_SCALE[MARKERS[s]], markeredgewidth=0, label=LABELS[s])
        for s in SETTINGS
    ]


# ----------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------

def load_selfplay() -> tuple[pd.DataFrame, dict]:
    """Self-play training log (2M steps, 5 seeds per setting) and the code -> setting map."""
    df = read_data_csv("tagstd_sweep/tagstd_ippo_sweep_merged.csv")
    codes = df.groupby("config")[["ppo_epoch", "mini_batches"]].agg(["min", "max"])
    name_of = {}
    for code, row in codes.iterrows():
        assert row[("ppo_epoch", "min")] == row[("ppo_epoch", "max")]
        assert row[("mini_batches", "min")] == row[("mini_batches", "max")]
        name_of[code] = f"{int(row[('ppo_epoch', 'min')])}x{int(row[('mini_batches', 'min')])}"
    assert sorted(name_of.values()) == sorted(SETTINGS), name_of
    df["setting"] = df["config"].map(name_of)
    return df, name_of


def selfplay_curves(df_sp: pd.DataFrame) -> dict:
    """Per setting: smoothed seed-mean curve, its SD over seeds, and the final-10% values."""
    out = {}
    for s in SETTINGS:
        piv = (df_sp[df_sp["setting"] == s]
               .pivot(index="total_num_steps", columns="seed", values="touches_per_episode")
               .sort_index())
        assert not piv.isna().any().any()
        smooth = piv.rolling(window=SMOOTH_UPDATES, min_periods=1).mean()
        n_final = int(len(piv) * FINAL_FRACTION)          # 62 of 625 updates
        final = piv.iloc[-n_final:].mean(axis=0)           # one value per seed
        steps_per_update = int(np.diff(piv.index.values).min())
        out[s] = {
            "steps": piv.index.values / 1e6,
            "mean": smooth.mean(axis=1).values,
            "sd": smooth.std(axis=1, ddof=1).values,
            "n_seeds": piv.shape[1],
            "n_updates": len(piv),
            "n_final": n_final,
            "final_start": (piv.index.values[-n_final] - steps_per_update) / 1e6,
            "final_mean": float(final.mean()),
            "final_sd": float(final.std(ddof=1)),
        }
    return out


def crossplay_effects(name_of: dict) -> dict:
    """Additive model of the 25 x 25 cross-play: touches = mu + predator effect - prey strength.

    With every predator team paired with every prey, the least-squares fit is given by the
    row and column means: predator effect = row mean - mu, prey strength = mu - column mean.
    """
    df = read_data_csv("tagstd_sweep/crossplay/crossplay_stochastic.csv")
    learned = df[df["pred_cfg"].isin(name_of) & df["prey_cfg"].isin(name_of)]
    assert set(learned["episodes"]) == {2000} and learned["standard_mpe"].all()
    mat = learned.pivot_table(index=["pred_cfg", "pred_seed"], columns=["prey_cfg", "prey_seed"],
                              values="touches", aggfunc="first")
    assert mat.shape == (25, 25) and not mat.isna().any().any()
    mu = float(mat.values.mean())
    pred_eff = mat.mean(axis=1) - mu
    prey_str = mu - mat.mean(axis=0)
    fitted = mu + pred_eff.values[:, None] - prey_str.values[None, :]
    r2 = 1.0 - ((mat.values - fitted) ** 2).sum() / ((mat.values - mu) ** 2).sum()

    out = {"mu": mu, "r2": float(r2), "n_teams": mat.shape[0], "settings": {}}
    for code, s in name_of.items():
        px = pred_eff.xs(code, level="pred_cfg")
        py = prey_str.xs(code, level="prey_cfg")
        out["settings"][s] = {
            "seed_pred": px.values, "seed_prey": py.loc[px.index].values,
            "pred_mean": float(px.mean()), "pred_sd": float(px.std(ddof=1)),
            "prey_mean": float(py.mean()), "prey_sd": float(py.std(ddof=1)),
        }

    # Same numbers as the analysis output exported with the data.
    summary = read_data_csv("tagstd_sweep/crossplay/crossplay_stochastic_summary.csv")
    for _, row in summary.iterrows():
        st = out["settings"][name_of[row["config"]]]
        assert np.allclose([st["pred_mean"], st["pred_sd"], st["prey_mean"], st["prey_sd"]],
                           [row["predator_strength"], row["predator_strength_sd"],
                            row["prey_strength"], row["prey_strength_sd"]], atol=1e-9)
    return out


def fixed_prey_curves(name_of: dict) -> dict:
    """Snapshot evaluations of predators trained against EPyMARL's frozen MADDPG prey."""
    df = read_data_csv("tagfixprey_sweep/baseline/baseline_stochastic.csv")
    assert set(df["prey_cfg"]) == {"epymarl"} and df["standard_mpe"].all()
    snaps = df[df["pred_cfg"].isin(name_of) & (df["pred_step"] > 0)]
    episodes = set(snaps["episodes"])
    out = {"episodes": episodes, "settings": {}}
    for code, s in name_of.items():
        piv = (snaps[snaps["pred_cfg"] == code]
               .pivot(index="pred_step", columns="pred_seed", values="touches")
               .sort_index())
        assert not piv.isna().any().any()
        steps = piv.index.values / 1e6
        mean = piv.mean(axis=1).values
        within10 = piv[piv.index <= 10_000_000]
        avg10 = within10.mean(axis=0)  # per seed: mean over the evaluation points up to 10M
        out["settings"][s] = {
            "steps": steps, "mean": mean, "sd": piv.std(axis=1, ddof=1).values,
            "n_seeds": piv.shape[1], "max_steps": float(steps.max()),
            "avg10_mean": float(avg10.mean()), "avg10_sd": float(avg10.std(ddof=1)),
            "peak": float(mean.max()), "peak_at": float(steps[mean.argmax()]),
        }
    rand = df[df["pred_cfg"] == "random"]
    assert len(rand) == 1
    out["random"] = float(rand["touches"].iloc[0])
    out["random_episodes"] = int(rand["episodes"].iloc[0])
    return out


# ----------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------

def draw_crossplay(ax, cp: dict) -> None:
    ax.axhline(0.0, color="#9a9a9a", lw=0.6, zorder=1)
    ax.axvline(0.0, color="#9a9a9a", lw=0.6, zorder=1)
    # label offsets in points (dx, dy, ha, va), chosen to clear the error bars
    label_pos = {
        "5x1": (0, -14, "center", "top"),
        "10x1": (0, 8, "center", "bottom"),
        "15x1": (7, -3, "left", "top"),
        "10x2": (5, 18, "left", "bottom"),
        "10x4": (-8, 0, "right", "center"),
    }
    for s in SETTINGS:
        st = cp["settings"][s]
        m = MARKERS[s]
        ax.scatter(st["seed_pred"], st["seed_prey"], s=9 * MARKER_SCALE[m] ** 2, marker=m,
                   facecolor=COLORS[s], edgecolor="none", alpha=0.35, zorder=2)
        ax.errorbar(st["pred_mean"], st["prey_mean"], xerr=st["pred_sd"], yerr=st["prey_sd"],
                    fmt=m, markersize=5.4 * MARKER_SCALE[m], markerfacecolor=COLORS[s],
                    markeredgecolor="white", markeredgewidth=0.6, ecolor=COLORS[s],
                    elinewidth=0.9, capsize=1.8, capthick=0.9, zorder=4)
        dx, dy, ha, va = label_pos[s]
        ax.annotate(LABELS[s], (st["pred_mean"], st["prey_mean"]), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va=va, fontsize=7, color=INK, zorder=5)
    ax.text(0.03, 0.97, rf"$\mu = {cp['mu']:.2f}$ touches per episode" "\n" rf"$R^2 = {cp['r2']:.2f}$",
            transform=ax.transAxes, ha="left", va="top", fontsize=7, color=MUTED,
            linespacing=1.3)
    ax.set_xlabel(r"Predator effect (touches above $\mu$)")
    ax.set_ylabel("Prey strength (touches prevented)")
    ax.set_xlim(-0.80, 0.86)
    ax.set_ylim(-0.44, 0.40)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.4))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
    n = cp["n_teams"]
    ax.set_title(rf"(a) ${n}\times {n}$ cross-play of self-play policies", loc="left")


def draw_fixed_prey(ax, fp: dict) -> None:
    for s in SETTINGS:
        st = fp["settings"][s]
        ax.fill_between(st["steps"], st["mean"] - st["sd"], st["mean"] + st["sd"],
                        color=COLORS[s], alpha=0.13, lw=0, zorder=1)
    for s in SETTINGS:
        st = fp["settings"][s]
        m = MARKERS[s]
        ax.plot(st["steps"], st["mean"], color=COLORS[s], lw=1.0, marker=m,
                markersize=2.9 * MARKER_SCALE[m], markeredgewidth=0, zorder=3)

    per_agent = EPYMARL_IPPO_NS_RETURN / REWARD_PER_CONTACT
    team_sum = EPYMARL_IPPO_NS_RETURN / (REWARD_PER_CONTACT * N_PREDATORS)
    refs = [
        (per_agent, (0, (4.0, 2.0)), rf"EPyMARL IPPO, per agent ({per_agent:.2f})"),
        (team_sum, (0, (5.0, 1.6, 1.0, 1.6)), rf"EPyMARL IPPO, team sum ({team_sum:.2f})"),
        (fp["random"], (0, (1.0, 1.4)), rf"random predators ({fp['random']:.2f})"),
    ]
    x_max = 20.4
    for y, ls, text in refs:
        ax.axhline(y, color=REF_GRAY, lw=0.8, linestyle=ls, zorder=2)
        ax.text(x_max, y + 0.035, text, ha="right", va="bottom", fontsize=6.6, color=MUTED,
                zorder=5)

    ax.set_xlabel("Environment steps (millions)")
    ax.set_ylabel("Touches per episode")
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, 2.5)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(5))
    ax.xaxis.set_major_formatter(millions_formatter(0))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
    ax.set_title("(b) IPPO predators vs.\\ frozen EPyMARL MADDPG prey", loc="left")


def plot_main(cp: dict, fp: dict, out_dir: str) -> str:
    """Main-text figure: (a) cross-play additive model, (b) predators vs. frozen prey."""
    fig = plt.figure(figsize=(6.5, 2.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.42], left=0.075, right=0.995,
                          bottom=0.145, top=0.835, wspace=0.2)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    draw_crossplay(ax_a, cp)
    draw_fixed_prey(ax_b, fp)
    fig.legend(handles=setting_handles(), loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncol=len(SETTINGS), borderaxespad=0.2)
    out_path = os.path.join(out_dir, "simple_tag.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_selfplay(sp: dict, out_dir: str) -> str:
    """Appendix figure: self-play learning curves."""
    fig, ax = plt.subplots(figsize=(5.2, 2.45))
    fig.subplots_adjust(left=0.095, right=0.975, bottom=0.17, top=0.86)
    final_start = min(st["final_start"] for st in sp.values())
    ax.axvspan(final_start, 2.0, color="#000000", alpha=0.06, lw=0, zorder=0)
    ax.text((final_start + 2.0) / 2, 1.72, r"last 10\%", ha="center", va="top", fontsize=6.8,
            color=MUTED)
    for s in SETTINGS:
        st = sp[s]
        ax.fill_between(st["steps"], st["mean"] - st["sd"], st["mean"] + st["sd"],
                        color=COLORS[s], alpha=0.14, lw=0, zorder=1)
    steps = sp[SETTINGS[0]]["steps"]
    every = max(1, round(0.25 / (steps[1] - steps[0])))  # a marker every 0.25M steps
    for s in SETTINGS:
        st = sp[s]
        m = MARKERS[s]
        ax.plot(st["steps"], st["mean"], color=COLORS[s], lw=1.0, marker=m,
                markersize=3.2 * MARKER_SCALE[m], markeredgewidth=0, zorder=3,
                markevery=slice(every - 1, None, every))
    ax.set_xlabel("Environment steps (millions)")
    ax.set_ylabel("Touches per episode (training)")
    ax.set_xlim(0, 2.0)
    ax.set_ylim(0, 1.75)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(millions_formatter(1))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
    fig.legend(handles=setting_handles(), loc="upper center", bbox_to_anchor=(0.53, 1.0),
               ncol=len(SETTINGS), borderaxespad=0.2)
    out_path = os.path.join(out_dir, "simple_tag_selfplay.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", default=FIG_DIR, help="output directory (default: report/figures)")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    setup_style()

    df_sp, name_of = load_selfplay()
    sp = selfplay_curves(df_sp)
    cp = crossplay_effects(name_of)
    fp = fixed_prey_curves(name_of)

    main_path = plot_main(cp, fp, args.out_dir)
    sp_path = plot_selfplay(sp, args.out_dir)

    print("Generated", main_path)
    print(f"  (a) cross-play: {cp['n_teams']}x{cp['n_teams']} teams, mu = {cp['mu']:.4f}, "
          f"R^2 = {cp['r2']:.3f}")
    for s in SETTINGS:
        st = cp["settings"][s]
        print(f"      {s:>5}: predator effect {st['pred_mean']:+.3f} +- {st['pred_sd']:.3f}, "
              f"prey strength {st['prey_mean']:+.3f} +- {st['prey_sd']:.3f}")
    print(f"  (b) fixed prey: evaluation episodes per point {sorted(fp['episodes'])}, "
          f"random predators {fp['random']:.3f} ({fp['random_episodes']} episodes), "
          f"EPyMARL per agent {EPYMARL_IPPO_NS_RETURN / REWARD_PER_CONTACT:.3f}, "
          f"team sum {EPYMARL_IPPO_NS_RETURN / (REWARD_PER_CONTACT * N_PREDATORS):.3f}")
    for s in SETTINGS:
        st = fp["settings"][s]
        print(f"      {s:>5}: {st['n_seeds']} seeds to {st['max_steps']:.0f}M, average to 10M "
              f"{st['avg10_mean']:.3f} +- {st['avg10_sd']:.3f}, peak of seed mean "
              f"{st['peak']:.3f} at {st['peak_at']:.1f}M")
    print("Generated", sp_path)
    for s in SETTINGS:
        st = sp[s]
        print(f"      {s:>5}: {st['n_seeds']} seeds, final (last {st['n_final']} of "
              f"{st['n_updates']} updates, from {st['final_start']:.4f}M) "
              f"{st['final_mean']:.3f} +- {st['final_sd']:.3f}")


if __name__ == "__main__":
    main()
