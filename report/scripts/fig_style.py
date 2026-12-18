"""Shared style for every figure in the report.

All plot scripts import this module so the figures look like one set:

* Figures are drawn at their printed size (TMLR \\textwidth = 6.5 in) and
  included with width=\\linewidth, so LaTeX barely rescales them and every
  figure ends up with the same text size (8 pt labels, 7 pt ticks).
* Each PPO configuration (epochs x mini-batches) has one fixed colour, used in
  every figure that shows configurations.
* Two-way comparisons (ReLU vs Tanh, no cap vs KL cap, original code vs
  BenchMARL) use the same colour pair, and curves digitized from Yu et al.
  (2022) are always dashed.
* Titles are short, in sentence case and not bold; there are no overall
  figure titles (the caption does that job).
"""

import matplotlib as mpl

TEXT_W = 6.5  # inches, TMLR \textwidth

BASE_PT = 8.0
SMALL_PT = 7.0  # ticks, legends, in-plot notes
TINY_PT = 6.2  # dense in-plot text (heatmap cells, per-panel legends)

LW = 1.2  # main curves
LW_REF = 1.0  # reference / paper / threshold lines
BAND_ALPHA = 0.18

STEPS_LABEL = "Environment steps (M)"
RETURN_LABEL = "Episode return"

# One colour per configuration (Okabe-Ito based; 15x4, the collapsing
# configuration, is dark grey).
CONFIG_COLORS = {
    "5x1": "#0072B2",   # blue
    "10x1": "#009E73",  # green
    "15x1": "#D55E00",  # vermillion
    "5x2": "#56B4E9",   # sky blue
    "10x2": "#CC79A7",  # pink
    "15x2": "#E69F00",  # orange
    "5x4": "#7570B3",   # purple
    "10x4": "#A6761D",  # brown
    "15x4": "#4D4D4D",  # dark grey
}
# Letter names used by some data files (configs A-E of the original sweep).
CONFIG_ALIAS = {"A": "5x1", "B": "10x1", "C": "15x1", "D": "10x2", "E": "10x4"}

# Two-way comparisons: (baseline, variant).
PAIR = ("#0072B2", "#D55E00")
NEUTRAL = "#7F7F7F"  # a third, neutral series
PAPER = "#333333"  # digitized Yu et al. (2022) curves, dashed
PAPER_LS = "--"
GRID = "#E5E5E5"


def cfg_key(cfg: str) -> str:
    return CONFIG_ALIAS.get(cfg, cfg)


def cfg_color(cfg: str) -> str:
    return CONFIG_COLORS[cfg_key(cfg)]


def cfg_label(cfg: str) -> str:
    ep, mb = cfg_key(cfg).split("x")
    return rf"${ep}\times {mb}$"


def apply() -> None:
    mpl.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "text.latex.preamble": r"\usepackage{lmodern}",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": BASE_PT,
        "axes.titlesize": BASE_PT,
        "axes.titleweight": "normal",
        "axes.titlepad": 4,
        "axes.labelsize": BASE_PT,
        "axes.labelpad": 2,
        "xtick.labelsize": SMALL_PT,
        "ytick.labelsize": SMALL_PT,
        "legend.fontsize": SMALL_PT,
        "legend.title_fontsize": SMALL_PT,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "#CCCCCC",
        "legend.fancybox": False,
        "legend.borderpad": 0.3,
        "legend.labelspacing": 0.25,
        "legend.handlelength": 1.5,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 1.0,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "lines.linewidth": LW,
        "lines.markersize": 3,
        "errorbar.capsize": 2,
        "savefig.dpi": 300,
    })


def save(fig, path) -> None:
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
