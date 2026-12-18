"""Show how estimated gains vary across the 2,000 synthetic A/B experiments."""

import json

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .behavior_plots import COLORS, GRID, INK, MUTED, _heading, _label
from .day23 import MIN_USEFUL_GAIN, REPETITIONS, REPORT, simulate, summarize


def draw(trial):
    passes = trial.purchase_rule
    groups = (
        (~trial.rejected, "#718797", "No significant difference"),
        (trial.rejected & ~passes, COLORS[1], "Significant, below the floor"),
        (passes, COLORS[0], "Meets the purchase rule"),
    )
    fig = Figure(figsize=(12, 6.5), facecolor="white")
    _heading(fig, "HOMEPAGE EXPERIMENT   /   SIMULATION", "2,000 SYNTHETIC A/B TESTS",
             "How often would the purchase rule pass?",
             "True rates are fixed at 5.00% and 5.50%. Sampling changes the estimated gain from test to test.")
    ax = fig.add_axes([.091, .25, .485, .39])
    edges = np.arange(-4, 25) / 20
    bottom = np.zeros(len(edges) - 1, dtype=int)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.9)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=11)
    ax.set(xlim=(edges[0], edges[-1]), ylim=(0, 270), yticks=range(0, 251, 50),
           xticks=[-.2, 0, .2, .5, .8, 1., 1.2])
    ax.set_xlabel("Estimated gain in percentage points (B minus A)", fontsize=12, color=INK, labelpad=10)
    _label(fig, .091, .692, "NUMBER OF TESTS", 10, MUTED, True)
    _label(fig, .625, .692, "PURCHASE OUTCOME", 10, MUTED, True)
    _label(fig, .955, .692, "SHARE", 10, MUTED, True, "right")
    for (mask, color, label), y in zip(groups, (.57, .43, .29), strict=True):
        heights, _ = np.histogram(100 * trial.delta[mask], bins=edges)
        ax.bar((edges[1:] + edges[:-1]) / 2, heights, width=.046, bottom=bottom, color=color)
        bottom += heights
        fig.add_artist(Line2D([.63], [y], color=color, marker="s", markersize=10))
        _label(fig, .649, y + .018, label, 11.5, INK, True)
        _label(fig, .649, y - .027, f"{mask.sum():,} tests", 11, MUTED)
        _label(fig, .955, y, f"{mask.mean():.2%}", 14, color, True, "right")
    if bottom.sum() != REPETITIONS:
        raise ValueError("Some experiments are outside the chart range")
    ax.axvline(100 * MIN_USEFUL_GAIN, ls="--", color=INK, lw=1.4)
    ax.text(.53, 260, "0.50 pp floor", fontsize=10.5, color=INK, va="center", weight="bold")
    fig.add_artist(Line2D([.045, .955], [.12, .12], color=GRID, lw=1.2))
    _label(fig, .045, .064, "31,234 per arm   ·   Two-sided test at 5%   ·   Seed 42   ·   Load failures and latency are outside this simulation",
           11, MUTED)
    return fig


if __name__ == "__main__":
    trials = simulate()
    if summarize(trials) != json.loads(REPORT.read_bytes()):
        raise ValueError("Simulated results differ from the published summary")
    draw(trials["A/B"]).savefig(REPORT.with_name("simulation.png"), dpi=150)
