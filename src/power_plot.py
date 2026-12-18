"""Plot analytical power under the three illustrative Day 22 enrollment targets."""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .behavior_plots import COLORS, GRID, INK, MUTED, _heading, _label
from .day22 import BASELINE, PROPOSED_MDE, plan, rejection_probability


def draw():
    fig = Figure(figsize=(12, 6.7), facecolor="white")
    _heading(fig, "HOMEPAGE EXPERIMENT   /   POWER", "PLANNING ASSUMPTIONS",
             "How much does a longer test help?",
             "If the purchase rate rises from 5.0% to 5.5%, the 39-day design has about 80% power.")
    ax = fig.add_axes([.103, .244, .49, .405])
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.02)
    ax.set_xticks([0, .25, .50, .75, 1])
    ax.set_yticks([0, .2, .4, .6, .8, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(axis="both", length=0, pad=7, colors=MUTED, labelsize=11)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=.85)
    ax.axvline(100 * PROPOSED_MDE, color=MUTED, linewidth=1.3, linestyle="--")
    ax.set_xlabel("True increase in purchase rate (percentage points)", color=INK, fontsize=12, labelpad=9)
    _label(fig, .103, .699, "PROBABILITY OF DETECTING A DIFFERENCE", 10, MUTED, True)
    _label(fig, .649, .699, "IF B REACHES 5.50%", 10, MUTED, True)
    _label(fig, .951, .699, "POWER", 10, MUTED, True, "right")

    increases = [i / 100 for i in range(106)]
    styles = [(COLORS[1], "s", .583), (COLORS[0], "o", .439), (COLORS[2], "D", .295)]
    for row, (color, marker, y) in zip(plan(), styles, strict=True):
        powers = [rejection_probability(BASELINE, x / 100, row.per_arm) for x in increases]
        prob = rejection_probability(BASELINE, PROPOSED_MDE, row.per_arm)
        ax.plot(increases, powers, color=color, lw=3 if row.mde == PROPOSED_MDE else 2)
        ax.scatter(100 * PROPOSED_MDE, prob, color=color, s=95, marker=marker,
                   edgecolors="white", linewidths=1.2, zorder=4)
        fig.add_artist(Line2D([.657], [y], color=color, marker=marker, markersize=9))
        _label(fig, .679, y + .018, f"{row.total_days} days", 13, INK, True)
        _label(fig, .679, y - .026, f"{row.per_arm:,} per arm", 11, MUTED)
        _label(fig, .951, y, f"{prob:.2%}", 15, color, True, "right")
    fig.add_artist(Line2D([.045, .955], [.119, .119], color=GRID, lw=1.2))
    _label(fig, .045, .061, "50/50 allocation   ·   2,000 new assignments per day   ·   7 days of follow-up   ·   Two-sided test at 5%",
           11.5, MUTED)
    return fig


if __name__ == "__main__":
    dest = Path(__file__).resolve().parents[1] / "reports/day-22/power.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    draw().savefig(dest, dpi=150)
