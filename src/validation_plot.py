"""Plot the change in top-12 matches using only public validation aggregates."""

import json
from pathlib import Path
from statistics import fmean

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .behavior_plots import COLORS, GRID, INK, MUTED, _heading, _label
from .day08 import BANDS


REPORT = Path(__file__).resolve().parents[1] / "reports" / "day-08"


def hit_figure(weeks):
    fig = Figure(figsize=(12, 6.4), facecolor="white")
    _heading(fig, "VALIDATION   /   HIT RATE AT 12", "26 Aug – 15 Sep 2020",
             "Recent buyers gained the most top-12 matches",
             "A match means at least one pick appeared in the buyer’s purchases that week. "
             "Each week counts equally.")
    _label(fig, .045, .67, "LAST PURCHASE", 10, MUTED, True)
    _label(fig, .25, .67, "B0", 11, MUTED, True, "right")
    _label(fig, .34, .67, "B1", 11, MUTED, True, "right")
    _label(fig, .414, .67, "CHANGE IN BUYERS WITH A MATCH PER 1,000   ·   B1 − B0", 10, MUTED, True)
    ax = fig.add_axes([.385, .183, .58, .438])
    ax.set(xlim=(-28, 189), ylim=(-.5, 3.5), yticks=[], xticks=[0, 50, 100, 150])
    ax.tick_params(axis="x", colors=MUTED, labelsize=10, length=0, pad=4)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.9)
    ax.axvline(0, color=MUTED, lw=1)
    for i, group in enumerate(("All", *BANDS)):
        rows = [w["overall"] if i == 0 else w["segments"][group] for w in weeks]
        b0, b1 = (fmean(row[name]["HitRate@12"] for row in rows) for name in ("B0", "B1"))
        delta = 1000 * (b1 - b0)
        color = INK if i == 0 else COLORS[0] if delta >= 0 else COLORS[2]
        y = 3 - i
        pos = .183 + (y + .5) * .438 / 4
        name = "All buyers" if i == 0 else group.replace("-", "–") + " days"
        _label(fig, .045, pos + .015, name, 13, INK, True)
        _label(fig, .045, pos - .024, f"{sum(row['buyers'] for row in rows):,} buyer–weeks", 9.5, MUTED)
        for x, rate in ((.25, b0), (.34, b1)):
            _label(fig, x, pos, f"{rate:.2%}", 12, INK, i == 0, "right")
        ax.barh(y, delta, height=.47, color=color)
        ax.text(delta + (2 if delta >= 0 else -2), y, f"{delta:+.1f}", color=color,
                ha="left" if delta >= 0 else "right", va="center", fontsize=12, weight="bold")
    fig.add_artist(Line2D([.045, .955], [.106, .106], color=GRID, lw=1.3))
    _label(fig, .045, .052, "B0", 11, INK, True)
    _label(fig, .083, .052, "Seven-day bestsellers", 11.5, MUTED)
    _label(fig, .37, .052, "B1", 11, INK, True)
    _label(fig, .408, .052, "Past purchases first, then bestsellers", 11.5, MUTED)
    return fig


if __name__ == "__main__":
    data = json.loads((REPORT / "validation.json").read_text(encoding="utf-8"))
    hit_figure(data["weeks"]).savefig(REPORT / "hit_rate.png", dpi=160)
