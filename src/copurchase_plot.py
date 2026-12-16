"""Show item matches gained and lost at the same retrieval budget."""

import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from .behavior_plots import COLORS, GRID, INK, MUTED, _heading, _label
from .day08 import BANDS


REPORT = Path(__file__).resolve().parents[1] / "reports" / "day-09"


def turnover_figure(weeks):
    fig = Figure(figsize=(12, 6), facecolor="white")
    buyers = sum(w["overall"]["buyers"] for w in weeks)
    _heading(fig, "VALIDATION   /   200 CANDIDATES PER SHOPPER", "26 Aug – 15 Sep 2020",
             "Recent buyers accounted for most of the gain",
             f"Across {buyers:,} buyer–weeks, each purchased article counts once per buyer per week.")
    _label(fig, .045, .675, "LAST PURCHASE", 10, MUTED, True)
    _label(fig, .405, .675, "LOST FROM B1", 10, COLORS[2], True, "right")
    _label(fig, .508, .675, "ADDED BY B2", 10, COLORS[0], True)
    _label(fig, .952, .675, "NET ITEMS", 10, MUTED, True, "right")
    ax = fig.add_axes([.21, .241, .625, .39])
    ax.set(xlim=(-4000, 6000), ylim=(-.5, 2.5), yticks=[], xticks=range(-4000, 6001, 2000))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{abs(x):,.0f}"))
    ax.tick_params(axis="x", colors=MUTED, labelsize=10, length=0, pad=5)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.9)
    ax.axvline(0, color=MUTED, lw=1.2)
    for i, group in enumerate(BANDS):
        counts = [w["segments"][group]["items"] for w in weeks]
        lost = sum(c["only_B1"] for c in counts)
        gained = sum(c["only_B2"] for c in counts)
        y = 2 - i
        pos = .241 + (y + .5) * .39 / 3
        _label(fig, .045, pos, group.replace("-", "–") + " days", 13, INK, True)
        for value, color in ((-lost, COLORS[2]), (gained, COLORS[0])):
            ax.barh(y, value, height=.56, color=color)
            ax.text(value / 2, y, f"{abs(value):,}", ha="center", va="center",
                    color="white", fontsize=12, weight="bold")
        _label(fig, .952, pos, f"{gained - lost:+,}", 14,
               COLORS[0] if gained >= lost else COLORS[2], True, "right")
    fig.add_artist(Line2D([.045, .955], [.137, .137], color=GRID, lw=1.3))
    _label(fig, .045, .07, "B1", 11, INK, True)
    _label(fig, .082, .07, "Past purchases, then bestsellers", 11.5, MUTED)
    _label(fig, .454, .07, "B2", 11, INK, True)
    _label(fig, .492, .07, "Past purchases, then bestsellers and co-purchases", 11.5, MUTED)
    return fig


if __name__ == "__main__":
    results = json.loads((REPORT / "copurchases.json").read_text(encoding="utf-8"))
    turnover_figure(results["weeks"]).savefig(REPORT / "item_matches.png", dpi=160)
