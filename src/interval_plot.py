"""Plot each week's paired validation differences and uncertainty separately."""

import json
from datetime import date

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from .behavior_plots import COLORS, GRID, INK, MUTED, _heading, _label
from .validation_report import REPORT, validate


def interval_figure(report):
    validate(report)
    weeks = report["weeks"]
    results = [week["H_minus_B0"] for week in weeks]
    hits = [r["hit_delta"] * 1000 for r in results]
    fig = Figure(figsize=(12, 6.3), facecolor="white")
    _heading(fig, "PAIRED BOOTSTRAP    /    VALIDATION", "26 Aug – 15 Sep 2020",
             f"H matched purchases for {min(hits):.0f}–{max(hits):.0f} more buyers per 1,000",
             "Dots show weekly gains over bestseller lists (B0). Lines show 95% intervals from 2,000 draws.")
    _label(fig, .045, .668, "WEEK START", 10, MUTED, True)
    for i, week in enumerate(weeks):
        start = date.fromisoformat(week["week_start"])
        y = .558 - .136 * i
        _label(fig, .045, y + .014, f"{start:%d %b}", 13, bold=True)
        _label(fig, .045, y - .025, f"{week['overall']['H']['buyers']:,} buyers", 10, MUTED)

    panels = [("map", "MAP@12   ·   CHANGE IN SCORE", 1, ".4f", ".3f"),
              ("hit", "HITRATE@12   ·   PERCENTAGE POINTS", 100, ".2f", ".1f")]
    for j, (metric, title, scale, label, tick) in enumerate(panels):
        left = .225 + .395 * j
        color = COLORS[j]
        _label(fig, left, .668, title, 10, color, True)
        ax = fig.add_axes([left, .218, .33, .408])
        ax.set(ylim=(2.5, -.5), yticks=[])
        for i, r in enumerate(results):
            point = scale * r[metric + "_delta"]
            low, high = (scale * v for v in r[metric + "_delta_ci"])
            ax.hlines(i, low, high, color=color, lw=3, zorder=2)
            ax.vlines([low, high], i - .058, i + .058, color=color, lw=1.6)
            ax.plot(point, i, "o", ms=10, color=color, mec="white", mew=1.2)
            ax.annotate(f"{point:+{label}}", (point, i), xytext=(0, 10),
                        textcoords="offset points", ha="center", weight="bold", color=INK)
        ax.margins(x=.16)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:" + tick + "}"))
        ax.tick_params(axis="x", length=0, labelsize=10, colors=MUTED)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=.9)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.add_artist(Line2D([.045, .955], [.126, .126], color=GRID, lw=1.2))
    _label(fig, .045, .063, "LIMIT", 10.5, COLORS[0], True)
    _label(fig, .114, .063, "These weeks also informed model selection. "
           "Catalog coverage remains below the required minimum.", 11.3)
    return fig


if __name__ == "__main__":
    data = json.loads((REPORT / "validation.json").read_bytes())
    interval_figure(data).savefig(REPORT / "intervals.png", dpi=160)
