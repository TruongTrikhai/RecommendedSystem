"""Plot paired top-12 matches per 1,000 buyers using weekly validation aggregates."""

import json
from pathlib import Path
from statistics import fmean

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .behavior_plots import COLORS, GRID, INK, MUTED, _heading, _label
from .protocol import BANDS


REPORT = Path(__file__).resolve().parents[1] / "reports" / "day-13"


def paired_rates(weeks, band=None):
    rows = [w["segments"][band] if band else w["overall"] for w in weeks]
    lost = 1000 * fmean(r["lost_hits"] / r["buyers"] for r in rows)
    gained = 1000 * fmean(r["gained_hits"] / r["buyers"] for r in rows)
    return lost, gained


def ranker_figure(report):
    weeks = report["weeks"]
    rates = [paired_rates(weeks, band) for band in (*BANDS, None)]
    scale = max(value for row in rates for value in row) or 1
    fig = Figure(figsize=(12, 6.5), facecolor="white")
    _heading(fig, "B2 VS LAMBDARANK   /   TOP 12", "VALIDATION     ·     26 Aug – 15 Sep 2020",
             "Which buyers gain or lose a match?",
             "Per 1,000 buyers, how many matched a purchase with only one of the two rankings?")
    center, half = .52, .215
    _label(fig, .045, .66, "LAST PURCHASE", 10, MUTED, True)
    _label(fig, center - .025, .66, "ONLY B2 MATCHED", 10.5, COLORS[2], True, "right")
    _label(fig, center + .025, .66, "ONLY LAMBDARANK MATCHED", 10.5, COLORS[0], True)
    _label(fig, .955, .66, "NET CHANGE", 10, MUTED, True, "right")
    for i, (lost, gained) in enumerate(rates):
        total = i == len(BANDS)
        y = .56 - .093 * i - (.047 if total else 0)
        if total:
            fig.add_artist(Line2D([.045, .955], [y + .07] * 2, color=GRID))
        label = "All buyers" if total else BANDS[i].replace("-", "–") + " days"
        _label(fig, .045, y, label, 13, INK, total)
        for side, rate, color in ((-1, lost, COLORS[2]), (1, gained, COLORS[0])):
            width = half * rate / scale
            x = center - width if side < 0 else center
            fig.add_artist(Rectangle((x, y - .021), width, .042, transform=fig.transFigure,
                                     facecolor=color, edgecolor="none"))
            _label(fig, center + side * (width + .009), y, f"{rate:.1f}", 12, color, True,
                   "right" if side < 0 else "left")
        _label(fig, .955, y, f"{gained - lost:+.1f}", 14, INK, True, "right")
    fig.add_artist(Line2D([center, center], [.192, .609], color=GRID, lw=1))
    fig.add_artist(Line2D([.045, .955], [.14, .14], color=GRID, lw=1.3))
    _label(fig, .045, .072, "READING THE BARS", 10, MUTED, True)
    _label(fig, .219, .072, "Both methods use the same 200 items. Each of the three weeks counts equally.", 11.5)
    return fig


if __name__ == "__main__":
    audit = json.loads((REPORT / "ranker_audit.json").read_text(encoding="utf-8"))
    ranker_figure(audit).savefig(REPORT / "paired_hits.png", dpi=160)
