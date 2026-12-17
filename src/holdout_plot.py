"""Plot the one reserved comparison from verified public aggregates only."""

import json

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .behavior_plots import COLORS, GRID, INK, MUTED, _heading, _label
from .day19 import REPORT, verify_revision
from .holdout_report import verify


def results_figure(report):
    verify(report)
    lock = verify_revision()
    fig = Figure(figsize=(12, 6.4), facecolor="white")
    pair = report["H_minus_B0"]
    point = 1000 * pair["hit_delta"]
    _heading(fig, "R2 VS BESTSELLERS    /    RESERVED WEEK", "16–22 Sep 2020",
             f"{point:+.1f} buyers with a top-12 match per 1,000",
             f"{report['buyers']:,} eligible buyers. The intervals use 2,000 paired draws from this week.")
    _label(fig, .045, .662, "MEASURE", 10, MUTED, True)
    _label(fig, .261, .662, "B0", 10, MUTED, True, "right")
    _label(fig, .374, .662, "R2", 10, COLORS[0], True, "right")
    _label(fig, .57, .662, "DIFFERENCE", 10, INK, True, "right")
    _label(fig, .801, .662, "PAIRED 95% INTERVAL", 10, MUTED, True, "center")
    for i, (metric, key, name, scale, fmt, floor) in enumerate([
        ("map", "MAP@12", "MAP@12", 1, ".5f", 0),
        ("hit", "HitRate@12", "Hits per 1,000", 1000, ".1f",
         1000 * lock["decision"]["min_hit_delta_ci_lower"]),
    ]):
        y = .534 - i * .217
        estimate = pair[metric + "_delta"] * scale
        lo, hi = (v * scale for v in pair[metric + "_delta_ci"])
        _label(fig, .045, y, name, 12.5, INK, True)
        for x, model, color in ((.261, "B0", MUTED), (.374, "H", COLORS[0])):
            _label(fig, x, y, format(scale * report["overall"][model][key], fmt), 12.5, color,
                   model == "H", "right")
        _label(fig, .57, y, f"{estimate:+{fmt}}", 15.5, INK, True, "right")
        ax = fig.add_axes([.645, y - .056, .31, .112])
        span = max(hi, floor) - min(lo, floor) or 1
        ax.set(xlim=(min(lo, floor) - .12*span, max(hi, floor) + .12*span), ylim=(-1, 1))
        ax.axhline(0, color=GRID, lw=1.5)
        ax.axvline(floor, ymin=.24, ymax=.76, color=COLORS[2], lw=2, ls="--")
        ax.hlines(0, lo, hi, color=COLORS[0], lw=4)
        ax.plot(estimate, 0, "o", color=COLORS[0], mec="white", ms=10)
        ax.set_axis_off()
        _label(fig, .801, y + .059, f"[{lo:+{fmt}}, {hi:+{fmt}}]", 11, INK, True, "center")
        _label(fig, .645, y - .066, f"Required lower bound {'>' if i == 0 else '≥'} {floor:g}",
               10.5, COLORS[2])
    fig.add_artist(Line2D([.045, .955], [.15, .15], color=GRID))
    _label(fig, .045, .077, "LIMIT", 10.5, COLORS[0], True)
    _label(fig, .117, .077, "This comparison measures matches to historical purchases. "
           "A live experiment would measure incremental sales.", 10.9)
    return fig


if __name__ == "__main__":
    data = json.loads((REPORT / "metrics.json").read_bytes())
    results_figure(data).savefig(REPORT / "holdout.png", dpi=160)
