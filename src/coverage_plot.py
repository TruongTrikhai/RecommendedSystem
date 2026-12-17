"""Render coverage and accuracy from the exploratory validation aggregates."""

import json

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .behavior_plots import COLORS, GRID, INK, MUTED, _heading, _label
from .coverage_probe import PROBES
from .day19 import REPORT, blocked_record, verify_probe


def coverage_figure(report):
    verify_probe(report)
    minimum = blocked_record()["validation"]["required_ratio"]
    fig = Figure(figsize=(12, 6.1), facecolor="white")
    _heading(fig, "COVERAGE    /    VALIDATION ONLY", "26 Aug – 15 Sep 2020",
             "What changes when we protect past purchases?",
             "Each rule reserves up to the stated number of slots for less popular items the buyer purchased.")
    _label(fig, .045, .651, "RULE", 10, MUTED, True)
    _label(fig, .252, .651, "COVERAGE RELATIVE TO B1", 10, MUTED, True)
    _label(fig, .772, .651, "MAP@12", 10, MUTED, True, "center")
    _label(fig, .911, .651, "HITRATE@12", 10, MUTED, True, "center")
    left, width = .252, .336
    target = left + minimum * width
    _label(fig, target, .651, f"{minimum:.0%} MIN.", 10, COLORS[2], True, "center")
    for i, name in enumerate(("H", *PROBES)):
        row = report["summary"][name]
        ratio, mean = row["checks"]["coverage_ratio"], row["mean"]
        color = COLORS[1] if name == "H" else COLORS[0]
        y = .555 - .106 * i
        label = "Frozen L3" if name == "H" else name[1:] + (" slot" if name == "R1" else " slots")
        _label(fig, .045, y, name, 13, color, True)
        _label(fig, .096, y, label, 12)
        for fraction, shade in ((1, "#EBF0F3"), (ratio, color)):
            fig.add_artist(Rectangle((left, y - .017), width * fraction, .034,
                                     transform=fig.transFigure, facecolor=shade, edgecolor="none"))
        _label(fig, .678, y, f"{ratio:.2%}", 13, color, True, "right")
        _label(fig, .772, y, f"{mean['MAP@12']:.6f}", 12.5, INK, False, "center")
        _label(fig, .911, y, f"{mean['HitRate@12']:.2%}", 12.5, INK, False, "center")
    fig.add_artist(Line2D([target, target], [.185, .602], color=COLORS[2], lw=2, ls="--"))
    fig.add_artist(Line2D([.045, .955], [.136, .136], color=GRID, lw=1.2))
    _label(fig, .045, .064, "STATUS", 10, COLORS[2], True)
    _label(fig, .128, .064, "H is the original L3 policy here. R2 cleared the coverage floor with the smallest slot budget.", 11.5)
    return fig


if __name__ == "__main__":
    data = json.loads((REPORT / "coverage.json").read_bytes())
    coverage_figure(data).savefig(REPORT / "coverage.png", dpi=160)
