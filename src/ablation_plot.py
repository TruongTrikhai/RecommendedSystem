"""Compare full and reduced ranking models using aggregate validation scores."""

import json
from pathlib import Path
from statistics import fmean

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .behavior_plots import COLORS, GRID, INK, MUTED, _heading, _label
from .protocol import BANDS


REPORT = Path(__file__).resolve().parents[1] / "reports" / "day-15"


def repeat_figure(report):
    weeks = report["weeks"]
    values = []
    for group in (*BANDS, None):
        rows = [w["segments"][group] if group else w["overall"] for w in weeks]
        full = fmean(r["L"]["HitRate@12"] for r in rows)
        reduced = fmean(r["Reduced"]["HitRate@12"] for r in rows)
        change = fmean(r["L"]["MAP@12"] - r["Reduced"]["MAP@12"] for r in rows)
        values.append((reduced, full, 1000 * (full - reduced), change))
    lower = min(0., *(row[2] for row in values))
    upper = max(0., *(row[2] for row in values))
    unit = .274 / (upper - lower or 1)
    zero = .50 - lower * unit
    fig = Figure(figsize=(12, 6.6), facecolor="white")
    _heading(fig, "REPEAT-PURCHASE FEATURES   /   VALIDATION", "26 Aug – 15 Sep 2020",
             "The largest gap was among recent buyers",
             "Both models rank the same 200 products. Only the full model uses direct repeat features.")
    _label(fig, .045, .65, "LAST PURCHASE", 10, MUTED, True)
    _label(fig, .295, .65, "REDUCED HIT@12", 10, MUTED, True, "right")
    _label(fig, .412, .65, "FULL HIT@12", 10, MUTED, True, "right")
    _label(fig, .64, .65, "CHANGE PER 1,000 BUYERS", 10, MUTED, True, "center")
    _label(fig, .955, .65, "Δ MAP@12", 10, MUTED, True, "right")
    for index, (reduced, full, change, delta) in enumerate(values):
        total = index == len(BANDS)
        y = .56 - .092 * index - (.044 if total else 0)
        group = "All buyers" if total else BANDS[index].replace("-", "–") + " days"
        _label(fig, .045, y, group, 12.5, INK, total)
        _label(fig, .295, y, f"{reduced:.2%}", 12, INK, total, "right")
        _label(fig, .412, y, f"{full:.2%}", 12, INK, total, "right")
        width = unit * change
        color = COLORS[0] if change >= 0 else COLORS[2]
        fig.add_artist(Rectangle((zero + min(0., width), y - .018), abs(width), .036,
                                 transform=fig.transFigure, facecolor=color, edgecolor="none"))
        _label(fig, zero + width + (.009 if change >= 0 else -.009), y, f"{change:+.1f}",
               11.5, color, True, "left" if change >= 0 else "right")
        _label(fig, .955, y, f"{delta:+.6f}", 12, INK, total, "right")
    fig.add_artist(Line2D([zero, zero], [.195, .602], color=GRID))
    for y in (.307, .15):
        fig.add_artist(Line2D([.045, .955], [y, y], color=GRID))
    _label(fig, .045, .077, "FULL MINUS REDUCED", 10, COLORS[0], True)
    _label(fig, .237, .077, "Bars show the net change in buyers with a top-12 match. "
           "Each week has equal weight.", 11)
    return fig


if __name__ == "__main__":
    data = json.loads((REPORT / "ablation.json").read_text(encoding="utf-8"))
    repeat_figure(data).savefig(REPORT / "repeat_features.png", dpi=160)
