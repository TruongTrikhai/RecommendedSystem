"""Render the retrieval decision from aggregate validation results."""

import json
from datetime import date
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .behavior_plots import COLORS, GRID, INK, MUTED, _heading, _label
from .protocol import load_config


REPORT = Path(__file__).resolve().parents[1] / "reports" / "day-11"


def retrieval_figure(report, rule):
    weeks = report["weeks"]
    buyers = sum(w["overall"]["buyers"] for w in weeks)
    names = [date.fromisoformat(w["week_start"]).strftime("%d %b") for w in weeks]
    values = [100 * w["overall"]["delta"]["Recall@200"] for w in weeks]
    mean = 100 * report["weekly_mean"]["delta"]["Recall@200"]
    threshold = 100 * rule["min_recall_gain"]
    fig = Figure(figsize=(12, 6.5), facecolor="white")
    _heading(fig, "RETRIEVAL   /   200 CANDIDATES", "26 Aug – 15 Sep 2020",
             "Did the two new sources improve recall?",
             f"B2 and C3 scored the same {buyers:,} buyer–weeks. Each week has equal weight.")
    _label(fig, .045, .663, "RECALL@200 CHANGE   /   PERCENTAGE POINTS", 10, MUTED, True)
    _label(fig, .656, .663, "PURCHASED ITEMS   /   C3 VS B2", 10, MUTED, True)
    fig.add_artist(Line2D([.615, .615], [.211, .68], color=GRID, lw=1.2))
    ax = fig.add_axes([.15, .215, .425, .385])
    lo, hi = min(0, *values), max(threshold, *values)
    pad = (hi - lo) * .22
    ax.set(xlim=(lo - (pad if lo < 0 else 0), hi + pad), ylim=(-.5, 3.5))
    ax.set_axis_off()
    ax.axvline(0, color=GRID, lw=1.4)
    ax.axvline(threshold, lw=1.4, color=COLORS[1], linestyle="--")
    ax.text(threshold, 3.56, f"+{threshold:.2f} target", fontsize=10,
            color=COLORS[1], ha="center", va="bottom", weight="bold")
    for y, label, v in zip((3, 2, 1, 0), [*names, "Mean"], [*values, mean], strict=True):
        _label(fig, .045, .215 + (y + .5) * .385 / 4, label, 12, INK, y == 0)
        color = INK if y == 0 else (COLORS[0] if v >= 0 else COLORS[2])
        ax.barh(y, v, height=.52, color=color)
        ax.annotate(f"{v:+.3f}", (v, y), xytext=(6 if v >= 0 else -6, 0),
                    textcoords="offset points", color=color, weight="bold",
                    ha="left" if v >= 0 else "right", va="center", fontsize=11)
    items = [w["overall"]["items"] for w in weeks]
    counts = [
        ("Product variants", sum(r["gained"]["variants"] for r in items)),
        ("Age bestsellers", sum(r["gained"]["age"] for r in items)),
        ("Lost from B2", -sum(r["lost"] for r in items)),
        ("Net matches", sum(r["net"] for r in items)),
    ]
    for i, (name, count) in enumerate(counts):
        y = .552 - i * .385 / 4
        _label(fig, .656, y, name, 12, INK, i == 3)
        color = INK if i == 3 else (COLORS[0] if count >= 0 else COLORS[2])
        _label(fig, .955, y, f"{count:+,}", 14, color, True, "right")
    fig.add_artist(Line2D([.656, .955], [.312, .312], color=GRID, lw=1.2))
    fig.add_artist(Line2D([.045, .955], [.167, .167], color=GRID, lw=1.2))
    _label(fig, .045, .085, f"USE {report['selected_pool']}", 13, COLORS[0], True)
    _label(fig, .168, .085,
           f"C3 gained in {report['wins']} of 3 weeks. It needs at least "
           f"{rule['min_validation_wins']} wins and a mean gain of {threshold:.2f} pp.", 12)
    return fig


if __name__ == "__main__":
    result = json.loads((REPORT / "retrieval.json").read_text(encoding="utf-8"))
    retrieval_figure(result, load_config()["retrieval"]).savefig(REPORT / "recall.png", dpi=160)
