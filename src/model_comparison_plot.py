"""Render weekly MAP and the equal-week mean for every validation method."""

import json
from datetime import date
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .behavior_plots import COLORS, GRID, INK, MUTED, _heading, _label


REPORT = Path(__file__).resolve().parents[1] / "reports" / "day-14"


def comparison_figure(report):
    weeks, choice = report["weeks"], report["selection"]
    trials = report["training"]["trials"]
    names = {"B0": "Bestsellers", "B1": "Past purchases", "B2": "Co-purchases"}
    for name, trial in trials.items():
        level = trial["parameters"]["lambdarank_truncation_level"]
        names[name] = f"LambdaRank · {level}"
    columns = [w["overall"] | w["trials"] for w in weeks]
    columns.append(report["weekly_mean"] | report["trial_means"])
    metric = choice["metric"]
    scale = max(col[name][metric] for col in columns for name in names) or 1
    lead = choice["leading_challenger"]
    winner = choice["ranker"] if lead == "L" else lead
    fig = Figure(figsize=(12, 7.4), facecolor="white")
    _heading(fig, "MODEL COMPARISON    /    VALIDATION", "26 Aug – 15 Sep 2020",
             f"{winner} leads on mean {metric}",
             "Each week counts equally. Teal marks the highest score in each column.")
    _label(fig, .045, .67, "METHOD", 10.5, MUTED, True)
    dates = [date.fromisoformat(w["week_start"]).strftime("%d %b").upper() for w in weeks]
    for j, (col, heading) in enumerate(zip(columns, dates + ["MEAN"], strict=True)):
        x = .292 + .169 * j
        _label(fig, x + .076, .67, heading, 10.5, INK if j == len(weeks) else MUTED,
               True, "center")
        high = max(col[name][metric] for name in names)
        for i, (name, label) in enumerate(names.items()):
            y = .605 - i * .074 - (.02 if i >= 3 else 0)
            if j == 0:
                _label(fig, .045, y, name, 12.5, INK, True)
                _label(fig, .09, y, label, 11.5, INK)
            score = col[name][metric]
            best = score == high
            _label(fig, x + .076, y + .009, f"{score:.6f}", 12.5,
                   COLORS[0] if best else INK, best, "center")
            for width, color in [(1, "#EDF2F6"), (score / scale, COLORS[0] if best else "#91AABF")]:
                fig.add_artist(Rectangle((x, y - .022), .152 * width, .007,
                                         transform=fig.transFigure, facecolor=color,
                                         edgecolor="none"))
    for y in (.41, .15):
        fig.add_artist(Line2D([.045, .955], [y, y], color=GRID, lw=1.1))
    fig.add_artist(Line2D([.79, .79], [.176, .697], color=GRID, lw=1.1))
    _label(fig, .045, .078, "TRIALS", 10.5, COLORS[0], True)
    _label(fig, .135, .078, "The numbers beside LambdaRank are training cutoffs. "
           "All three trials rerank the same 200 items.", 11)
    return fig


if __name__ == "__main__":
    data = json.loads((REPORT / "validation_comparison.json").read_text(encoding="utf-8"))
    comparison_figure(data).savefig(REPORT / "weekly_map.png", dpi=160)
