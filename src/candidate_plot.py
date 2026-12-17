"""Show the per-week upper bound on HitRate for a fixed candidate pool."""

import json
from datetime import date
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .behavior_plots import COLORS, GRID, INK, MUTED, _heading, _label


REPORT = Path(__file__).resolve().parents[1] / "reports" / "day-12"


def candidate_figure(report):
    weeks = report["weeks"]
    validation = [w for w in weeks if w["split"] == "validation"]
    ceiling = sum(1 - w["zero_hit_groups"] / w["buyers"] for w in validation) / len(validation)
    fig = Figure(figsize=(12, 7.25), facecolor="white")
    _heading(fig, "B2   /   200 CANDIDATES PER BUYER", "29 Jul – 15 Sep 2020",
             "How often can reranking find a match?",
             f"Even perfect ordering could match at most {ceiling:.2%} of buyers "
             "in an average validation week.")
    _label(fig, .045, .68, "WEEK", 10, MUTED, True)
    _label(fig, .246, .68, "BUYERS", 10, MUTED, True, "right")
    _label(fig, .285, .68, "AT LEAST ONE MATCH", 10, COLORS[0], True)
    _label(fig, .786, .68, "NO MATCH", 10, MUTED, True, "right")
    _label(fig, .955, .68, "SPLIT", 10, MUTED, True, "right")
    for i, w in enumerate(weeks):
        held = w["split"] == "validation"
        y = .617 - .065 * i - (.032 if held else 0)
        if held and weeks[i - 1]["split"] == "train":
            fig.add_artist(Line2D([.045, .955], [y + .049] * 2, color=GRID))
        _label(fig, .045, y, date.fromisoformat(w["week_start"]).strftime("%d %b"),
               12, INK, True)
        _label(fig, .246, y, f"{w['buyers']:,}", 12, INK, align="right")
        hit = 1 - w["zero_hit_groups"] / w["buyers"]
        for left, fraction, fill, color in ((0, hit, COLORS[0], "white"),
                                             (hit, 1 - hit, "#E7EEF3", INK)):
            x, width = .285 + .501 * left, .501 * fraction
            fig.add_artist(Rectangle((x, y - .023), width, .046, transform=fig.transFigure,
                                     facecolor=fill, edgecolor="none"))
            _label(fig, x + width / 2, y, f"{fraction:.2%}", 11, color, True, "center")
        _label(fig, .955, y, "Validation" if held else "Train", 11,
               COLORS[1] if held else MUTED, True, "right")
    fig.add_artist(Line2D([.045, .955], [.133] * 2, color=GRID, lw=1.3))
    _label(fig, .045, .067, "SCORING", 10.5, COLORS[0], True)
    _label(fig, .16, .067, "Keep every validation buyer. A list with no purchased item scores zero.", 12)
    return fig


if __name__ == "__main__":
    audit = json.loads((REPORT / "candidate_audit.json").read_text(encoding="utf-8"))
    candidate_figure(audit).savefig(REPORT / "candidate_matches.png", dpi=160)
