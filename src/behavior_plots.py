"""Render the two public Day 6 figures using aggregate counts only."""

import json
from datetime import timedelta
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .day06 import BANDS, training_counts, weekly_counts


REPORT = Path(__file__).resolve().parents[1] / "reports" / "day-06"
INK, MUTED, GRID = "#142B3B", "#486071", "#D9E2E6"
COLORS = ("#00766C", "#395EAA", "#B44D22")
MARKERS = ("o", "s", "D")


def _label(fig, x, y, value, size=12, color=INK, bold=False, align="left"):
    return fig.text(x, y, value, fontsize=size, color=color, family="DejaVu Sans",
                    weight="bold" if bold else "normal", ha=align, va="center")


def _heading(fig, topic, period, title, note):
    _label(fig, .045, .938, topic, 11, COLORS[0], True)
    _label(fig, .955, .938, period, 11, MUTED, True, "right")
    _label(fig, .045, .849, title, 24, bold=True)
    _label(fig, .045, .774, note, 13, MUTED)


def _footer(fig, text):
    fig.add_artist(Line2D([.045, .955], [.12, .12], color=GRID, lw=1.3))
    _label(fig, .045, .062, "NEXT TEST", 10.5, COLORS[0], True)
    _label(fig, .154, .062, text, 12)


def purchase_figure(summary):
    groups = training_counts(summary["counts"])
    ci = summary["bootstrap"]
    n = sum(r["eligible"] for r in groups)
    train = weekly_counts([r for r in summary["counts"] if r["split"] == "train"])
    start, end = train[0]["start"], train[-1]["start"] + timedelta(days=6)
    fig = Figure(figsize=(12, 6.5), facecolor="white")
    _heading(fig, "01   /   SEVEN-DAY PURCHASE RATE",
             f"TRAINING     ·     {start:%d %b} – {end:%d %b %Y}",
             "Recent shoppers bought again more often",
             f"{n:,} eligible customer–weeks from {ci['distinct_customers']:,} shoppers. "
             f"Each shopper can contribute up to {len(train)} weeks.")
    _label(fig, .045, .673, "LAST PURCHASE", 10, MUTED, True)
    _label(fig, .258, .673, "SHARE WHO BOUGHT IN THE NEXT 7 DAYS", 10, MUTED, True)
    _label(fig, .871, .673, f"{ci['confidence_level']:.0%} INTERVAL", 10, MUTED, True, "center")
    ax = fig.add_axes([.258, .287, .528, .345])
    ax.set(xlim=(0, 23), ylim=(-.5, 2.5), yticks=[], xticks=[0, 5, 10, 15, 20])
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.tick_params(axis="x", colors=MUTED, labelsize=10, length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.9)
    for i, r in enumerate(groups):
        y = 2 - i
        pos = .287 + (y + .5) * .345 / 3
        band = r["segment"]
        rate = 100 * r["purchase_rate"]
        lo, hi = ci["purchase_intervals"][band]
        _label(fig, .045, pos + .018, band.replace("-", "–") + " days ago", 14, INK, True)
        _label(fig, .045, pos - .024, f"{r['buyers']:,} / {r['eligible']:,}", 11, MUTED)
        ax.barh(y, rate, height=.49, color=COLORS[i])
        ax.text(rate + .4, y, f"{rate:.2f}%", va="center", fontsize=12.5, color=INK, weight="bold")
        _label(fig, .871, pos, f"{lo:.2%} – {hi:.2%}", 12, INK, align="center")
    gap = 100 * (groups[0]["purchase_rate"] - groups[-1]["purchase_rate"])
    low, high = ci["recent_minus_longest"]
    _label(fig, .045, .176,
           f"The first and last groups differed by {gap:.2f} percentage points "
           f"({ci['confidence_level']:.0%} interval {low*100:.2f}–{high*100:.2f}).",
           12, MUTED)
    _footer(fig, "Compare recency groups separately when testing personalized picks against bestsellers.")
    return fig


def repeat_figure(summary):
    weeks = weekly_counts(summary["counts"])
    n = sum(w["labels"] for w in weeks)
    total = sum(w["repeats"] for w in weeks)
    start, end = weeks[0]["start"], weeks[-1]["start"] + timedelta(days=6)
    fig = Figure(figsize=(12, 8), facecolor="white")
    _heading(fig, "02   /   REPEAT SHARE BY WEEK", f"{start:%d %b} – {end:%d %b %Y}",
             "Repeat purchases were uncommon in every group",
             f"{total:,} of {n:,} weekly shopper–article pairs ({total/n:.2%}) "
             "matched a purchase in that shopper’s 90-day history.")
    _label(fig, .045, .707, "TIME SINCE LAST PURCHASE", 10, MUTED, True)
    for i, band in enumerate(BANDS):
        x = .339 + i * .174
        fig.add_artist(Line2D([x, x+.023], [.707, .707], marker=MARKERS[i], color=COLORS[i],
                              markevery=[0], linewidth=2.3, markersize=7))
        _label(fig, x+.033, .707, band.replace("-", "–") + " days", 11.5, INK, True)
    # Give each week equal space and leave a gap between the two periods.
    train_width = .767 * sum(w["split"] == "train" for w in weeks) / len(weeks)
    for split, left, width in (("train", .153, train_width),
                               ("validation", .188 + train_width, .767 - train_width)):
        subset = [w for w in weeks if w["split"] == split]
        ax = fig.add_axes([left, .302, width, .312], facecolor="#F4F8F9")
        _label(fig, left + width/2, .643, "TRAINING" if split == "train" else "VALIDATION",
               10, MUTED, True, "center")
        ax.set(xlim=(-.5, len(subset)-.5), ylim=(0, 12.2), xticks=[], yticks=[0, 3, 6, 9, 12])
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.tick_params(axis="y", colors=MUTED, length=0, pad=8,
                       labelsize=10, labelleft=split == "train")
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=.85)
        for i, color in enumerate(COLORS):
            values = [100 * w["groups"][i]["repeat_share"] for w in subset]
            ax.plot(range(len(subset)), values, marker=MARKERS[i], lw=2.4, color=color,
                    markersize=8, markeredgecolor="white", markeredgewidth=1.2)
            for j, v in enumerate(values):
                ax.annotate(f"{v:.2f}%", (j, v), textcoords="offset points", xytext=(0, 7),
                            ha="center", va="bottom", fontsize=10.5, color=color, weight="bold",
                            bbox={"facecolor": "#F4F8F9", "edgecolor": "none", "pad": 0.5})
        for j, w in enumerate(subset):
            x = left + width * (j + .5) / len(subset)
            _label(fig, x, .263, w["start"].strftime("%d %b"), 11, INK, True, "center")
            _label(fig, x, .212, f"{w['share']:.2%}", 12.5, INK, True, "center")
            _label(fig, x, .166, f"{w['labels']:,}", 11, MUTED, align="center")
    for y, label in ((.263, "Week start"), (.212, "All groups"), (.166, "Item pairs")):
        _label(fig, .045, y, label, 10.5, MUTED, True)
    _footer(fig, "Include items beyond purchase history, even for shoppers who bought in the past week.")
    return fig


def render(summary, output):
    output.mkdir(parents=True, exist_ok=True)
    for name, draw in (("purchase_rate", purchase_figure), ("repeat_share", repeat_figure)):
        draw(summary).savefig(output / f"{name}.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    render(json.loads((REPORT / "behavior_summary.json").read_text(encoding="utf-8")), REPORT)
