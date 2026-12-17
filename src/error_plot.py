"""Show how paired matches change with time since the last purchase."""

import json

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .behavior_plots import COLORS, GRID, INK, MUTED, _heading, _label
from .day20 import REPORT
from .error_report import verify
from .protocol import BANDS


def draw(report):
    total = verify(report)
    figure = Figure(figsize=(12, 6.2), facecolor="white")
    _heading(figure, "H&M   /   PAIRED PURCHASE MATCHES", "16–22 SEP 2020",
             "Nearly all the gain came from recent buyers",
             "Each bar counts buyers per 1,000 with a match in only one list. The net uses unrounded counts.")
    gain, _, loss = COLORS
    zero, scale = .349, .00127
    for x, caption, color, align in (
        (.045, "LAST PURCHASE", MUTED, "left"),
        (zero - .012, "B0 ONLY", loss, "right"),
        (zero + .012, "R2 ONLY", gain, "left"),
        (.813, "NET / 1,000", MUTED, "right"),
        (.955, "NET BUYERS", MUTED, "right"),
    ):
        _label(figure, x, .664, caption, 10.5, color, True, align)
    for y in (.625, .289, .151):
        figure.add_artist(Line2D([.045, .955], [y, y], color=GRID, lw=1.1))
    axis = figure.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    axis.set_axis_off()
    axis.plot([zero, zero], [.186, .622], color=INK, lw=1)
    for key, y in zip((*BANDS, "all"), (.563, .455, .347, .222), strict=True):
        all_buyers = key == "all"
        data = total if all_buyers else report["groups"][key]
        pair = data["vs_B0"]
        net = pair["gained"] - pair["lost"]
        unit = 1000 / data["buyers"]
        label = "All buyers" if all_buyers else key.replace("-", "–") + " days"
        _label(figure, .045, y, label, 13, bold=all_buyers)
        for field, sign, color, align in (("lost", -1, loss, "right"), ("gained", 1, gain, "left")):
            value = unit * pair[field]
            width = sign * value * scale
            axis.barh(y, width, left=zero, height=.042, color=color)
            _label(figure, zero + width + sign * .009, y, f"{value:.1f}", 11.5, color, True, align)
        _label(figure, .813, y, f"{net * unit:+.1f}", 13, INK, True, "right")
        _label(figure, .955, y, f"{net:+,}", 13, INK, all_buyers, "right")
    oldest = report["groups"][BANDS[-1]]
    paired = oldest["vs_B0"]
    _label(figure, .045, .077, "31–90 DAYS", 11, gain, True)
    _label(figure, .179, .077, f"Among {oldest['buyers']:,} buyers, R2 alone matched "
           f"{paired['gained']:,} and bestsellers alone matched {paired['lost']:,}.", 12)
    return figure


if __name__ == "__main__":
    draw(json.loads(REPORT.read_bytes())).savefig(REPORT.with_name("paired.png"), dpi=160)
