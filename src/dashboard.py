"""Draw the Day 24 dashboard once, then render that PDF for the GitHub preview."""

import argparse
from datetime import timedelta
from io import BytesIO

import pypdfium2 as pdfium
from PIL import Image, ImageChops, ImageStat
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from .day24 import PDF, PREVIEW, load


INK, MUTED, RULE = "#132E3C", "#445F70", "#CDDCE0"
TEAL, MINT, BLUE = "#007568", "#EAF6F2", "#385DA6"
WHITE = "#FFFFFF"
REPO = "https://github.com/TruongTrikhai/RecommendedSystem/blob/main/"
WIDTH = 1200
SIZE = landscape(A4)
SCALE = SIZE[0] / WIDTH
HEIGHT = SIZE[1] / SCALE


class Page:
    """Coordinates use a top-left origin. Reserve each text column explicitly."""

    def __init__(self, stream):
        pdfmetrics.registerFont(TTFont("Vera", "Vera.ttf"))
        pdfmetrics.registerFont(TTFont("VeraBold", "VeraBd.ttf"))
        self.c = Canvas(stream, pagesize=SIZE, invariant=1)
        self.c.setTitle("H&M | Homepage recommendations | Offline comparison")
        self.c.setAuthor("RecommendedSystem")
        self.c.setCreator("RecommendedSystem dashboard")
        self.c.setSubject("Weekly matches and buyer recency for R2 versus B0")
        self.c.scale(SCALE, SCALE)

    def text(self, x, y, value, size=15, *, bold=False, color=INK, right=False, width=None, link=None):
        font = "VeraBold" if bold else "Vera"
        length = pdfmetrics.stringWidth(value, font, size)
        left = x - length if right else x
        if left < 0 or left + length > WIDTH or (width and length > width):
            raise ValueError(f"Label exceeds column ({length:.1f}): {value}")
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        self.c.drawString(left, HEIGHT - y, value)
        if link:
            rect = (left, HEIGHT - y - 4, left + length, HEIGHT - y + size)
            self.c.linkURL(REPO + link, rect, relative=1, thickness=0)
            self.line(left, y + 3, left + length, y + 3, color, .6)

    def rect(self, x, y, w, h, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, HEIGHT - y - h, w, h, fill=1, stroke=0)

    def dot(self, x, y, radius, color):
        self.c.setFillColor(HexColor(color))
        self.c.circle(x, HEIGHT - y, radius, fill=1, stroke=0)

    def line(self, x, y, end_x, end_y, color=RULE, weight=1):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(weight)
        self.c.line(x, HEIGHT - y, end_x, HEIGHT - end_y)


def headline(p, data):
    p.rect(44, 29, 30, 6, TEAL)
    p.text(86, 37, "H&M   /   HOMEPAGE RECOMMENDATIONS", 13, bold=True, color=TEAL)
    first, last = min(data.weeks), data.test_start + timedelta(days=6)
    p.text(1156, 37, f"OFFLINE EVALUATION     /     {first:%d %b} - {last:%d %b %Y}".upper(), 13,
           bold=True, color=MUTED, right=True)
    p.text(44, 92, "Test personalized picks against bestsellers", 39, bold=True, width=1112)
    p.text(45, 127, f"Shoppers who bought in the prior 30 days accounted for "
           f"{data.recent_net / data.test.net:.1%} of the net gain in test-week matches.",
           18, color=MUTED, width=1110)


def test_week(p, data):
    row = data.test
    p.rect(44, 153, 1112, 208, MINT)
    last = data.test_start + timedelta(days=6)
    p.text(67, 185, f"TEST WEEK    /    {data.test_start:%d}-{last:%d %b}".upper(), 13, color=TEAL, bold=True)
    p.text(306, 185, f"Of {data.eligible:,} customers who bought in the prior 90 days, "
           f"we scored the {row.buyers:,} who bought again.", 15, width=824)
    p.line(67, 202, 1133, 202)
    p.line(396, 221, 396, 339)
    p.line(798, 221, 798, 339)

    p.text(65, 273, f"{row.per_thousand:+.1f}", 57, bold=True, color=TEAL)
    p.text(67, 303, "more matched buyers per 1,000", 16.5, bold=True, width=317)
    low, high = data.hit_interval
    p.text(67, 332, f"95% CI   {low:+.1f} to {high:+.1f}", 15, color=MUTED)

    p.text(425, 239, "Top-12 match rate", 18, bold=True)
    for name, n, y, color in (("Bestsellers", row.b0_hits, 271, BLUE),
                              ("Personalized", row.r2_hits, 302, TEAL)):
        p.text(425, y, name, 15)
        p.rect(534, y - 13, 164 * n / row.r2_hits, 14, color)
        p.text(772, y, f"{n / row.buyers:.2%}", 15, right=True, color=color, bold=True)
    p.text(425, 332, f"{row.b0_hits:,} vs {row.r2_hits:,} buyers with a match", 15, color=MUTED)

    p.text(825, 239, "Ranking quality (MAP@12)", 18, bold=True, width=305)
    p.text(825, 277, f"{data.r2_map - data.b0_map:+.5f}", 30, color=TEAL, bold=True)
    p.text(825, 303, f"B0  {data.b0_map:.5f}     R2  {data.r2_map:.5f}", 15)
    low, high = data.map_interval
    p.text(825, 332, f"95% CI   {low:+.5f} to {high:+.5f}", 15, color=MUTED, width=310)


def weekly(p, data):
    p.text(44, 406, "Gains by week", 23, bold=True)
    p.text(44, 434, "Additional buyers with a match per 1,000 buyers", 15, color=MUTED)
    for x, label, right in ((44, "START", False), (124, "STAGE", False),
                            (278, "BUYERS", True), (553, "GAIN", True)):
        p.text(x, 472, label, 12, bold=True, color=MUTED, right=right)
    p.line(44, 483, 553, 483)
    for i, (start, row) in enumerate(data.weeks.items()):
        y = 511 + 37 * i
        test = start == data.test_start
        color = TEAL if test else MUTED
        p.text(44, y, start.strftime("%d %b"), 15, bold=test)
        p.text(124, y, "Test" if test else "Validation", 14, color=color, bold=test)
        p.text(278, y, f"{row.buyers:,}", 15, right=True, bold=test)
        p.rect(300, y - 13, row.per_thousand * 2.4, 14, TEAL if test else "#7892A0")
        p.text(553, y, f"{row.per_thousand:+.1f}", 15, bold=True, right=True, color=color)
    p.text(44, 664, "The first three weeks informed the choice of R2.", 14, color=MUTED)


def recency(p, data):
    p.text(611, 406, "Test week by last purchase", 23, bold=True)
    p.rect(612, 422, 11, 11, BLUE)
    p.text(631, 433, "Bestsellers (B0)", 14, color=BLUE)
    p.dot(804, 427, 6, TEAL)
    p.text(818, 433, "Personalized (R2)", 14, color=TEAL)
    for x, label, right in ((611, "RECENCY", False), (785, "BUYERS", True),
                            (866, "MATCH RATE", False), (1156, "NET MATCHES", True)):
        p.text(x, 472, label, 12, color=MUTED, bold=True, right=right)
    p.line(611, 483, 1156, 483)
    for i, (key, row) in enumerate(data.groups.items()):
        y = 517 + 50 * i
        p.text(611, y, f"{key} days", 15)
        p.text(785, y, f"{row.buyers:,}", 15, right=True)
        a, b = row.b0_hits / row.buyers, row.r2_hits / row.buyers
        x1, x2 = 829 + 589 * a, 829 + 589 * b
        p.line(x1, y - 5, x2, y - 5, "#AAC6C7", 3)
        p.rect(x1 - 6, y - 11, 12, 12, BLUE)
        if x2 - x1 < 10:
            p.dot(x2, y - 5, 4.7, WHITE)
            p.dot(x2, y - 5, 3.6, TEAL)
        else:
            p.dot(x2, y - 5, 6, TEAL)
        p.text(x1 - 10, y, f"{a:.2%}", 14, color=BLUE, right=True)
        p.text(x2 + 10, y, f"{b:.2%}", 14, color=TEAL, bold=True)
        p.text(1156, y, f"{row.net:+,}", 16, bold=True, right=True)
    p.text(611, 664, f"Only {data.groups['31-90'].net:,} of {data.test.net:,} net matches came from the "
           "31-90 day group.", 14, color=MUTED, width=545)


def footer(p, data):
    p.rect(44, 690, 1112, 74, INK)
    p.text(65, 733, "A/B TEST", 15, bold=True, color="#8CE1CD")
    p.text(192, 721, "Split traffic 50/50 and compare seven-day purchase rates for all assigned customers.",
           17, color=WHITE, bold=True, width=940)
    p.text(192, 748, "Offline matches cannot establish incremental sales. Monitor the 31-90 day group separately.",
           15, color="#DBE9EA", width=940)
    p.text(44, 793, "A match means a buyer purchased at least one of the 12 picks that week.", 13, color=MUTED)
    p.text(1156, 793, f"95% confidence intervals use {data.resamples:,} paired buyer resamples.",
           13, color=MUTED, right=True)
    p.text(44, 822, "SOURCE", 12, bold=True, color=MUTED)
    p.text(115, 822, "H&M Personalized Fashion Recommendations", 13, color=MUTED)
    for x, name, link in ((630, "Validation data", "reports/day-19/coverage.json"),
                          (786, "Test data", "reports/day-19/metrics.json"),
                          (902, "Offline study", "reports/offline.md"),
                          (1040, "A/B design", "reports/experiment_design.md")):
        p.text(x, 822, name, 13, bold=True, color=TEAL, link=link)


def render(data):
    stream = BytesIO()
    page = Page(stream)
    headline(page, data)
    test_week(page, data)
    weekly(page, data)
    page.line(582, 388, 582, 670)
    recency(page, data)
    footer(page, data)
    page.c.showPage()
    page.c.save()
    return stream.getvalue()


def preview(pdf):
    with pdfium.PdfDocument(pdf) as doc:
        if len(doc) != 1:
            raise ValueError("Expected a single page")
        page = doc[0]
        if any(abs(a - b) > .01 for a, b in zip(page.get_size(), SIZE, strict=True)):
            raise ValueError("Expected landscape A4")
        return page.render(scale=2 / SCALE).to_pil().copy()


def export(data):
    pdf = render(data)
    image = preview(pdf)
    PDF.parent.mkdir(parents=True, exist_ok=True)
    PREVIEW.parent.mkdir(parents=True, exist_ok=True)
    PDF.write_bytes(pdf)
    image.save(PREVIEW)


def check(data):
    # Render both PDFs with the local engine so metadata and compression can differ.
    expected = preview(render(data))
    published = preview(PDF.read_bytes())
    if ImageChops.difference(expected, published).getbbox():
        raise ValueError("Published PDF differs from the dashboard built from saved metrics")
    # Rasterizers can differ slightly in how they smooth font edges across platforms.
    with Image.open(PREVIEW) as image:
        if image.size != published.size or image.mode != published.mode:
            raise ValueError("Unexpected preview dimensions or mode")
        difference = ImageChops.difference(image, published)
        if max(ImageStat.Stat(difference).mean) > 1:
            raise ValueError("GitHub preview differs from the PDF")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify both published files without writing")
    if parser.parse_args().check:
        check(load())
    else:
        export(load())
    print(PDF, PREVIEW, sep="\n")
