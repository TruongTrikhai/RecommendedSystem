"""Typeset reports/decision_memo.md as a single A4 page using the dashboard palette."""

import argparse
import re
from html import escape
from io import BytesIO

import pypdfium2 as pdfium
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

from .dashboard import INK, MINT, MUTED, REPO, RULE, TEAL
from .day24 import ROOT


MEMO = ROOT / "reports/decision_memo.md"
PDF = ROOT / "output/pdf/decision-memo.pdf"
WIDTH, HEIGHT = A4
LEFT, RIGHT = 39, WIDTH - 39
CONTENT = RIGHT - LEFT


def paragraph(c, text, top, *, intro=False, note=False):
    size, leading = (11.5, 16) if intro else (9.2, 12.8) if note else (10.35, 14.4)
    inset = 12 if intro else 0
    style = ParagraphStyle("memo", fontName="Vera", fontSize=size, leading=leading,
                           textColor=HexColor(MUTED if note else INK))
    body = Paragraph(re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(text)), style)
    _, height = body.wrap(CONTENT - 2 * inset, HEIGHT)
    bottom = top - height - 2 * inset
    if intro:
        c.setFillColor(HexColor(MINT))
        c.rect(LEFT, bottom, CONTENT, top - bottom, stroke=0, fill=1)
        c.setFillColor(HexColor(TEAL))
        c.rect(LEFT, bottom, 3, top - bottom, stroke=0, fill=1)
    body.drawOn(c, LEFT + inset, bottom + inset)
    return bottom - 8


def comparison(c, block, top):
    columns = (174, 65, 65, 81, CONTENT - 385)
    rows = [[token.strip() for token in line.strip("|").split("|")] for line in block.splitlines()]
    for i, cells in enumerate([rows[0], *rows[2:]]):
        if i == 0:
            c.setFillColor(HexColor(INK))
            c.rect(LEFT, top - 22, CONTENT, 22, stroke=0, fill=1)
        x = LEFT
        for col, (cell, width) in enumerate(zip(cells, columns, strict=True)):
            color = "#FFFFFF" if i == 0 else TEAL if col == 3 else INK
            font = "VeraBold" if i == 0 or col == 3 else "Vera"
            size = 9.1 if i == 0 else 9.8
            if pdfmetrics.stringWidth(cell, font, size) > width - 12:
                raise ValueError(f"Memo table cell exceeds its column: {cell}")
            c.setFillColor(HexColor(color))
            c.setFont(font, size)
            if col:
                c.drawRightString(x + width - 8, top - 14.5, cell)
            else:
                c.drawString(x + 8, top - 14.5, cell)
            x += width
        top -= 22
        c.setStrokeColor(HexColor(RULE))
        c.line(LEFT, top, RIGHT, top)
    return top - 6


def sources(c, block):
    links = re.findall(r"\[([^\]]+)\]\(([^)]+)\)", block)
    if len(links) != 4:
        raise ValueError("Expected four supporting links")
    x = LEFT
    c.setStrokeColor(HexColor(RULE))
    c.line(LEFT, 49, RIGHT, 49)
    c.setFont("VeraBold", 9)
    c.setFillColor(HexColor(TEAL))
    lengths = [pdfmetrics.stringWidth(label, "VeraBold", 9) for label, _ in links]
    gap = (CONTENT - sum(lengths)) / (len(links) - 1)
    if gap < 10:
        raise ValueError("Memo links are too wide")
    for (label, path), length in zip(links, lengths, strict=True):
        target = (MEMO.parent / path).resolve(strict=True).relative_to(ROOT)
        c.drawString(x, 29, label)
        c.linkURL(REPO + target.as_posix(), (x, 26, x + length, 39), thickness=0)
        x += length + gap


def render(markdown):
    pdfmetrics.registerFont(TTFont("Vera", "Vera.ttf"))
    pdfmetrics.registerFont(TTFont("VeraBold", "VeraBd.ttf"))
    pdfmetrics.registerFontFamily("Vera", normal="Vera", bold="VeraBold")
    title, intro, *sections, links = markdown.strip().split("\n\n")
    title = title.removeprefix("# ")
    buffer = BytesIO()
    c = Canvas(buffer, pagesize=A4, invariant=1)
    c.setTitle(title)
    c.setAuthor("RecommendedSystem")
    c.setSubject("Homepage experiment proposal based on H&M transaction history")
    c.setCreator("RecommendedSystem product memo")
    c.setFillColor(HexColor(TEAL))
    c.rect(LEFT, HEIGHT - 33, 18, 3.5, stroke=0, fill=1)
    c.setFont("VeraBold", 9)
    c.drawString(LEFT + 24, HEIGHT - 35, "H&M   /   PRODUCT DECISION")
    c.setFillColor(HexColor(MUTED))
    c.drawRightString(RIGHT, HEIGHT - 35, "HOMEPAGE   /   EXPERIMENT PROPOSAL")
    c.setFillColor(HexColor(INK))
    c.setFont("VeraBold", 22)
    c.drawString(LEFT, HEIGHT - 70, title)
    top = paragraph(c, intro, HEIGHT - 85, intro=True)
    note = False
    for block in sections:
        if block.startswith("## "):
            c.setFillColor(HexColor(TEAL))
            c.setFont("VeraBold", 13.5)
            c.drawString(LEFT, top - 16, block[3:])
            top -= 23
        elif block.startswith("|"):
            top = comparison(c, block, top)
            note = True
        else:
            top = paragraph(c, block, top, note=note)
            note = False
    if top < 49:
        raise ValueError(f"Memo overflows the page by {49 - top:.1f} points")
    sources(c, links)
    c.showPage()
    c.save()
    return buffer.getvalue()


def page_pixels(pdf):
    with pdfium.PdfDocument(pdf) as doc:
        if len(doc) != 1 or any(abs(a - b) > .01 for a, b in zip(doc[0].get_size(), A4, strict=True)):
            raise ValueError("Expected one portrait A4 page")
        return doc[0].render(scale=1.5).to_pil().tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the published memo without writing")
    args = parser.parse_args()
    pdf = render(MEMO.read_text(encoding="utf-8"))
    if args.check:
        if page_pixels(pdf) != page_pixels(PDF.read_bytes()):
            raise ValueError("Published PDF differs from the Markdown memo")
    else:
        PDF.parent.mkdir(parents=True, exist_ok=True)
        PDF.write_bytes(pdf)
    print(PDF)


if __name__ == "__main__":
    main()
