"""Create the final typeset PDF from report.md using ReportLab."""

from __future__ import annotations

import html
import re
import argparse
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).parent
SOURCE = ROOT / "report.md"
OUTPUT = ROOT / "report.pdf"


def prepare_inline(text: str) -> str:
    links: list[tuple[str, str]] = []

    def preserve_link(match: re.Match[str]) -> str:
        links.append((match.group(1), match.group(2)))
        return f"@@LINK{len(links) - 1}@@"

    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", preserve_link, text)
    text = escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    text = text.replace("`", "")
    for index, (label, url) in enumerate(links):
        token = f"@@LINK{index}@@"
        markup = f'<link href="{html.escape(url, quote=True)}" color="#1F4E79"><u>{escape(label)}</u></link>'
        text = text.replace(token, markup)
    return text


def math_text(text: str, french=False) -> str:
    if "Q_{t+1}" in text:
        return "Q_new(s, a) = Q(s, a) + alpha [r + gamma max_a' Q(s', a') − Q(s, a)]"
    if "F(s,s')" in text:
        bridge = "avec" if french else "with"
        return f"F(s, s′) = γ Φ(s′) − Φ(s), {bridge} Φ(s) = −0,10 d_bord(k_B) − 0,05 d_R(k_W, k_B)" if french else f"F(s, s′) = γ Φ(s′) − Φ(s), {bridge} Φ(s) = −0.10 d_edge(k_B) − 0.05 d_K(k_W, k_B)"
    if "s=(k_W" in text:
        return "s = (k_W, q_W, k_B)"
    replacements = {
        r"\times": "×",
        r"\gamma": "γ",
        r"\alpha": "α",
        r"\Phi": "Φ",
        r"\max": "max",
        r"\in": "∈",
        r"\mid": "|",
        r"\ldots": "…",
        r"\,": " ",
        r"\;": " ",
        "_{t+1}": "ₜ₊₁",
        "_{t}": "ₜ",
        "_{W}": "W",
        "_{B}": "B",
        "_{edge}": "edge",
        "_{K}": "K",
        "a'": "a′",
        "s'": "s′",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = re.sub(r"_\{([^}]+)\}", r"\1", text)
    text = text.replace("_", "")
    text = text.replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    text = text.replace("\\left", "").replace("\\right", "").replace("\\", "")
    return text.strip()


def header_footer(canvas, doc, french=False):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D9E1EA"))
    canvas.setLineWidth(0.5)
    canvas.line(doc.leftMargin, letter[1] - 0.48 * inch, letter[0] - doc.rightMargin, letter[1] - 0.48 * inch)
    canvas.setFont("Times", 8.5)
    canvas.setFillColor(colors.HexColor("#526273"))
    label = "Projet 15 RL1a  |  Expérience Q-learning KQK" if french else "Project 15 RL1a  |  KQK Q-learning experiment"
    canvas.drawString(doc.leftMargin, letter[1] - 0.37 * inch, label)
    canvas.line(doc.leftMargin, 0.48 * inch, letter[0] - doc.rightMargin, 0.48 * inch)
    canvas.drawRightString(letter[0] - doc.rightMargin, 0.31 * inch, f"Page {doc.page}")
    canvas.restoreState()


def main(source=SOURCE, output=OUTPUT, french=False) -> None:
    pdfmetrics.registerFont(TTFont("Times", r"C:\Windows\Fonts\times.ttf"))
    pdfmetrics.registerFont(TTFont("Times-Bold", r"C:\Windows\Fonts\timesbd.ttf"))
    pdfmetrics.registerFont(TTFont("Times-Italic", r"C:\Windows\Fonts\timesi.ttf"))
    pdfmetrics.registerFont(TTFont("Times-BoldItalic", r"C:\Windows\Fonts\timesbi.ttf"))
    pdfmetrics.registerFontFamily("Times", normal="Times", bold="Times-Bold", italic="Times-Italic", boldItalic="Times-BoldItalic")

    styles = getSampleStyleSheet()
    body = ParagraphStyle(
        "BodyReport", parent=styles["BodyText"], fontName="Times", fontSize=11,
        leading=14.2, spaceAfter=5.5, alignment=TA_LEFT, textColor=colors.HexColor("#20262D"),
    )
    title = ParagraphStyle(
        "ReportTitle", parent=body, fontName="Times-Bold", fontSize=19, leading=23,
        textColor=colors.HexColor("#1F4E79"), spaceAfter=8,
    )
    metadata = ParagraphStyle(
        "Metadata", parent=body, fontSize=9.6, leading=12, spaceAfter=3,
        textColor=colors.HexColor("#4E5965"),
    )
    h1 = ParagraphStyle(
        "Heading1Report", parent=body, fontName="Times-Bold", fontSize=14, leading=17,
        textColor=colors.HexColor("#1F4E79"), spaceBefore=9, spaceAfter=4, keepWithNext=True,
    )
    h2 = ParagraphStyle(
        "Heading2Report", parent=body, fontName="Times-Bold", fontSize=11.6, leading=14,
        textColor=colors.HexColor("#294F72"), spaceBefore=6, spaceAfter=3, keepWithNext=True,
    )
    formula = ParagraphStyle(
        "Formula", parent=body, fontName="Times", fontSize=10.4, leading=14,
        alignment=TA_CENTER, leftIndent=12, rightIndent=12, spaceBefore=3, spaceAfter=7,
    )
    table_cell = ParagraphStyle("TableCell", parent=body, fontSize=8.6, leading=10.4, spaceAfter=0)
    table_head = ParagraphStyle("TableHead", parent=table_cell, fontName="Times-Bold", textColor=colors.white)

    document = SimpleDocTemplate(
        str(output), pagesize=letter, leftMargin=0.82 * inch, rightMargin=0.82 * inch,
        topMargin=0.68 * inch, bottomMargin=0.68 * inch,
        title="Q-learning tabulaire pour la finale roi et dame contre roi" if french else "Tabular Q-learning for the King and Queen versus King Chess Endgame",
        author="Zakaria and Abdrahim",
        subject="Project 15 RL1a experimental report",
    )
    lines = source.read_text(encoding="utf-8").splitlines()
    story = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("\\["):
            parts = [line]
            i += 1
            while i < len(lines) and "\\]" not in lines[i]:
                parts.append(lines[i].strip())
                i += 1
            if i < len(lines):
                parts.append(lines[i].strip())
            story.append(Paragraph(escape(math_text(" ".join(parts), french)), formula))
            i += 1
            continue
        if line.startswith("|"):
            raw_rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                raw_rows.append(lines[i].strip())
                i += 1
            split_rows = [[cell.strip() for cell in row.strip("|").split("|")] for row in raw_rows]
            values = [split_rows[0], *split_rows[2:]]
            data = [[Paragraph(prepare_inline(cell), table_head) for cell in values[0]]]
            data += [[Paragraph(prepare_inline(cell), table_cell) for cell in row] for row in values[1:]]
            widths = [document.width / len(values[0])] * len(values[0])
            if len(values[0]) == 3:
                widths = [1.32 * inch, 1.12 * inch, document.width - 2.44 * inch]
            elif len(values[0]) == 6:
                widths = [1.36 * inch, 0.96 * inch, 1.18 * inch, 1.18 * inch, 0.92 * inch, 1.18 * inch]
            table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D4DCE5")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                *[("BACKGROUND", (0, row), (-1, row), colors.HexColor("#EEF3F8")) for row in range(2, len(data), 2)],
            ]))
            story.extend([Spacer(1, 3), table, Spacer(1, 5)])
            continue
        if line.startswith("# "):
            story.append(Paragraph(prepare_inline(line[2:]), title))
        elif line.startswith("## "):
            story.append(Paragraph(prepare_inline(line[3:]), h1))
        elif line.startswith("### "):
            story.append(Paragraph(prepare_inline(line[4:]), h2))
        else:
            content = re.sub(r"\\\((.*?)\\\)", lambda m: math_text(m.group(1), french), line)
            paragraph = Paragraph(prepare_inline(content), body)
            if line.startswith("**") and line.endswith("**"):
                story.append(Paragraph(prepare_inline(content), metadata))
            else:
                story.append(paragraph)
        i += 1

    document.build(story, onFirstPage=lambda canvas, doc: header_footer(canvas, doc, french), onLaterPages=lambda canvas, doc: header_footer(canvas, doc, french))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--french", action="store_true")
    arguments = parser.parse_args()
    main(arguments.source, arguments.output, arguments.french)
