"""Build ``reports/proposal.pdf`` from ``reports/proposal.md``.

The course brief caps the proposal at two pages, so this renderer uses a
compact two-column layout in the style of an IEEE conference paper and
fails loudly if the output exceeds the page budget.

Usage
-----
    python scripts/build_proposal_pdf.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / "reports" / "proposal.md"
OUTPUT = REPO_ROOT / "reports" / "proposal.pdf"

PAGE = A4
MARGIN = 14 * mm
COLUMN_GAP = 6 * mm

TITLE_STYLE = ParagraphStyle(
    "Title",
    fontName="Times-Bold",
    fontSize=13.5,
    leading=15.5,
    alignment=TA_CENTER,
    spaceAfter=4,
)
SUBTITLE_STYLE = ParagraphStyle(
    "Subtitle",
    fontName="Times-Italic",
    fontSize=9,
    leading=11,
    alignment=TA_CENTER,
    textColor=colors.HexColor("#333333"),
    spaceAfter=5,
)
H2_STYLE = ParagraphStyle(
    "H2",
    fontName="Times-Bold",
    fontSize=9.5,
    leading=11.5,
    spaceBefore=5,
    spaceAfter=2,
    textColor=colors.black,
)
BODY_STYLE = ParagraphStyle(
    "Body",
    fontName="Times-Roman",
    fontSize=8.4,
    leading=10.3,
    alignment=TA_JUSTIFY,
    spaceAfter=2.5,
)
BULLET_STYLE = ParagraphStyle(
    "Bullet",
    parent=BODY_STYLE,
    leftIndent=8,
    firstLineIndent=-8,
    spaceAfter=1.5,
)
REF_STYLE = ParagraphStyle(
    "Ref",
    parent=BODY_STYLE,
    fontSize=7.6,
    leading=9.2,
    leftIndent=11,
    firstLineIndent=-11,
    spaceAfter=1.2,
)
TABLE_STYLE = ParagraphStyle(
    "TableCell",
    fontName="Times-Roman",
    fontSize=7.6,
    leading=9.0,
)
TABLE_HEAD_STYLE = ParagraphStyle(
    "TableHead",
    fontName="Times-Bold",
    fontSize=7.6,
    leading=9.0,
)


def inline_markup(text: str) -> str:
    """Convert a small subset of Markdown inline syntax to ReportLab markup.

    The source text is escaped **first**, so that any ampersand, angle
    bracket or greater-than sign in the Markdown is rendered literally
    instead of being interpreted as ReportLab/XML markup. The
    Markdown-to-markup substitutions below then insert the only tags that
    reach the renderer.
    """
    text = escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"`([^`]+?)`", r"<font face='Courier'>\1</font>", text)
    # Markdown links become real ReportLab hyperlinks. The URL was escaped
    # with the rest of the text, so it is already safe to place in an
    # attribute.
    text = re.sub(
        r"\[([^\]\n]+?)\]\(([^)\s]+?)\)",
        r'<link href="\2" color="blue">\1</link>',
        text,
    )
    return text


def parse_markdown(markdown: str) -> list:
    """Convert the proposal Markdown into ReportLab flowables."""
    flowables: list = []
    lines = markdown.splitlines()
    index = 0
    in_references = False

    while index < len(lines):
        line = lines[index].rstrip()
        stripped = line.strip()

        if not stripped:
            index += 1
            continue

        if stripped.startswith("# "):
            flowables.append(Paragraph(inline_markup(stripped[2:].strip()), TITLE_STYLE))
            in_references = False
            index += 1
            continue

        if stripped.startswith("## "):
            title = stripped[3:].strip()
            in_references = "references" in title.lower()
            heading = Paragraph(inline_markup(title), H2_STYLE)
            index += 1

            # A heading immediately followed by a table must not be separated
            # from it by a column break, so the two are kept together.
            lookahead = index
            while lookahead < len(lines) and not lines[lookahead].strip():
                lookahead += 1
            if lookahead < len(lines) and lines[lookahead].strip().startswith("|"):
                table_lines: list[str] = []
                cursor = lookahead
                while cursor < len(lines) and lines[cursor].strip().startswith("|"):
                    table_lines.append(lines[cursor].strip())
                    cursor += 1
                flowables.append(
                    KeepTogether([heading, _build_table(table_lines)])
                )
                index = cursor
                continue

            flowables.append(heading)
            continue

        if stripped.startswith("### "):
            flowables.append(
                Paragraph(inline_markup(stripped[4:].strip()), ParagraphStyle(
                    "H3", parent=BODY_STYLE, fontName="Times-Bold", spaceBefore=3, spaceAfter=1.5
                ))
            )
            index += 1
            continue

        # Table block
        if stripped.startswith("|"):
            table_lines: list[str] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index].strip())
                index += 1
            flowables.append(_build_table(table_lines))
            continue

        # Bullet list
        if stripped.startswith(("- ", "* ")):
            items: list[str] = []
            while index < len(lines):
                candidate = lines[index].strip()
                if not candidate.startswith(("- ", "* ")):
                    break
                items.append(candidate[2:].strip())
                index += 1
            for item in items:
                flowables.append(
                    Paragraph(f"\u2022&nbsp;&nbsp;{inline_markup(item)}", BULLET_STYLE)
                )
            continue

        # Ordered list
        if re.match(r"^\d+\.\s", stripped):
            items = []
            while index < len(lines):
                candidate = lines[index].strip()
                match = re.match(r"^(\d+)\.\s+(.*)$", candidate)
                if not match:
                    break
                items.append((match.group(1), match.group(2)))
                index += 1
            for number, item in items:
                flowables.append(
                    Paragraph(f"{number}.&nbsp;&nbsp;{inline_markup(item)}", BULLET_STYLE)
                )
            continue

        # Paragraph (may span several lines)
        paragraph_lines = [stripped]
        index += 1
        while index < len(lines):
            nxt = lines[index].strip()
            if (
                not nxt
                or nxt.startswith(("#", "|", "- ", "* "))
                or re.match(r"^\d+\.\s", nxt)
            ):
                break
            paragraph_lines.append(nxt)
            index += 1
        text = " ".join(paragraph_lines)
        style = REF_STYLE if in_references else BODY_STYLE
        flowables.append(Paragraph(inline_markup(text), style))

    return flowables


def _build_table(table_lines: list[str]) -> Table:
    rows: list[list[str]] = []
    for line in table_lines:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells if cell):
            continue
        rows.append(cells)

    if not rows:
        return Spacer(1, 1)

    column_count = max(len(row) for row in rows)
    normalised = [row + [""] * (column_count - len(row)) for row in rows]

    header = [Paragraph(inline_markup(cell), TABLE_HEAD_STYLE) for cell in normalised[0]]
    body = [
        [Paragraph(inline_markup(cell), TABLE_STYLE) for cell in row] for row in normalised[1:]
    ]

    table = Table([header, *body], hAlign="LEFT", repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.black),
                ("LINEBELOW", (0, 0), (-1, -2), 0.25, colors.HexColor("#999999")),
            ]
        )
    )
    return KeepTogether(table)


def _footer(canvas: pdfcanvas.Canvas, doc: object) -> None:
    """DRAFT marker and page number on every proposal page."""
    canvas.saveState()
    canvas.setFont("Times-Roman", 7.5)
    canvas.setFillColor(colors.HexColor("#565f5a"))
    canvas.drawString(MARGIN, 7 * mm, "PaveGuard proposal — DRAFT (student review and rewrite required)")
    canvas.drawRightString(PAGE[0] - MARGIN, 7 * mm, f"Page {canvas.getPageNumber()}")
    canvas.restoreState()


def build_pdf() -> Path:
    markdown = SOURCE.read_text(encoding="utf-8")
    flowables = parse_markdown(markdown)

    frame_width = (PAGE[0] - 2 * MARGIN - COLUMN_GAP) / 2
    frames = [
        Frame(
            MARGIN,
            MARGIN,
            frame_width,
            PAGE[1] - 2 * MARGIN,
            id="left",
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        ),
        Frame(
            MARGIN + frame_width + COLUMN_GAP,
            MARGIN,
            frame_width,
            PAGE[1] - 2 * MARGIN,
            id="right",
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        ),
    ]

    doc = BaseDocTemplate(
        str(OUTPUT),
        pagesize=PAGE,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=MARGIN,
        title="PaveGuard — Week 1 Proposal",
        author="PaveGuard team",
        subject="Week 1 research proposal (AI335L / CS455L)",
    )
    doc.addPageTemplates([PageTemplate(id="two-column", frames=frames, onPage=_footer)])
    doc.build(flowables)
    return OUTPUT


def main() -> int:
    if not SOURCE.exists():
        print(f"Source not found: {SOURCE}", file=sys.stderr)
        return 1
    output = build_pdf()
    try:
        from pypdf import PdfReader

        pages = len(PdfReader(str(output)).pages)
    except ImportError:
        print(
            "ERROR: pypdf is not installed, so the 2-page limit cannot be verified.",
            file=sys.stderr,
        )
        return 1
    print(f"Wrote {output} ({pages} page(s))")
    if pages > 2:
        print("ERROR: proposal exceeds the 2-page limit", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
