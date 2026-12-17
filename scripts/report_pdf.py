"""Small Markdown-to-PDF renderer for PaveGuard reports and slides.

This is intentionally dependency-light (ReportLab + pypdf) and reuses the
inline-markup conventions of ``scripts/build_proposal_pdf.py``. It supports
headings, paragraphs, bullet/numbered lists, pipes tables, blockquotes and
image lines of the form ``![caption](relative/path.png)``.

The renderer is used only to generate **draft** PDFs; prose must be reviewed
and rewritten by the students before submission.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image as RLImage,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def inline_markup(text: str) -> str:
    text = escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"`([^`]+?)`", r"<font face='Courier' size='9'>\1</font>", text)
    text = re.sub(
        r"\[([^\]\n]+?)\]\(([^)\s]+?)\)",
        r'<link href="\2" color="#1f3f73">\1</link>',
        text,
    )
    return text


class ReportStyles:
    def __init__(self, body_size: float = 11.0, draft: bool = True) -> None:
        leading = body_size * 1.28
        self.body = ParagraphStyle(
            "Body",
            fontName="Times-Roman",
            fontSize=body_size,
            leading=leading,
            alignment=TA_JUSTIFY,
            spaceAfter=body_size * 0.28,
        )
        self.title = ParagraphStyle(
            "Title",
            fontName="Times-Bold",
            fontSize=16,
            leading=19,
            alignment=TA_CENTER,
            spaceAfter=4,
        )
        self.subtitle = ParagraphStyle(
            "Subtitle",
            fontName="Times-Roman",
            fontSize=body_size,
            leading=leading,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#333333"),
            spaceAfter=8,
        )
        self.h2 = ParagraphStyle(
            "H2",
            fontName="Times-Bold",
            fontSize=body_size + 1.0,
            leading=(body_size + 1.0) * 1.2,
            spaceBefore=7,
            spaceAfter=2.5,
            textColor=colors.HexColor("#1d2b24"),
        )
        self.h3 = ParagraphStyle(
            "H3",
            parent=self.body,
            fontName="Times-Bold",
            fontSize=body_size,
            leading=leading,
            spaceBefore=4,
            spaceAfter=1.5,
        )
        self.bullet = ParagraphStyle(
            "Bullet",
            parent=self.body,
            leftIndent=11,
            firstLineIndent=-11,
            spaceAfter=1.2,
        )
        self.ref = ParagraphStyle(
            "Ref",
            parent=self.body,
            fontSize=max(8.2, body_size - 2.0),
            leading=max(10.0, body_size - 0.8) * 1.18,
            leftIndent=14,
            firstLineIndent=-14,
            spaceAfter=1.4,
        )
        self.table = ParagraphStyle(
            "Table",
            fontName="Times-Roman",
            fontSize=7.8,
            leading=9.3,
            alignment=TA_LEFT,
        )
        self.table_head = ParagraphStyle(
            "TableHead",
            parent=self.table,
            fontName="Times-Bold",
        )
        self.caption = ParagraphStyle(
            "Caption",
            fontName="Times-Italic",
            fontSize=8.4,
            leading=10,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#333333"),
            spaceBefore=1.5,
            spaceAfter=5,
        )
        self.quote = ParagraphStyle(
            "Quote",
            parent=self.body,
            leftIndent=10,
            rightIndent=10,
            fontSize=body_size - 0.6,
            textColor=colors.HexColor("#333333"),
        )


def _build_table(lines: Sequence[str], styles: ReportStyles, available_width: float) -> Table:
    rows: list[list[str]] = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells if cell):
            continue
        rows.append(cells)
    if not rows:
        return Spacer(1, 1)
    columns = max(len(row) for row in rows)
    rows = [row + [""] * (columns - len(row)) for row in rows]
    data = [
        [Paragraph(inline_markup(cell), styles.table_head if i == 0 else styles.table)
         for cell in row]
        for i, row in enumerate(rows)
    ]
    # Give longer columns more room based on content length.
    weights = [
        min(4.0, max(1.0, sum(len(row[c]) for row in rows) / max(1, len(rows)) / 14.0))
        for c in range(columns)
    ]
    total_weight = sum(weights)
    col_widths = [available_width * w / total_weight for w in weights]
    table = Table(data, colWidths=col_widths, hAlign="LEFT", repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 1.8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
                ("LEFTPADDING", (0, 0), (-1, -1), 2.6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2.6),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.black),
                ("LINEBELOW", (0, 1), (-1, -2), 0.25, colors.HexColor("#aaaaaa")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef1ec")),
            ]
        )
    )
    return table


def parse_markdown(
    markdown: str,
    styles: ReportStyles,
    available_width: float,
    base_dir: Path = REPO_ROOT,
) -> list:
    flowables: list = []
    lines = markdown.splitlines()
    index = 0
    in_references = False
    while index < len(lines):
        raw = lines[index].rstrip()
        stripped = raw.strip()
        if not stripped:
            index += 1
            continue
        if stripped == "<!-- PAGEBREAK -->":
            flowables.append(PageBreak())
            index += 1
            continue
        if stripped.startswith("# "):
            flowables.append(Paragraph(inline_markup(stripped[2:].strip()), styles.title))
            index += 1
            continue
        if stripped.startswith("## "):
            title = stripped[3:].strip()
            in_references = title.lower().startswith("references")
            flowables.append(Paragraph(inline_markup(title), styles.h2))
            index += 1
            continue
        if stripped.startswith("### "):
            flowables.append(Paragraph(inline_markup(stripped[4:].strip()), styles.h3))
            index += 1
            continue
        image_match = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", stripped)
        if image_match:
            caption, location = image_match.group(1), image_match.group(2)
            image_path = (base_dir / location).resolve()
            if image_path.is_file():
                from PIL import Image as PILImage

                with PILImage.open(image_path) as pil:
                    width_px, height_px = pil.size
                width = min(available_width, 172 * mm)
                height = width * height_px / width_px
                max_height = 120 * mm
                if height > max_height:
                    height = max_height
                    width = height * width_px / height_px
                flowables.append(RLImage(str(image_path), width=width, height=height))
                if caption.strip():
                    flowables.append(Paragraph(inline_markup(caption.strip()), styles.caption))
            else:
                flowables.append(Paragraph(f"[missing figure: {escape(location)}]", styles.caption))
            index += 1
            continue
        if stripped.startswith(">"):
            quote_lines = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                quote_lines.append(lines[index].strip().lstrip(">").strip())
                index += 1
            flowables.append(Paragraph(inline_markup(" ".join(quote_lines)), styles.quote))
            continue
        if stripped.startswith("|"):
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index].strip())
                index += 1
            flowables.append(_build_table(table_lines, styles, available_width))
            flowables.append(Spacer(1, 3))
            continue
        if stripped.startswith(("- ", "* ")):
            while index < len(lines) and lines[index].strip().startswith(("- ", "* ")):
                item = lines[index].strip()[2:].strip()
                flowables.append(Paragraph(f"\u2022&nbsp;&nbsp;{inline_markup(item)}", styles.bullet))
                index += 1
            continue
        if re.match(r"^\d+\.\s", stripped):
            while index < len(lines):
                match = re.match(r"^(\d+)\.\s+(.*)$", lines[index].strip())
                if not match:
                    break
                flowables.append(
                    Paragraph(f"{match.group(1)}.&nbsp;&nbsp;{inline_markup(match.group(2))}", styles.bullet)
                )
                index += 1
            continue
        paragraph_lines = [stripped]
        index += 1
        while index < len(lines):
            nxt = lines[index].strip()
            if not nxt or nxt.startswith(("#", "|", "- ", "* ", ">", "![")) or re.match(r"^\d+\.\s", nxt) or nxt == "<!-- PAGEBREAK -->":
                break
            paragraph_lines.append(nxt)
            index += 1
        style = styles.ref if in_references else styles.body
        flowables.append(Paragraph(inline_markup(" ".join(paragraph_lines)), style))
    return flowables


def render_markdown_pdf(
    markdown: str,
    output_path: Path,
    *,
    title: str,
    author: str,
    body_size: float = 11.0,
    margin_mm: float = 18.0,
    max_pages: int | None = None,
    draft_label: str | None = "DRAFT — student review and rewrite required before submission",
    base_dir: Path = REPO_ROOT,
) -> int:
    """Render Markdown to A4 PDF, verify page count, return number of pages."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    page = A4
    margin = margin_mm * mm
    available_width = page[0] - 2 * margin
    styles = ReportStyles(body_size=body_size)

    def footer(canvas: pdfcanvas.Canvas, doc: object) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 7.4)
        canvas.setFillColor(colors.HexColor("#555555"))
        if draft_label:
            canvas.drawString(margin, 8 * mm, draft_label[:100])
        canvas.drawRightString(page[0] - margin, 8 * mm, f"Page {doc.page}")
        canvas.restoreState()

    frame = Frame(margin, margin + 3 * mm, available_width, page[1] - 2 * margin - 3 * mm, id="main",
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc = BaseDocTemplate(
        str(output_path),
        pagesize=page,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=margin,
        bottomMargin=margin + 3 * mm,
        title=title,
        author=author,
        subject="PaveGuard classification report (draft)",
    )
    doc.addPageTemplates([PageTemplate(id="single", frames=[frame], onPage=footer)])
    flowables = parse_markdown(markdown, styles, available_width, base_dir=base_dir)
    doc.build(flowables)

    from pypdf import PdfReader

    pages = len(PdfReader(str(output_path)).pages)
    if max_pages is not None and pages > max_pages:
        raise RuntimeError(f"{output_path.name} has {pages} pages, exceeds limit {max_pages}")
    return pages


def render_slides_pdf(
    slides: Sequence[dict[str, object]],
    output_path: Path,
    *,
    title: str,
    author: str,
) -> int:
    """Render simple 16:9 landscape slides with ReportLab canvas.

    Each slide dict has ``title`` (str), optional ``bullets`` (list[str]),
    optional ``image`` (path) and optional ``note`` (str).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    page_width, page_height = landscape(A4)
    c = pdfcanvas.Canvas(str(output_path), pagesize=(page_width, page_height))
    c.setTitle(title)
    c.setAuthor(author)
    margin = 16 * mm
    for number, slide in enumerate(slides, 1):
        c.setFillColor(colors.HexColor("#F5F1E9"))
        c.rect(0, 0, page_width, page_height, stroke=0, fill=1)
        c.setFillColor(colors.HexColor("#253C35"))
        c.rect(0, page_height - 26 * mm, page_width, 26 * mm, stroke=0, fill=1)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 19)
        c.drawString(margin, page_height - 17 * mm, str(slide.get("title", ""))[:95])
        c.setFont("Helvetica", 8.5)
        c.setFillColor(colors.HexColor("#6b756f"))
        c.drawString(margin, 8 * mm, f"{title} — DRAFT slides (student review required)")
        c.drawRightString(page_width - margin, 8 * mm, f"{number}/{len(slides)}")

        top = page_height - 34 * mm
        image_path = slide.get("image")
        bullets = list(slide.get("bullets", []))
        if image_path and Path(str(image_path)).is_file():
            usable_width = page_width - 2 * margin
            text_width = usable_width * 0.44
            image_width = usable_width * 0.52
            # Draw bullets on the left.
            c.setFillColor(colors.HexColor("#292E2C"))
            c.setFont("Helvetica", 12.2)
            y = top
            for bullet in bullets[:9]:
                lines = _wrap(str(bullet), 56)
                for line_index, line in enumerate(lines):
                    prefix = "• " if line_index == 0 else "   "
                    c.drawString(margin, y, prefix + line)
                    y -= 15.5
                y -= 3
            # Draw image on the right, preserving aspect ratio.
            from PIL import Image as PILImage

            with PILImage.open(str(image_path)) as pil:
                w_px, h_px = pil.size
            scale = min(image_width / w_px, (top - 12 * mm) / h_px)
            draw_w, draw_h = w_px * scale, h_px * scale
            c.drawImage(str(image_path), page_width - margin - draw_w, top - draw_h, draw_w, draw_h,
                        preserveAspectRatio=True, mask="auto")
        else:
            c.setFillColor(colors.HexColor("#292E2C"))
            y = top
            for bullet in bullets[:12]:
                lines = _wrap(str(bullet), 105)
                for line_index, line in enumerate(lines):
                    prefix = "• " if line_index == 0 else "   "
                    c.setFont("Helvetica-Bold" if bullet.endswith(":") and line_index == 0 else "Helvetica", 14 if bullet.endswith(":") else 12.8)
                    c.drawString(margin, y, prefix + line)
                    y -= 18.5
                y -= 4
            if slide.get("body"):
                c.setFont("Helvetica", 13)
                c.setFillColor(colors.HexColor("#292E2C"))
                y -= 4
                for line in _wrap(str(slide["body"]), 105):
                    c.drawString(margin, y, line)
                    y -= 18
        note = slide.get("note")
        if note:
            c.setFont("Helvetica-Oblique", 9.2)
            c.setFillColor(colors.HexColor("#5a5f5c"))
            c.drawString(margin, 15 * mm, str(note)[:150])
        c.showPage()
    c.save()
    from pypdf import PdfReader

    return len(PdfReader(str(output_path)).pages)


def _wrap(text: str, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else current + " " + word
        if len(candidate) <= width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]
