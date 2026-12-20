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
from reportlab.pdfbase.pdfmetrics import stringWidth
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


def _distribute(needed: Sequence[float], avail: float) -> list[float]:
    """Water-fill column widths so their sum equals ``avail``.

    Columns that fit within their fair share get exactly what they need; the
    remaining (wider) columns split the rest equally.
    """
    n = len(needed)
    widths = [0.0] * n
    order = sorted(range(n), key=lambda i: needed[i])
    remaining = avail
    count = n
    for pos, i in enumerate(order):
        if count <= 0:
            break
        fair = remaining / count
        if needed[i] <= fair:
            widths[i] = needed[i]
            remaining -= needed[i]
            count -= 1
        else:
            share = remaining / count
            for j in order[pos:]:
                widths[j] = share
            return widths
    if n > 0 and remaining > 0:
        extra = remaining / n
        for i in range(n):
            widths[i] += extra
    return widths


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
    # Distribute width by measured content: narrow columns get exactly what
    # they need, the rest share the remainder equally, so wide numeric cells
    # stay on one line while long headers wrap cleanly at spaces instead of
    # breaking mid-token. Dense tables that cannot fit at the default size
    # shrink a step at a time until every column's content fits.
    pad = 6.4  # LEFT + RIGHT cell padding plus a small safety margin

    def measure(size: float) -> list[float]:
        needed: list[float] = []
        for c in range(columns):
            widest = 0.0
            for i, row in enumerate(rows):
                plain = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", row[c])
                plain = plain.replace("**", "").replace("`", "").replace("*", "")
                font = "Times-Bold" if i == 0 else "Times-Roman"
                widest = max(widest, stringWidth(plain, font, size))
            needed.append(widest + pad)
        return needed

    table_size = 7.8
    needed = measure(table_size)
    if sum(needed) > available_width:
        for candidate in (7.4, 7.0, 6.6):
            trial = measure(candidate)
            if sum(trial) <= available_width:
                table_size, needed = candidate, trial
                break
        else:
            table_size, needed = 6.6, measure(6.6)
    cell_style = styles.table
    head_style = styles.table_head
    if table_size != 7.8:
        cell_style = ParagraphStyle(
            "TableDense", parent=styles.table, fontSize=table_size, leading=table_size * 1.19
        )
        head_style = ParagraphStyle(
            "TableHeadDense", parent=styles.table_head, fontSize=table_size, leading=table_size * 1.19
        )
    col_widths = _distribute(needed, available_width)
    data = [
        [Paragraph(inline_markup(cell), head_style if i == 0 else cell_style)
         for cell in row]
        for i, row in enumerate(rows)
    ]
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


def _segments(text: str) -> list[tuple[str, bool]]:
    """Split ``**bold**`` markup into (text, is_bold) segments."""
    segments: list[tuple[str, bool]] = []
    bold = False
    for chunk in str(text).split("**"):
        if chunk:
            segments.append((chunk, bold))
        bold = not bold
    return segments or [(str(text), False)]


def _wrap_segments(
    c: pdfcanvas.Canvas, segments: Sequence[tuple[str, bool]], width: float, size: float
) -> list[list[tuple[str, bool]]]:
    """Greedy word wrap that tracks per-word boldness (width in points)."""
    words: list[tuple[str, bool]] = []
    for text, bold in segments:
        for word in text.split():
            words.append((word, bold))
    lines: list[list[tuple[str, bool]]] = []
    current: list[tuple[str, bool]] = []
    current_width = 0.0
    space = c.stringWidth(" ", "Helvetica", size)
    for word, bold in words:
        font = "Helvetica-Bold" if bold else "Helvetica"
        word_width = c.stringWidth(word, font, size)
        extra = word_width if not current else word_width + space
        if current and current_width + extra > width:
            lines.append(current)
            current = [(word, bold)]
            current_width = word_width
        else:
            current.append((word, bold))
            current_width += extra
    if current:
        lines.append(current)
    return lines or [[]]


def _draw_line(c: pdfcanvas.Canvas, x: float, y: float, line: Sequence[tuple[str, bool]], size: float) -> None:
    cursor = x
    space = c.stringWidth(" ", "Helvetica", size)
    for word, bold in line:
        font = "Helvetica-Bold" if bold else "Helvetica"
        c.setFont(font, size)
        c.drawString(cursor, y, word)
        cursor += c.stringWidth(word, font, size) + space


def _draw_rich_bullets(
    c: pdfcanvas.Canvas,
    bullets: Sequence[str],
    x: float,
    y: float,
    width: float,
    size: float,
    line_height: float,
    gap: float,
    max_bullets: int,
) -> float:
    """Draw bullets with ``**lead**`` bold lead-ins; returns the final y."""
    c.setFillColor(colors.HexColor("#292E2C"))
    for bullet in list(bullets)[:max_bullets]:
        lines = _wrap_segments(c, _segments(str(bullet)), width, size)
        for line_index, line in enumerate(lines):
            if line_index == 0:
                line = [("• ", False)] + list(line)
            _draw_line(c, x, y, line, size)
            y -= line_height
        y -= gap
    return y


def render_slides_pdf(
    slides: Sequence[dict[str, object]],
    output_path: Path,
    *,
    title: str,
    author: str,
) -> int:
    """Render simple 16:9 landscape slides with ReportLab canvas.

    Each slide dict has ``title`` (str), optional ``kicker`` (small label in
    the header band), optional ``bullets`` (list[str], ``**lead**`` markup for
    bold lead-ins), optional ``image`` (path) and optional ``note`` (str).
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
        kicker = str(slide.get("kicker", "")).upper()
        if kicker:
            c.setFont("Helvetica-Bold", 8)
            c.setFillColor(colors.HexColor("#C9AE8B"))
            c.drawString(margin, page_height - 9.5 * mm, kicker)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 19)
        c.drawString(margin, page_height - 18.5 * mm, str(slide.get("title", ""))[:95])
        c.setFont("Helvetica", 8.5)
        c.setFillColor(colors.HexColor("#565f5a"))
        c.drawString(margin, 8 * mm, f"{title} — DRAFT slides (student review required)")
        c.drawRightString(page_width - margin, 8 * mm, f"{number}/{len(slides)}")

        top = page_height - 34 * mm
        image_path = slide.get("image")
        bullets = list(slide.get("bullets", []))
        if image_path and Path(str(image_path)).is_file():
            usable_width = page_width - 2 * margin
            text_width = usable_width * 0.44
            image_width = usable_width * 0.52
            _draw_rich_bullets(c, bullets, margin, top, text_width, 12.2, 15.5, 4.0, 9)
            # Draw the image on the right, preserving aspect ratio.
            from PIL import Image as PILImage

            with PILImage.open(str(image_path)) as pil:
                w_px, h_px = pil.size
            scale = min(image_width / w_px, (top - 12 * mm) / h_px)
            draw_w, draw_h = w_px * scale, h_px * scale
            c.drawImage(str(image_path), page_width - margin - draw_w, top - draw_h, draw_w, draw_h,
                        preserveAspectRatio=True, mask="auto")
        else:
            usable_width = page_width - 2 * margin
            _draw_rich_bullets(c, bullets, margin, top, usable_width, 12.8, 18.5, 4.0, 9)
            if slide.get("body"):
                c.setFont("Helvetica", 13)
                c.setFillColor(colors.HexColor("#292E2C"))
                y = top - 4
                for line in _wrap(str(slide["body"]), 105):
                    c.drawString(margin, y, line)
                    y -= 18
        note = slide.get("note")
        if note:
            c.setFont("Helvetica-Oblique", 9.2)
            c.setFillColor(colors.HexColor("#5a5f5c"))
            c.drawString(margin, 15 * mm, str(note)[:220])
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
