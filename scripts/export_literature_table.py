"""Export the verified literature table to Excel (.xlsx) and Word (.docx).

The course brief's submission checklist asks for the literature table in
**"Excel or Word"** format. The source of truth is the Markdown file
``reports/research/literature-table.md``; this script parses its summary
table and writes both spreadsheet and document versions, so the three
artefacts can never drift apart.

Usage
-----
    python scripts/export_literature_table.py

Outputs
-------
    reports/research/literature-table.xlsx
    reports/research/literature-table.docx
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

SOURCE = REPO_ROOT / "reports" / "research" / "literature-table.md"
XLSX_OUTPUT = REPO_ROOT / "reports" / "research" / "literature-table.xlsx"
DOCX_OUTPUT = REPO_ROOT / "reports" / "research" / "literature-table.docx"

#: Column headings of the summary table, in order.
COLUMNS: tuple[str, ...] = (
    "#",
    "Paper and IEEE citation",
    "Year",
    "Method",
    "Dataset",
    "Best reported result",
    "Limitations (as stated / as verified)",
    "Relevance to PaveGuard",
    "DOI / source URL",
)

#: Markdown emphasis to strip from the exported plain-text cells.
_EMPHASIS = (
    (re.compile(r"\*\*(.+?)\*\*"), r"\1"),
    (re.compile(r"(?<!\*)\*([^*]+?)\*(?!\*)"), r"\1"),
    (re.compile(r"`([^`]+?)`"), r"\1"),
    (re.compile(r"\[([^\]]+?)\]\(([^)\s]+?)\)"), r"\1 (\2)"),
)


def strip_markdown(text: str) -> str:
    """Remove Markdown emphasis and links, keeping the readable text."""
    for pattern, replacement in _EMPHASIS:
        text = pattern.sub(replacement, text)
    return text.replace("  ", " ").strip()


def split_row(line: str) -> list[str]:
    """Split one Markdown table row into its cells."""
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def is_separator(cells: list[str]) -> bool:
    """True when the cells form a Markdown table separator row."""
    return bool(cells) and all(
        re.fullmatch(r":?-{2,}:?", cell) for cell in cells if cell
    )


def parse_table(markdown: str) -> list[list[str]]:
    """Extract the summary table from the literature Markdown.

    Returns a list of rows, each a list of plain-text cells. The first row is
    the header row.
    """
    lines = markdown.splitlines()
    rows: list[list[str]] = []
    in_table = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|"):
            cells = split_row(stripped)
            if is_separator(cells):
                continue
            rows.append([strip_markdown(cell) for cell in cells])
            in_table = True
            continue
        if in_table and stripped and not stripped.startswith("|"):
            # The table ended. The first collected row is the header; stop as
            # soon as we hit real prose.
            break

    if not rows:
        raise ValueError(f"No Markdown table found in {SOURCE}")

    header = rows[0]
    if header != list(COLUMNS):
        raise ValueError(
            f"Unexpected table header: {header} — expected {list(COLUMNS)}"
        )
    if any(len(row) != len(COLUMNS) for row in rows):
        raise ValueError("Every literature row must have the same number of columns.")
    return rows


def write_xlsx(rows: list[list[str]], path: Path) -> Path:
    """Write the table to an Excel workbook with a frozen header row."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Literature table"

    header_fill = PatternFill("solid", fgColor="253C35")
    header_font = Font(color="FFFFFF", bold=True, size=11)

    for column_index, heading in enumerate(COLUMNS, start=1):
        cell = sheet.cell(row=1, column=column_index, value=heading)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(vertical="center", wrap_text=True)

    for row_index, row in enumerate(rows[1:], start=2):
        for column_index, value in enumerate(row[: len(COLUMNS)], start=1):
            cell = sheet.cell(row=row_index, column=column_index, value=value)
            cell.alignment = Alignment(vertical="top", wrap_text=True)

    widths = (6, 58, 8, 34, 34, 40, 52, 52, 40)
    for column_index, width in enumerate(widths, start=1):
        sheet.column_dimensions[get_column_letter(column_index)].width = width

    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}{len(rows)}"

    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
    return path


def write_docx(rows: list[list[str]], path: Path) -> Path:
    """Write the table to a Word document in landscape orientation."""
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor

    document = Document()

    section = document.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = section.page_height, section.page_width
    for margin in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(section, margin, Inches(0.5))

    title = document.add_heading("PaveGuard — Verified Literature Table (2024–2026)", level=1)
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT

    note = document.add_paragraph()
    note.add_run(
        "Course: AI335L / CS455L — Week 1. Every row was verified against the "
        "Crossref REST API and the OpenAlex API; records that could not be "
        "confirmed are listed as rejected in the Markdown source and are not "
        "included here."
    )
    note.runs[0].font.size = Pt(9)

    table = document.add_table(rows=1, cols=len(COLUMNS))
    table.style = "Table Grid"

    header_cells = table.rows[0].cells
    for index, heading in enumerate(COLUMNS):
        header_cells[index].text = ""
        run = header_cells[index].paragraphs[0].add_run(heading)
        run.bold = True
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor(0x25, 0x3C, 0x35)

    for row in rows[1:]:
        cells = table.add_row().cells
        for index, value in enumerate(row[: len(COLUMNS)]):
            cells[index].text = ""
            run = cells[index].paragraphs[0].add_run(value)
            run.font.size = Pt(8)

    path.parent.mkdir(parents=True, exist_ok=True)
    document.save(path)
    return path


def main() -> int:
    if not SOURCE.exists():
        print(f"Source not found: {SOURCE}", file=sys.stderr)
        return 1

    rows = parse_table(SOURCE.read_text(encoding="utf-8"))
    paper_rows = [row for row in rows[1:] if row and row[0].isdigit()]
    print(f"Parsed {len(paper_rows)} paper rows from {SOURCE.name}")

    xlsx = write_xlsx(rows, XLSX_OUTPUT)
    print(f"Wrote {xlsx}")
    docx = write_docx(rows, DOCX_OUTPUT)
    print(f"Wrote {docx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
