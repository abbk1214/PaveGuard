"""Build the AI335 CCP presentation (``.pptx``) from verified saved artefacts.

The slide *content* is reused from :func:`build_reports.build_slides`, which
reads the committed experiment files (``comparison.json``, per-run
``metrics.json``, the classification index and the committed sample images).
Nothing here invents a number: every metric on a slide comes from those saved
artefacts.

Three additions are made on top of the shared slide content so the deck covers
the full CCP brief inside the official **8-slide cap**:

* slide 1 gains an explicit **objectives** bullet,
* slide 4 gains the **frozen preprocessing** bullet
  (decode -> bilinear 128 -> float32 [0, 255]),
* slide 8 gains a compact **references** block with verifiable DOIs.

The same script can render a PNG preview of the *actual* saved ``.pptx`` by
reading it back with ``python-pptx`` (``--preview DIR``), which is what the
visual QA uses — it inspects the real artefact rather than a mock-up.

Usage::

    python scripts/build_ccp_pptx.py
    python scripts/build_ccp_pptx.py --preview /tmp/opencode/pptx_preview
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Emu, Inches, Pt
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont

import build_reports

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "deliverables"
OUT_PATH = OUT_DIR / "PaveGuard_AI335_CCP_Presentation.pptx"

# ---------------------------------------------------------------------------
# Design tokens (kept in step with scripts/report_pdf.py so the deck and the
# existing slide PDF share one visual identity).
# ---------------------------------------------------------------------------
BG = RGBColor(0xF5, 0xF1, 0xE9)  # warm ivory
BAND = RGBColor(0x25, 0x3C, 0x35)  # deep forest
KICKER = RGBColor(0xC9, 0xAE, 0x8B)  # muted bronze
TEXT = RGBColor(0x29, 0x2E, 0x2C)  # charcoal
MUTED = RGBColor(0x56, 0x5F, 0x5A)  # grey-green
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RULE = RGBColor(0xDC, 0xD7, 0xCD)  # soft stone

FONT_NAME = "Arial"

SLIDE_W = 13.333
SLIDE_H = 7.5
MARGIN = 0.55
BAND_H = 1.15
BODY_TOP = 1.45
BODY_BOTTOM = 6.92
FOOTER_TOP = 7.0

DPI = 96  # preview rasterisation only
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


# ---------------------------------------------------------------------------
# Content additions (verified statements only)
# ---------------------------------------------------------------------------
EXTRA_BULLETS: dict[int, list[str]] = {
    0: [
        "**Objectives:** compare three candidate CNNs on one frozen split, "
        "select against pre-registered requirements, and ship a reproducible "
        "report, notebook and local demo"
    ],
    3: [
        "**Preprocessing (frozen):** decode -> bilinear resize 128x128 -> "
        "float32 in [0,255]; identical pipeline for every candidate; "
        "augmentation is photometric only (no geometric flips)"
    ],
}

# Compact reference block for the closing slide. Numbering matches
# reports/ccp-report.md ([1], [16], [17], [21], [22], [27], [28], [29]) so the
# deck and the report cite the same sources. Titles are quoted verbatim.
REFERENCES = [
    "[1] D. Arya et al., \"RDD2022: A multi-national image dataset for "
    "automatic road damage detection,\" Geosci. Data J., 11(4), 2024. "
    "doi:10.1002/gdj3.260",
    "[16] T. M. Omoniyi et al., \"The effect of data augmentation on "
    "performance of custom and pre-trained CNN models for crack detection,\" "
    "Appl. Sci., 15(22), 2025. doi:10.3390/app152212321",
    "[17] T. Babawarun et al., \"Investigation of the transferability of "
    "measured data for application of YOLOv8s in the identification of road "
    "defects,\" Sustainability, 17(23), 2025. doi:10.3390/su172310641",
    "[21] S. K. Dwivedi, D. Arya, and Y. Sekimoto, \"Scaling limits of "
    "federated learning for vision-based road damage detection across "
    "countries,\" Adv. Eng. Inform., 77, 2026. doi:10.1016/j.aei.2026.105307",
    "[22] S. Lim et al., \"Assessing the domain gap between public crack "
    "datasets and UAV imagery for deep learning-based crack segmentation,\" "
    "Appl. Sci., 16(14), 2026. doi:10.3390/app16146975",
    "[27] M. Sandler et al., \"MobileNetV2: Inverted residuals and linear "
    "bottlenecks,\" CVPR 2018. doi:10.1109/CVPR.2018.00474",
    "[28] M. Tan and Q. V. Le, \"EfficientNet: Rethinking model scaling for "
    "convolutional neural networks,\" ICML 2019. arxiv:1905.11946",
    "[29] D. Arya et al., \"Crowdsensing-based Road Damage Detection Challenge "
    "(CRDDC'2022),\" IEEE Big Data 2022. "
    "doi:10.1109/BigData55660.2022.10021040",
]

FOOTER_TEXT = (
    "PaveGuard - AI335 Complex Computing Problem - DRAFT slides "
    "(student review and rewrite required)"
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def parse_rich(text: str) -> list[tuple[str, bool]]:
    """Split ``**bold**`` markup into ``(segment, is_bold)`` pairs."""
    out: list[tuple[str, bool]] = []
    bold = False
    buf: list[str] = []
    i = 0
    while i < len(text):
        if text.startswith("**", i):
            if buf:
                out.append(("".join(buf), bold))
                buf = []
            bold = not bold
            i += 2
        else:
            buf.append(text[i])
            i += 1
    if buf:
        out.append(("".join(buf), bold))
    return out or [("", False)]


def _font(size_pt: float, bold: bool) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG,
                              max(1, int(round(size_pt * DPI / 72.0))))


def wrap_segments(
    segments: list[tuple[str, bool]], box_width_in: float, size_pt: float
) -> list[list[tuple[str, bool]]]:
    """Word-wrap mixed bold/plain segments to ``box_width_in`` inches."""
    limit = box_width_in * DPI
    lines: list[list[tuple[str, bool]]] = [[]]
    width = 0.0
    space = _font(size_pt, False).getlength(" ")
    for seg, is_bold in segments:
        for word in seg.split(" "):
            if word == "":
                continue
            w = _font(size_pt, is_bold).getlength(word)
            add = w if not lines[-1] else w + space
            if lines[-1] and width + add > limit:
                lines.append([])
                width = 0.0
                add = w
            if lines[-1]:
                lines[-1].append((" ", is_bold))
                width += space
            lines[-1].append((word, is_bold))
            width += w
    return [ln for ln in lines if ln]


def text_height_in(
    segments: list[tuple[str, bool]],
    box_width_in: float,
    size_pt: float,
    line_spacing: float = 1.05,
) -> float:
    lines = wrap_segments(segments, box_width_in, size_pt)
    return len(lines) * size_pt * line_spacing / 72.0


def fit_size(
    segments: list[tuple[str, bool]],
    box_width_in: float,
    box_height_in: float,
    max_pt: float,
    min_pt: float = 9.0,
    line_spacing: float = 1.05,
    step: float = 0.5,
) -> float:
    """Largest font size (<= ``max_pt``) whose wrapped text fits the box."""
    size = max_pt
    while size > min_pt:
        if text_height_in(segments, box_width_in, size, line_spacing) <= box_height_in:
            return size
        size -= step
    return min_pt


def add_rect(slide, x: float, y: float, w: float, h: float, color: RGBColor):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def add_textbox(slide, x: float, y: float, w: float, h: float):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    return box, tf


def write_segments(tf, segments, size_pt, color, bold_default=False, align=None,
                   space_after=0, line_spacing=1.05, first=False):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.line_spacing = line_spacing
    if space_after:
        p.space_after = Pt(space_after)
    if align is not None:
        p.alignment = align
    for text, is_bold in segments:
        run = p.add_run()
        run.text = text
        run.font.name = FONT_NAME
        run.font.size = Pt(size_pt)
        run.font.bold = is_bold or bold_default
        run.font.color.rgb = color
    return p


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def assemble_slides() -> list[dict[str, object]]:
    """Shared slide content plus the documented additions."""
    import json

    comparison = json.loads(
        build_reports.COMPARISON.read_text(encoding="utf-8")
    )
    data = build_reports.dataset_values()
    slides = [dict(s) for s in build_reports.build_slides(comparison, data)]
    for index, extras in EXTRA_BULLETS.items():
        bullets = list(slides[index].get("bullets", []))
        # Insert the new bullet after the first one so context comes first.
        slides[index]["bullets"] = bullets[:1] + extras + bullets[1:]
    # Closing slide: reserve the lower band for the reference block.
    slides[-1]["references"] = REFERENCES
    return slides


def build_pptx(slides: list[dict[str, object]], out_path: Path) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    blank = prs.slide_layouts[6]
    total = len(slides)

    for number, spec in enumerate(slides, 1):
        slide = prs.slides.add_slide(blank)
        add_rect(slide, 0, 0, SLIDE_W, SLIDE_H, BG)
        add_rect(slide, 0, 0, SLIDE_W, BAND_H, BAND)

        kicker = str(spec.get("kicker", "")).upper()
        if kicker:
            _, ktf = add_textbox(slide, MARGIN, 0.15, SLIDE_W - 2 * MARGIN, 0.28)
            write_segments(ktf, [(kicker, True)], 10, KICKER, first=True)

        title = str(spec.get("title", ""))
        title_w = SLIDE_W - 2 * MARGIN
        title_size = fit_size(
            parse_rich(title), title_w, 0.62, max_pt=24, min_pt=15,
            line_spacing=1.0,
        )
        _, ttf = add_textbox(slide, MARGIN, 0.44, title_w, 0.64)
        write_segments(ttf, [(title, True)], title_size, WHITE, first=True,
                       line_spacing=1.0)

        # ---- body -------------------------------------------------------
        bullets = list(spec.get("bullets", []))
        image_path = spec.get("image")
        has_image = bool(image_path) and Path(str(image_path)).is_file()
        refs = list(spec.get("references", []))

        body_h = BODY_BOTTOM - BODY_TOP
        if refs:
            body_h = 3.62  # leave room for the reference block

        if has_image:
            text_w = 6.05
            img_x, img_w = 7.05, SLIDE_W - MARGIN - 7.05
        else:
            text_w = SLIDE_W - 2 * MARGIN
            img_x = img_w = 0.0

        segments_per_bullet = [parse_rich(b) for b in bullets]
        # One size for the whole block so the slide reads evenly.
        base = 14.0 if not has_image else 13.0
        size = base
        if segments_per_bullet:
            size = min(
                fit_size(seg, text_w, body_h / max(1, len(bullets)) - 0.10,
                         max_pt=base, min_pt=10.5)
                for seg in segments_per_bullet
            )

        # Distribute sparse content over the available height instead of
        # leaving it stacked against the header (capped so it stays dense
        # enough to present from).
        space_after = 7.0
        if segments_per_bullet and not refs:
            natural = sum(
                text_height_in(seg, text_w, size) for seg in segments_per_bullet
            )
            target = body_h * 0.86
            if natural < target:
                space_after = min(
                    30.0, (target - natural) / len(segments_per_bullet) * 72.0
                )
            content_h = natural + len(segments_per_bullet) * space_after / 72.0
        else:
            content_h = sum(
                text_height_in(seg, text_w, size) for seg in segments_per_bullet
            ) + len(segments_per_bullet) * space_after / 72.0

        # Vertical centring keeps the block balanced inside the body area.
        body_y = BODY_TOP + max(0.0, (body_h - content_h) / 2.0)

        _, btf = add_textbox(slide, MARGIN, body_y, text_w,
                             BODY_BOTTOM - body_y)
        for i, seg in enumerate(segments_per_bullet):
            write_segments(btf, seg, size, TEXT, space_after=space_after,
                           first=(i == 0))

        if has_image:
            _place_image(slide, str(image_path), img_x, BODY_TOP, img_w, body_h)

        # ---- references ------------------------------------------------
        if refs:
            ref_top = BODY_TOP + body_h + 0.22
            ref_h = FOOTER_TOP - 0.12 - ref_top
            add_rect(slide, MARGIN, ref_top - 0.10, SLIDE_W - 2 * MARGIN,
                     0.012, RULE)
            _, rtf = add_textbox(slide, MARGIN, ref_top, SLIDE_W - 2 * MARGIN,
                                 ref_h)
            rtf.paragraphs[0].text = ""
            for i, ref in enumerate(refs):
                write_segments(
                    rtf, [(ref, False)], 7.5, MUTED,
                    space_after=1.5, line_spacing=1.0, first=(i == 0),
                )

        # ---- footer ----------------------------------------------------
        _, ftf = add_textbox(slide, MARGIN, FOOTER_TOP, 10.6, 0.26)
        write_segments(ftf, [(FOOTER_TEXT, False)], 8.5, MUTED, first=True)
        _, ptf = add_textbox(slide, SLIDE_W - MARGIN - 1.6, FOOTER_TOP, 1.6, 0.26)
        write_segments(ptf, [(f"{number}/{total}", True)], 8.5, MUTED,
                       first=True, align=PP_ALIGN.RIGHT)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    return out_path


def _place_image(slide, path: str, x: float, y: float, w: float, h: float) -> None:
    with PILImage.open(path) as im:
        px_w, px_h = im.size
    scale = min(w / px_w, h / px_h)
    draw_w, draw_h = px_w * scale, px_h * scale
    left = x + (w - draw_w) / 2
    top = y + (h - draw_h) / 2
    # White plate keeps light photographs readable on the ivory background.
    add_rect(slide, x, y, w, h, RGBColor(0xFF, 0xFF, 0xFF))
    slide.shapes.add_picture(path, Inches(left), Inches(top),
                             width=Inches(draw_w), height=Inches(draw_h))


# ---------------------------------------------------------------------------
# Preview rendering — reads the saved .pptx back, so QA inspects the artefact
# ---------------------------------------------------------------------------
def render_previews(pptx_path: Path, out_dir: Path) -> list[Path]:
    prs = Presentation(str(pptx_path))
    out_dir.mkdir(parents=True, exist_ok=True)
    px_w = int(round(SLIDE_W * DPI))
    px_h = int(round(SLIDE_H * DPI))
    scale = DPI / 914400.0  # EMU -> px
    written: list[Path] = []

    for index, slide in enumerate(prs.slides, 1):
        canvas = PILImage.new("RGB", (px_w, px_h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        for shape in slide.shapes:
            x = int(shape.left * scale)
            y = int(shape.top * scale)
            w = max(1, int(shape.width * scale))
            h = max(1, int(shape.height * scale))

            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                with PILImage.open(io_bytes(shape)) as im:
                    im = im.convert("RGBA")
                    im = im.resize((w, h), PILImage.LANCZOS)
                    canvas.paste(im, (x, y), im)
                continue

            if shape.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE:
                color = _fill_color(shape)
                if color:
                    draw.rectangle([x, y, x + w, y + h], fill=color)
                continue

            if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
                _draw_text_frame(draw, shape, x, y, w, h, scale)

        out = out_dir / f"slide_{index:02d}.png"
        canvas.save(out)
        written.append(out)
    return written


def io_bytes(shape):
    import io

    return io.BytesIO(shape.image.blob)


def _fill_color(shape) -> tuple[int, int, int] | None:
    try:
        rgb = shape.fill.fore_color.rgb
        return (rgb[0], rgb[1], rgb[2])
    except Exception:
        return None


def _draw_text_frame(draw, shape, x, y, w, h, scale) -> None:
    tf = shape.text_frame
    cy = y + int((tf.margin_top or 0) * scale)
    left = x + int((tf.margin_left or 0) * scale)
    right = x + w - int((tf.margin_right or 0) * scale)
    for para in tf.paragraphs:
        # (text, bold, size_pt, colour) per run; colour travels with the word
        # through wrapping so wrapped fragments keep the right colour.
        runs = [
            (
                r.text,
                bool(r.font.bold),
                (r.font.size.pt if r.font.size else 12.0),
                _run_color(r),
            )
            for r in para.runs
        ]
        if not runs:
            continue
        size_pt = max(r[2] for r in runs)
        line_h = size_pt * (para.line_spacing or 1.05) * DPI / 72.0
        space_after = (para.space_after.pt if para.space_after else 0) * DPI / 72.0

        lines = _wrap_runs(runs, right - left)
        align = para.alignment

        for line in lines:
            widths = [_font(s, b).getlength(t) for t, b, s, _c in line]
            total = sum(widths)
            if align == PP_ALIGN.RIGHT:
                cx = right - total
            elif align == PP_ALIGN.CENTER:
                cx = left + (right - left - total) / 2
            else:
                cx = left
            for (t, b, s, c), wpx in zip(line, widths):
                draw.text((cx, cy), t, font=_font(s, b), fill=c)
                cx += wpx
            cy += line_h
        cy += space_after


def _run_color(run) -> tuple[int, int, int]:
    try:
        rgb = run.font.color.rgb
        return (rgb[0], rgb[1], rgb[2])
    except Exception:
        return (0, 0, 0)


def _wrap_runs(runs, width_px: float):
    """Word-wrap ``(text, bold, size, colour)`` runs, keeping colour per word."""
    lines: list[list[tuple[str, bool, float, tuple[int, int, int]]]] = [[]]
    width = 0.0
    for text, bold, size, color in runs:
        space = _font(size, bold).getlength(" ")
        for word in text.split(" "):
            if word == "":
                continue
            wpx = _font(size, bold).getlength(word)
            add = wpx if not lines[-1] else wpx + space
            if lines[-1] and width + add > width_px:
                lines.append([])
                width = 0.0
                add = wpx
            if lines[-1]:
                lines[-1].append((" ", bold, size, color))
                width += space
            lines[-1].append((word, bold, size, color))
            width += wpx
    return [ln for ln in lines if ln]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--preview", type=Path, default=None,
                        help="render PNG previews of the saved .pptx here")
    args = parser.parse_args()

    slides = assemble_slides()
    if len(slides) > 8:
        print(f"ERROR: {len(slides)} slides exceeds the official cap of 8")
        return 1

    path = build_pptx(slides, args.out)
    size_kb = path.stat().st_size / 1024
    print(f"CCP slides: {len(slides)} (max 8) -> {path} ({size_kb:,.1f} KB)")

    if args.preview:
        written = render_previews(path, args.preview)
        print(f"previews: {len(written)} PNGs -> {args.preview}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
